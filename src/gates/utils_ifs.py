import math
import random
import numpy as np
import itertools
from tqdm import tqdm

import torch
from torch import Tensor
import torch.nn as nn
import torch.func as func
import torch.linalg as linalg
from torch.utils.data import Sampler


def get_model_param_dim(model: nn.Module):
    return sum(p.numel() for p in model.parameters())


# Define helper functions to convert model parameters to flattened vector in named_parameters() order
# and to convert back into a named_parameters() dictionary required for the torch.func.functional_call() call


def model_parameters_to_vector(model: nn.Module) -> torch.Tensor:
    vec = []
    for _, param in model.named_parameters():
        vec.append(param.view(-1))
    return torch.cat(vec)


def vector_to_model_parameters(
    vec: torch.Tensor, model: nn.Module
) -> dict[str, torch.Tensor]:
    # Ensure vec of type Tensor
    if not isinstance(vec, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, but got: {torch.typename(vec)}")

    pointer = 0
    out = dict()
    for name, param in model.named_parameters():
        # The length of the parameter
        num_param = param.numel()
        # Slice the vector, reshape it, and put with the correct name into dictionary
        out[name] = vec[pointer : pointer + num_param].view_as(param)

        # Increment the pointer
        pointer += num_param
    return out


## torch.func calls


def make_flat_functional_call(model, criterion):
    def loss_functional_flat(params_flat, inputs, target):
        params = vector_to_model_parameters(params_flat, model)
        logits = func.functional_call(model, params, inputs)
        err = criterion(logits, target)
        return err

    return loss_functional_flat


def make_hessian_call(model, criterion):
    flat_call = make_flat_functional_call(model, criterion)
    params_vec = model_parameters_to_vector(model).detach()
    hessian_fn = func.hessian(flat_call)

    def hessian_call(inputs, target):
        return hessian_fn(params_vec, inputs, target)

    return hessian_call

def make_grad_call(model, criterion):
    flat_call = make_flat_functional_call(model, criterion)
    params_vec = model_parameters_to_vector(model).detach()
    grad_fn = func.grad(flat_call)

    def grad_call(inputs, target):
        return grad_fn(params_vec, inputs, target)

    return grad_call


## P matrix and svdval calculation


def compute_P(model, criterion, mini_batch_list):
    factors = []
    param_dim = get_model_param_dim(model)
    I = torch.eye(param_dim)

    hessian_fn = make_hessian_call(model, criterion)

    # P = (I - H_1) (I - H_2) ... (I - H_K)
    P = I
    for inputs, targets in mini_batch_list:
        H_i = hessian_fn(inputs, targets)
        P = P @ (I - H_i)

    return P


def compute_P_loader(model, criterion, dataloader, eta, max_iter=None, device=None):
    param_dim = get_model_param_dim(model)
    I = torch.eye(param_dim, device=device)

    hessian_fn = make_hessian_call(model, criterion)

    if max_iter is not None:
        dataloader = itertools.islice(dataloader, max_iter)

    # P = (I - H_1) (I - H_2) ... (I - H_K)
    P = I
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        print(len(inputs))
        H_i = hessian_fn(inputs, targets)
        P = P @ (I - eta * H_i)

    return P


def compute_hessian_norm_loader(
    model, criterion, dataloader, max_iter=None, device=None, driver=None
):
    hessian_fn = make_hessian_call(model, criterion)

    if max_iter is not None:
        dataloader = itertools.islice(dataloader, max_iter)

    hessian_norms = []
    for inputs, targets in tqdm(dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        print(len(inputs))
        H_i = hessian_fn(inputs, targets)
        with torch.no_grad():
            norm = torch.linalg.svdvals(H_i, driver=driver)[0]
            hessian_norms.append(norm)
    hessian_norms = torch.stack(hessian_norms, dim=0)

    return hessian_norms


def try_get_svdvals(P, driver):
    try:
        return torch.linalg.svdvals(P, driver=driver)
    except:
        return None


def compute_P_svdvals_loader(
    model,
    criterion,
    dataloader,
    eta,
    A=None,
    I_mult=None,
    max_iter=None,
    every_N: int = 1,
    device=None,
    driver=None,
    product_dtype=torch.float64,
    svd_dtype=torch.float32
):
    param_dim = get_model_param_dim(model)
    I = torch.eye(param_dim, device=device, dtype=product_dtype)
    A = 1 if A is None else A
    I_mult = 1 if I_mult is None else I_mult

    hessian_fn = make_hessian_call(model, criterion)

    if max_iter is not None:
        dataloader = itertools.islice(dataloader, max_iter)

    # P = (I - H_1) (I - H_2) ... (I - H_K)
    P = I
    svdvals = []
    for i, (inputs, targets) in tqdm(enumerate(dataloader)):
        inputs, targets = inputs.to(device), targets.to(device)
        H_i = hessian_fn(inputs, targets)
        with torch.no_grad():
            P = (A * (I_mult * I - eta * H_i.to(product_dtype))) @ P
            if (i + 1) % every_N == 0:
                P_svd = P.to(svd_dtype)
                sval = try_get_svdvals(P_svd, driver)
                if sval is None:
                    sval = try_get_svdvals(P_svd, "gesvda")
                if sval is None:
                    sval = try_get_svdvals(P_svd, "gesvdj")
                if sval is None:
                    print("Failed SVD with all drivers, returning early!!!!")
                    break
                svdvals.append(sval)
    svdvals = torch.stack(svdvals, dim=0)

    return P, svdvals


def singular_value_func(singular_values: torch.Tensor, s: float):
    D = singular_values.shape[1]
    if s == 0:
        return singular_values[:, 0].pow(0)
    if s <= D:
        s_ceil = int(np.ceil(s))
        svf = singular_values[:, : s_ceil - 1].prod(dim=1)
        svf = svf * singular_values[:, s_ceil - 1].pow(s - s_ceil + 1)
    else:
        det = singular_values.prod(dim=1)
        svf = det.pow(s / D)
    return svf


def svf_sum_arange(
    singular_values: torch.Tensor, smin: float, smax: float, step: float = 0.1
):
    assert len(singular_values.shape) == 2

    N = singular_values.shape[1]
    svf_s = torch.arange(smin, smax, step)
    svf_sums = []
    for s in svf_s:
        svf_sums.append(singular_value_func(singular_values, s.item()).sum())
    return svf_s, torch.stack(svf_sums)


def log_svf(singular_values: torch.Tensor, s: float):
    B, D = singular_values.shape
    assert (
        0 < s <= D
    ), "log_svf is only implemented for 0 < s <= D where D is number of parameters"

    singular_values = singular_values.log()

    s_ceil = math.ceil(s)

    svf = singular_values[:, : s_ceil - 1].sum(dim=1)
    svf = svf + (s - s_ceil + 1) * singular_values[:, s_ceil - 1]

    return svf


def svf_limit_function(singular_values, r, s):
    return 1 / r * torch.logsumexp(log_svf(singular_values[:r], s=s), dim=0)


def batched_log_svf(singular_values: torch.Tensor, s: torch.Tensor):
    B, D = singular_values.shape
    # (S,) = s.shape
    s_min, s_max = s.min(), s.max()
    assert (
        0 < s_min and s_max <= D
    ), f"batched_log_svf is only implemented for 0 < s <= D where D is number of parameters, found [{s_min},{s_max}]"

    singular_values = singular_values.log()

    s_ceil = s.ceil()
    s_ceil_m1 = s_ceil - 1
    s_ceil_m1_idx = s_ceil_m1.long()
    coef = s - s_ceil_m1

    # TODO: Only cumsum until the max s necessary, i.e., :s_ceil.max()
    svd_0 = torch.cat((singular_values.new_zeros((B, 1)), singular_values), dim=1)
    svd_0_cs = svd_0.cumsum(dim=1)
    svf = torch.index_select(svd_0_cs, 1, s_ceil_m1_idx)
    svf = svf + coef * torch.index_select(singular_values, 1, s_ceil_m1_idx)

    return svf


def batched_svf_limit(singular_values: torch.Tensor, r: float, s: torch.Tensor):
    # TODO: Maybe batch in r dimension as well, assuming same batch dimension for r and s
    return (1 / r) * torch.logsumexp(batched_log_svf(singular_values[:r], s), dim=0)


def hessian_vector_product(f, primals, tangents):
    """
    Hessian Vector Product with forward mode ad (preferred)
    """
    return func.jvp(func.grad(f), primals, tangents)[1]


def hessian_vector_product_revrev(f, primals, tangents):
    """
    Hessian Vector Product with reverse mode ad (if forward mode doesn't work)
    """
    _, vjp_fn = func.vjp(func.grad(f), *primals)
    return vjp_fn(*tangents)


def make_hvp_call(model, criterion, forward_ad=True):
    flat_call = make_flat_functional_call(model, criterion)
    params_vec = model_parameters_to_vector(model).detach()

    hvp_fn = hessian_vector_product
    if not forward_ad:
        hvp_fn = lambda f, p, t: hessian_vector_product_revrev(f, p, t)[0]

    def hvp_call(inputs, target, tangent):
        fn = lambda params_vec: flat_call(params_vec, inputs, target)

        return hvp_fn(fn, (params_vec,), (tangent,))

    return hvp_call
