import torch
import torch.nn as nn
import torch.func as func

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

## torch.func helpers


def get_model_param_dim(model: nn.Module):
    return sum(p.numel() for p in model.parameters())


# Define helper functions to convert model parameters to flattened vector in named_parameters() order
# and to convert back into a named_parameters() dictionary required for the torch.func.functional_call() call
def model_parameters_to_vector(model: nn.Module) -> torch.Tensor:
    vec = []
    for _, param in model.named_parameters():
        vec.append(param.view(-1))
    return torch.cat(vec)


def vector_to_model_parameters(vec: torch.Tensor, model: nn.Module) -> dict[str, torch.Tensor]:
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


def make_flat_call_loss(model, criterion):
    def loss_functional_flat(params_flat, inputs, target):
        params = vector_to_model_parameters(params_flat, model)
        logits = func.functional_call(model, params, inputs)
        err = criterion(logits, target)
        return err

    return loss_functional_flat


# fn : A torch.func fn that a torch function and returns a function
#      that takes (params, inputs, targets) and returns torch pytrees
def make_flat_call_fn(fn, model, criterion):
    flat_call = make_flat_call_loss(model, criterion)
    params_vec = model_parameters_to_vector(model).detach()

    converted_fn = fn(flat_call)

    def call_fn(inputs, targets):
        return converted_fn(params_vec, inputs, targets)

    return call_fn


def make_grad_call(model, criterion):
    return make_flat_call_fn(func.grad, model, criterion)


def make_hessian_call(model, criterion):
    return make_flat_call_fn(func.hessian, model, criterion)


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
    flat_call = make_flat_call_loss(model, criterion)
    params_vec = model_parameters_to_vector(model).detach()

    hvp_fn = hessian_vector_product
    if not forward_ad:
        hvp_fn = lambda f, p, t: hessian_vector_product_revrev(f, p, t)[0]

    def hvp_call(inputs, target, tangent):
        fn = lambda params_vec: flat_call(params_vec, inputs, target)

        return hvp_fn(fn, (params_vec,), (tangent,))

    return hvp_call

    
def make_hvp_operator_factory(model, criterion, forward_ad=True, to_dtype=None):
    flat_call = make_flat_call_loss(model, criterion)
    params_vec = model_parameters_to_vector(model).detach()

    hvp_fn = hessian_vector_product
    if not forward_ad:
        hvp_fn = lambda f, p, t: hessian_vector_product_revrev(f, p, t)[0]

    def hvp_call(inputs, target, tangent):
        fn = lambda params_vec: flat_call(params_vec, inputs, target)

        return hvp_fn(fn, (params_vec,), (tangent,))

    N = params_vec.shape[0]
    device = params_vec.device
    dtype = params_vec.dtype
    to_dtype = dtype if to_dtype is None else to_dtype

    def hvp_op_factory(inputs: Tensor, target: Tensor) -> MVPOperator:
        matvec_fn = lambda tangent: hvp_call(inputs.to(device, dtype), target.to(device=device), tangent.to(dtype)).to(to_dtype)
        matmat_fn = torch.func.vmap(matvec_fn, in_dims=1, out_dims=1) 
        return MVPOperator(
            shape=torch.Size((N, N)), 
            matvec=matvec_fn,
            matmat=matmat_fn,
            hermitian=True,
            dtype=dtype, 
            device=device,
        )

    return hvp_op_factory
