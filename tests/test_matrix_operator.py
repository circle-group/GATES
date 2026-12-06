import pytest
from pytest import FixtureRequest
from itertools import product

import torch
from torch.testing import assert_close

from ifs_svd import MVPOperator, MatrixMVPOperator, IdentityMVPOperator
from ifs_svd.util.typing import *

factory_kwargs = product(["cpu", "cuda"], [torch.float32, torch.float64])
seeds = [0, 1]


@pytest.fixture(
    params=factory_kwargs, ids=(lambda x: f"{x[0]}-{str(x[1]).split('.')[1]}")
)
def factory_kwargs(request: FixtureRequest):
    return {"device": request.param[0], "dtype": request.param[1]}


@pytest.fixture(params=seeds, ids=(lambda x: f"seed-{x}"))
def torch_rng(request: FixtureRequest, factory_kwargs):
    generator = torch.Generator(device=factory_kwargs["device"])
    generator.manual_seed(int(request.param))
    return generator


par32_32 = {"M": 32, "N": 32}
par32_16 = {"M": 32, "N": 16}
par16_32 = {"M": 16, "N": 32}
default_par = [par32_32, par32_16, par16_32]
K_vals = [8, 16, 32]
default_par_K = [{**x, "K": K} for x in default_par for K in K_vals]
B_pars = [1, 16]


@pytest.mark.parametrize("par", default_par, ids=(lambda x: f"{x['M']}x{x['N']}"))
def test_overloads(par, factory_kwargs):
    """Apply various overloaded operators (.H, -, +, *) and ensure that the
    returned operator is still of pylops LinearOperator type
    """
    M, N = par["M"], par["N"]
    rand_mat = torch.randn((M, N), **factory_kwargs)
    mat_op = MatrixMVPOperator(rand_mat)

    # .H
    assert isinstance(mat_op.H, MVPOperator)
    # negate
    assert isinstance(-mat_op, MVPOperator)
    # multiply by scalar
    assert isinstance(2 * mat_op, MVPOperator)
    # +
    assert isinstance(mat_op + mat_op, MVPOperator)
    # -
    assert isinstance(mat_op - 2 * mat_op, MVPOperator)
    if M == N:
        # *
        assert isinstance(mat_op * mat_op, MVPOperator)
        # **
        assert isinstance(mat_op**2, MVPOperator)

    assert isinstance(mat_op.H * mat_op, MVPOperator)
    assert isinstance(mat_op * mat_op.H, MVPOperator)


@pytest.mark.parametrize("par", default_par, ids=(lambda x: f"{x['M']}x{x['N']}"))
def test_matvec_mults(par, factory_kwargs, torch_rng):
    """Apply various overloaded operators (.H, -, +, *) and ensure that the
    returned operator is still of pylops LinearOperator type
    """
    rand_mat = torch.randn((par["M"], par["N"]), generator=torch_rng, **factory_kwargs)
    rand_vec = torch.randn((par["N"]), generator=torch_rng, **factory_kwargs)
    mat_op = MatrixMVPOperator(rand_mat)

    result_torch = rand_mat @ rand_vec
    ops = [lambda a, x: a.matvec(x), lambda a, x: a.dot(x), lambda a, x: a @ x]
    for op in ops:
        assert_close(op(mat_op, rand_vec), result_torch)

    rand_scale = torch.randn((), generator=torch_rng, **factory_kwargs).item()
    scaled_op = rand_scale * mat_op

    result_scaled = rand_scale * result_torch
    for op in ops:
        assert_close(op(scaled_op, rand_vec), result_scaled)

    neg_op = -mat_op

    result_neg = -result_torch
    for op in ops:
        assert_close(op(neg_op, rand_vec), result_neg)


@pytest.mark.parametrize(
    "par", default_par_K, ids=(lambda x: f"{x['M']}x{x['N']}-K={x['K']}")
)
def test_matmat_mults(par, factory_kwargs, torch_rng):
    """Apply various overloaded operators (.H, -, +, *) and ensure that the
    returned operator is still of pylops LinearOperator type
    """
    rand_mat = torch.randn((par["M"], par["N"]), generator=torch_rng, **factory_kwargs)
    rand_mat2 = torch.randn((par["N"], par["K"]), generator=torch_rng, **factory_kwargs)
    mat_op = MatrixMVPOperator(rand_mat)

    result_torch = rand_mat @ rand_mat2
    ops = [lambda a, x: a.matmat(x), lambda a, x: a.dot(x), lambda a, x: a @ x]
    for op in ops:
        assert_close(op(mat_op, rand_mat2), result_torch)

    rand_scale = torch.randn((), generator=torch_rng, **factory_kwargs).item()
    scaled_op = rand_scale * mat_op

    result_scaled = rand_scale * result_torch
    for op in ops:
        assert_close(op(scaled_op, rand_mat2), result_scaled)

    neg_op = -mat_op

    result_neg = -result_torch
    for op in ops:
        assert_close(op(neg_op, rand_mat2), result_neg)


@pytest.mark.parametrize("par", default_par, ids=(lambda x: f"{x['M']}x{x['N']}"))
def test_rmatvec_mults(par, factory_kwargs, torch_rng):
    """Apply various overloaded operators (.H, -, +, *) and ensure that the
    returned operator is still of pylops LinearOperator type
    """
    rand_mat = torch.randn((par["M"], par["N"]), generator=torch_rng, **factory_kwargs)
    rand_vec = torch.randn((par["M"]), generator=torch_rng, **factory_kwargs)
    mat_op = MatrixMVPOperator(rand_mat)

    result_torch = rand_vec @ rand_mat
    ops = [lambda a, x: a.T.matvec(x), lambda a, x: a.rmatvec(x), lambda a, x: x @ a]
    for op in ops:
        assert_close(op(mat_op, rand_vec), result_torch)

    rand_scale = torch.randn((), generator=torch_rng, **factory_kwargs).item()
    scaled_op = rand_scale * mat_op

    result_scaled = rand_scale * result_torch
    for op in ops:
        assert_close(op(scaled_op, rand_vec), result_scaled)

    neg_op = -mat_op

    result_neg = -result_torch
    for op in ops:
        assert_close(op(neg_op, rand_vec), result_neg)


@pytest.mark.parametrize(
    "par", default_par_K, ids=(lambda x: f"{x['M']}x{x['N']}-K={x['K']}")
)
def test_rmatmat_mults(par, factory_kwargs, torch_rng):
    """Apply various overloaded operators (.H, -, +, *) and ensure that the
    returned operator is still of pylops LinearOperator type
    """
    rand_mat = torch.randn((par["M"], par["N"]), generator=torch_rng, **factory_kwargs)
    rand_mat2 = torch.randn((par["K"], par["M"]), generator=torch_rng, **factory_kwargs)
    mat_op = MatrixMVPOperator(rand_mat)

    result_torch = rand_mat2 @ rand_mat
    ops = [
        lambda a, x: a.T.matmat(x.mT).mT,
        lambda a, x: a.rmatmat(x.mT).mT,
        lambda a, x: x @ a,
    ]
    for op in ops:
        assert_close(op(mat_op, rand_mat2), result_torch)

    rand_scale = torch.randn((), generator=torch_rng, **factory_kwargs).item()
    scaled_op = rand_scale * mat_op

    result_scaled = rand_scale * result_torch
    for op in ops:
        assert_close(op(scaled_op, rand_mat2), result_scaled)

    neg_op = -mat_op

    result_neg = -result_torch
    for op in ops:
        assert_close(op(neg_op, rand_mat2), result_neg)


@pytest.mark.parametrize("par", default_par, ids=(lambda x: f"{x['M']}x{x['N']}"))
@pytest.mark.parametrize("batch_size", B_pars, ids=(lambda x: f"B={x}"))
def test_batched_matvec_mults(par, batch_size, factory_kwargs, torch_rng):
    """Apply various overloaded operators (.H, -, +, *) and ensure that the
    returned operator is still of pylops LinearOperator type
    """
    rand_mat = torch.randn(
        (batch_size, par["M"], par["N"]), generator=torch_rng, **factory_kwargs
    )
    rand_vec = torch.randn(
        (batch_size, par["N"]), generator=torch_rng, **factory_kwargs
    )
    rand_rvec = torch.randn(
        (batch_size, par["M"]), generator=torch_rng, **factory_kwargs
    )
    mat_op = MatrixMVPOperator(rand_mat)

    result_torch = (rand_mat @ rand_vec.unsqueeze(-1)).squeeze(-1)
    ops = [lambda a, x: a.matvec(x), lambda a, x: a.dot(x), lambda a, x: a @ x]
    for op in ops:
        assert_close(op(mat_op, rand_vec), result_torch)

    result_torch = (rand_rvec.unsqueeze(1) @ rand_mat).squeeze(1)
    ops = [lambda a, x: a.T.matvec(x), lambda a, x: a.rmatvec(x), lambda a, x: x @ a]
    for op in ops:
        assert_close(op(mat_op, rand_rvec), result_torch)


@pytest.mark.parametrize(
    "par", default_par_K, ids=(lambda x: f"{x['M']}x{x['N']}-K={x['K']}")
)
@pytest.mark.parametrize("batch_size", B_pars, ids=(lambda x: f"B={x}"))
def test_batched_matmat_mults(par, batch_size, factory_kwargs, torch_rng):
    """Apply various overloaded operators (.H, -, +, *) and ensure that the
    returned operator is still of pylops LinearOperator type
    """
    rand_mat = torch.randn(
        (batch_size, par["M"], par["N"]), generator=torch_rng, **factory_kwargs
    )
    rand_lmat = torch.randn(
        (batch_size, par["N"], par["K"]), generator=torch_rng, **factory_kwargs
    )
    rand_rmat = torch.randn(
        (batch_size, par["K"], par["M"]), generator=torch_rng, **factory_kwargs
    )
    mat_op = MatrixMVPOperator(rand_mat)

    result_torch = rand_mat @ rand_lmat
    ops = [lambda a, x: a.matmat(x), lambda a, x: a.dot(x), lambda a, x: a @ x]
    for op in ops:
        assert_close(op(mat_op, rand_lmat), result_torch)

    result_torch = rand_rmat @ rand_mat
    ops = [
        lambda a, x: a.T.matmat(x.mT).mT,
        lambda a, x: a.rmatmat(x.mT).mT,
        lambda a, x: x @ a,
    ]
    for op in ops:
        assert_close(op(mat_op, rand_rmat), result_torch)
