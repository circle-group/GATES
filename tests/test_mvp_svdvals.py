import pytest
from pytest import FixtureRequest
from itertools import product

import torch
from torch.testing import assert_close

from ifs_svd import MVPOperator, MatrixMVPOperator, IdentityMVPOperator
from ifs_svd import functional as IF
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


@pytest.fixture(params=seeds, ids=(lambda x: f"seed-{x}"))
def torch_seed(request: FixtureRequest):
    seed = int(request.param)
    torch.manual_seed(seed)
    return seed


par32_32 = {"M": 32, "N": 32}
par32_16 = {"M": 32, "N": 16}
par16_32 = {"M": 16, "N": 32}
default_par = [par32_32, par32_16, par16_32]
q_vals = [2, 4, 8]
niter_vals = [0, 2, 5, 10]
identity_par_grid = [
    {"N": N, "q": q, "niter": niter}
    for N in [16, 32, 64]
    for q in q_vals
    for niter in niter_vals
]
default_par_grid = [
    {**x, "q": q, "niter": niter}
    for x in default_par
    for q in q_vals
    for niter in niter_vals
]
hermitian_par_grid = [
    {"N": N, "q": q, "niter": niter}
    for N in [32, 64]
    for q in q_vals
    for niter in niter_vals
]


@pytest.mark.parametrize(
    "par",
    identity_par_grid,
    ids=(lambda x: f"{x['N']}x{x['N']}-q={x['q']}-niter={x['niter']}"),
)
def test_identity_svd(par, factory_kwargs, torch_seed):
    identity_matrix = torch.eye(par["N"], **factory_kwargs)
    identity_op = IdentityMVPOperator(par["N"], **factory_kwargs)

    torch.manual_seed(torch_seed)
    U_gt, S_gt, Vh_gt = torch.svd_lowrank(
        identity_matrix, q=par["q"], niter=par["niter"]
    )
    torch.manual_seed(torch_seed)
    U_pr, S_pr, Vh_pr = IF.torch_svd_lowrank_mvp(
        identity_matrix, q=par["q"], niter=par["niter"]
    )

    assert_close(U_pr, U_gt)
    assert_close(S_pr, S_gt)
    assert_close(Vh_pr, Vh_gt)

    torch.manual_seed(torch_seed)
    U_pr, S_pr, Vh_pr = IF.torch_svd_lowrank_mvp(
        identity_op, q=par["q"], niter=par["niter"]
    )

    assert_close(U_pr, U_gt)
    assert_close(S_pr, S_gt)
    assert_close(Vh_pr, Vh_gt)


@pytest.mark.parametrize(
    "par",
    default_par_grid,
    ids=(lambda x: f"{x['M']}x{x['N']}-q={x['q']}-niter={x['niter']}"),
)
def test_randn_svd(par, factory_kwargs, torch_seed):
    rand_mat = torch.randn((par["M"], par["N"]), **factory_kwargs)
    mat_op = MatrixMVPOperator(rand_mat)

    torch.manual_seed(torch_seed)
    U_gt, S_gt, Vh_gt = torch.svd_lowrank(rand_mat, q=par["q"], niter=par["niter"])
    torch.manual_seed(torch_seed)
    U_pr, S_pr, Vh_pr = IF.torch_svd_lowrank_mvp(mat_op, q=par["q"], niter=par["niter"])

    assert_close(U_pr, U_gt, atol=1.2e-4, rtol=1e-5)
    assert_close(S_pr, S_gt, atol=1.2e-4, rtol=1e-5)
    assert_close(Vh_pr, Vh_gt, atol=1.2e-4, rtol=1e-5)


@pytest.mark.parametrize(
    "par",
    hermitian_par_grid,
    ids=(lambda x: f"{x['N']}x{x['N']}-q={x['q']}-niter={x['niter']}"),
)
def test_herm_randn_svd(par, factory_kwargs, torch_seed):
    rand_mat = torch.randn((par["N"], par["N"]), **factory_kwargs)
    rand_mat = (rand_mat + rand_mat.mH).div_(2)
    mat_op = MatrixMVPOperator(rand_mat, hermitian=True)

    torch.manual_seed(torch_seed)
    U_gt, S_gt, Vh_gt = torch.svd_lowrank(rand_mat, q=par["q"], niter=par["niter"])
    torch.manual_seed(torch_seed)
    U_pr, S_pr, Vh_pr = IF.torch_svd_lowrank_mvp(mat_op, q=par["q"], niter=par["niter"])

    assert_close(U_pr, U_gt, atol=1.2e-4, rtol=1e-5)
    assert_close(S_pr, S_gt, atol=1.2e-4, rtol=1e-5)
    assert_close(Vh_pr, Vh_gt, atol=1.2e-4, rtol=1e-5)
