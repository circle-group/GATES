import numpy as np
import scipy
import scipy.linalg
import scipy.linalg.interpolative

import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

__all__ = [
    "get_approximate_basis_mvp",
    "torch_svd_lowrank_mvp",
    "torch_eigh_lowrank_mvp",
    "torch_eigpsd_lowrank_mvp_nystrom",
]


def get_approximate_basis_mvp(
    A: Union[MVPOperator, Tensor],
    q: int,
    niter: Optional[int] = 2,
    M: Optional[Float[Tensor, "... m n"]] = None,
) -> Tensor:
    niter = 2 if niter is None else niter
    dtype = A.dtype

    R = torch.randn(A.shape[-1], q, dtype=dtype, device=A.device)

    X = A @ R
    if M is not None:
        X = X - M @ R
    Q = torch.linalg.qr(X).Q
    for i in range(niter):
        X = A.mH @ Q
        if M is not None:
            X = X - M.mH @ Q
        Q = torch.linalg.qr(X).Q
        X = A @ Q
        if M is not None:
            X = X - M @ Q
        Q = torch.linalg.qr(X).Q
    return Q


def torch_svd_lowrank_mvp(
    A: Union[MVPOperator, Tensor],
    q: Optional[int] = 6,
    niter: Optional[int] = 2,
    M: Optional[Union[MVPOperator, Tensor]] = None,
    return_uv: bool = True,
) -> Union[Tensor, Tuple[Tensor, Tensor, Tensor]]:
    # Algorithm 5.1 in Halko et al., 2009

    q = 6 if q is None else q
    m, n = A.shape[-2:]

    # Assume that A is tall
    if m < n:
        A = A.mH
        if M is not None:
            M = M.mH

    Q = get_approximate_basis_mvp(A, q, niter=niter, M=M)
    B = Q.mH @ A
    if M is not None:
        B = B - Q.mH @ M

    if not return_uv:
        S = torch.linalg.svdvals(B)
        return S

    U, S, Vh = torch.linalg.svd(B, full_matrices=False)
    V = Vh.mH
    U = Q @ U

    if m < n:
        U, V = V, U

    return U, S, V


def torch_eigh_lowrank_mvp(
    A: Union[MVPOperator, Tensor],
    q: Optional[int] = 6,
    niter: Optional[int] = 2,
    M: Optional[Union[MVPOperator, Tensor]] = None,
    return_u: bool = True,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    # Algorithm 5.3 in Halko et al., 2009

    q = 6 if q is None else q
    m, n = A.shape[-2:]
    assert m == n

    Q = get_approximate_basis_mvp(A, q, niter=niter, M=M)
    B = Q.mH @ (A @ Q)
    if M is not None:
        B = B - Q.mH @ (M @ Q)
    if not return_u:
        L = torch.linalg.eigvalsh(B)
        return L
    L, V = torch.linalg.eigh(B)
    U = Q @ V

    return L, U


def torch_eigpsd_lowrank_mvp_nystrom(
    A: Union[MVPOperator, Tensor],
    q: Optional[int] = 6,
    niter: Optional[int] = 2,
    return_u: bool = True,
    check_errors: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    # Algorithm 5.5 in Halko et al., 2009

    q = 6 if q is None else q
    m, n = A.shape[-2:]
    assert m == n

    Q = get_approximate_basis_mvp(A, q, niter=niter, M=None)
    B1 = A @ Q
    # TODO: This algorithm may not be numerically stable
    # We may need a version that includes a very small shift that is
    # added to either B1 or A before sketching and later subtracted
    # from eigenvalues
    # See Algorithm 16 in Martinsson et al. (2021).
    B2 = Q.mH @ B1

    C, _ = torch.linalg.cholesky_ex(B2, upper=True, check_errors=check_errors)
    F = torch.linalg.solve_triangular(C, B1, upper=True, left=False)

    if not return_u:
        S = torch.linalg.svdvals(F)
        return torch.pow(S, 2)
    U, S, _ = torch.linalg.svd(F, full_matrices=False)
    return U, torch.pow(S, 2)
