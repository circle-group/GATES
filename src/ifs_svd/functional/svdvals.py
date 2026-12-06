import numpy as np
import scipy
import scipy.linalg
import scipy.linalg.interpolative

import torch

from ifs_svd.util.typing import *

__all__ = [
    "svdvals",
    "torch_svdvals",
    "np_svdvals",
    "scipy_svdvals",
    "torch_lowrank_svdvals",
    "scipy_interpolative_svdvals",
]


def svdvals(
    A: Float[Tensor, "... M N"], driver: Optional[str] = None, *args, **kwargs
) -> Float[Tensor, "... k"]:  # k = min(M, N)
    if driver in [None, "gesvd", "gesvda", "gesvdj"]:
        return torch_svdvals(A, driver=driver, *args, **kwargs)
    elif driver == "torch_lowrank":
        return torch_lowrank_svdvals(A, *args, **kwargs)
    elif driver == "numpy":
        return np_svdvals(A, *args, **kwargs)
    elif driver == "scipy":
        return scipy_svdvals(A, *args, **kwargs)
    elif driver == "scipy_interpolative":
        return scipy_interpolative_svdvals(A, *args, **kwargs)
    else:
        raise RuntimeError(f"svdvals unknown driver={driver}")


def torch_svdvals(
    A: Float[Tensor, "... M N"],
    driver: Optional[str] = None,
    out: Optional[Float[Tensor, "... k"]] = None,
) -> Float[Tensor, "... k"]:  # k = min(M, N)
    assert driver in [None, "gesvd", "gesvda", "gesvdj"]
    return torch.linalg.svdvals(A, driver=driver, out=out)


def np_svdvals(
    A: Float[Tensor, "... M N"],
    hermitian: bool = False,
) -> Float[Tensor, "... k"]:  # k = min(M, N)
    device, dtype = A.device, A.dtype

    S = np.linalg.svd(A.detach().cpu().numpy(), compute_uv=False, hermitian=hermitian)

    return torch.from_numpy(S).to(dtype=dtype, device=device)


def scipy_svdvals(
    A: Float[Tensor, "... M N"],
    overwrite_a_cpu: bool = False,
    check_finite: bool = True,
) -> Float[Tensor, "... k"]:  # k = min(M, N)
    device, dtype = A.device, A.dtype

    S = scipy.linalg.svdvals(
        A.detach().cpu().numpy(), overwrite_a=overwrite_a_cpu, check_finite=check_finite
    )

    return torch.from_numpy(S).to(dtype=dtype, device=device)


def torch_lowrank_svdvals(
    A: Float[Tensor, "... M N"],
    q: Optional[int] = 6,
    niter: Optional[int] = 2,
    M: Optional[Float[Tensor, "... m n"]] = None,
) -> Float[Tensor, "... k"]:  # k = min(M, N, q)
    _, S, _ = torch.svd_lowrank(A, q=q, niter=niter, M=M)
    return S


def scipy_interpolative_svdvals(
    A: Float[Tensor, "... M N"],
    eps_or_k: Union[float, int],
    rand: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Float[Tensor, "... k"]:  # k = min(M, N, eps_or_k if eps_or_k >= 1 else ?)
    device, dtype = A.device, A.dtype

    _, S, _ = scipy.linalg.interpolative.svd(
        A.detach().cpu().numpy(), eps_or_k=eps_or_k, rand=rand, rng=rng
    )

    return torch.from_numpy(S).to(dtype=dtype, device=device)
