import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

__all__ = [
    "local_lyapunov_dimension",
    "log_local_lyapunov_dimension",
    "density_lyapunov_dimension",
]


def _lyapunov_dim(log_svals: Float[Tensor, "N"]):
    log_svals_cumsum = log_svals.cumsum(0)
    index_j = (
        torch.arange(log_svals_cumsum.shape[0], device=log_svals.device)[
            log_svals_cumsum < 0
        ][0]
        - 1
    )
    if index_j < 0:
        return log_svals.new_zeros(())
    kaplan_yorke_dimension = (index_j + 1) + log_svals_cumsum[index_j] / log_svals[
        index_j + 1
    ].abs()
    return kaplan_yorke_dimension


def local_lyapunov_dimension(svals: Float[Tensor, "N"], dtype=torch.float64):
    try:
        log_svals = svals.to(dtype).log()
        return _lyapunov_dim(log_svals)
    except:
        return svals.shape[0]


def log_local_lyapunov_dimension(log_svals: Float[Tensor, "N"], dtype=torch.float64):
    try:
        log_svals = log_svals.to(dtype)
        return _lyapunov_dim(log_svals)
    except:
        return log_svals.shape[0]


def smooth_lyapunov_dimension(
    grid: Tensor, density: Tensor, full_dim: Optional[float] = None
) -> float:
    """
    Compute the continuous Kaplan-Yorke (Lyapunov) dimension using a smoothed
    spectral density ρ(λ). The method integrates in descending λ, matching the
    classical partial-sum structure of the discrete Kaplan-Yorke formula.
    """

    # Sort λ grid in DESCENDING order (λ_1 >= λ_2 >= ... >= λ_G)
    idx = torch.argsort(grid, descending=True)
    lams = grid[idx]
    dens = density[idx]

    integrand_dim = dens  # density integral: ρ(λ)
    integrand_sum = lams * dens  # exponent-sum integral: λ ρ(λ)

    # Interval widths (descending λ means widths > 0)
    widths = lams[:-1] - lams[1:]  # (G-1,)

    # Trapezoidal rule
    trap_dim = 0.5 * (integrand_dim[:-1] + integrand_dim[1:]) * widths
    trap_sum = 0.5 * (integrand_sum[:-1] + integrand_sum[1:]) * widths

    # Cumulative integrals (from highest λ downward)
    # cumulative_dim[k] = ∫_{λ_1}^{λ_k} ρ(λ) dλ
    cumulative_dim = torch.cat(
        (
            torch.zeros(1, device=grid.device, dtype=grid.dtype),
            torch.cumsum(trap_dim, dim=0),
        )
    )
    # cumulative_sum[k] = ∫_{λ_1}^{λ_k} λ ρ(λ) dλ
    cumulative_sum = torch.cat(
        (
            torch.zeros(1, device=grid.device, dtype=grid.dtype),
            torch.cumsum(trap_sum, dim=0),
        )
    )

    # If λρ(λ) integral never becomes negative: no zero-crossing.
    if cumulative_sum[-1] >= 0:
        return full_dim if full_dim is not None else cumulative_dim[-1].item()

    # Find transition j where cumulative_sum crosses from >=0 to <0,
    # i.e.   S_j >= 0 and S_{j+1} < 0
    neg_mask = cumulative_sum < 0
    try:
        j_plus_1 = neg_mask.nonzero(as_tuple=True)[0][0].item()
    except:
        return full_dim if full_dim is not None else cumulative_dim[-1].item()
    j = j_plus_1 - 1

    # Extract boundary values
    S_j = cumulative_sum[j]
    S_j1 = cumulative_sum[j_plus_1]
    D_j = cumulative_dim[j]
    D_j1 = cumulative_dim[j_plus_1]

    # Linear interpolation inside interval [j, j+1],
    # following the continuous Kaplan–Yorke fractional formula:
    # D = D_j + (S_j / (S_j - S_j1)) * (D_{j+1} - D_j)
    frac = S_j / (S_j - S_j1)  # fractional part in dimension interval
    dim_est = D_j + frac * (D_j1 - D_j)

    return dim_est.item()


def indicator_lyapunov_dimension(
    indicator_J: Tensor, indicator_S: Tensor, full_dim: Optional[float] = None
) -> float:
    J, S = indicator_J, indicator_S

    # If the cumulative exponent integral never becomes negative, no cut occurs
    if S[-1] >= 0:
        return full_dim if full_dim is not None else J[-1].item()

    # find zero crossing of S(α)
    idx = torch.where(torch.logical_and(S[:-1] > 0, S[1:] < 0))[0][0]

    S0, S1 = S[idx], S[idx + 1]
    t = S0 / (S0 - S1)

    # interpolate J(α*), it is equal to dimension since S(α*) = 0
    D = (1 - t) * J[idx] + t * J[idx + 1]

    return D.item()


def density_lyapunov_dimension(
    grid: Tensor,
    density: Union[Tensor, tuple[Tensor, Tensor]],
    full_dim: Optional[float] = None,
    dtype=torch.float64,
    mode="hist",
) -> float:
    """
    Return histogram-based, smoothed-density, or indicator-function based
    lyapunov dimension from SLQ outputs.
    """
    assert mode in [
        "hist",
        "smooth",
        "indicator",
    ], f"Expected density mode 'hist', 'smooth' or 'indicator', found '{mode}'"
    if mode == "indicator":
        J, S = density
        assert J.device == S.device, "Expected J and S on the same device"
        J, S = J.to(dtype), S.to(dtype)
        return indicator_lyapunov_dimension(J, S, full_dim=full_dim)

    assert (
        grid.device == density.device
    ), "Expected bins/grid and density on the same device"
    grid, density = grid.to(dtype), density.to(dtype)
    if mode == "hist":
        bin_centers = (grid[1:] + grid[:-1]) / 2.0
        grid = bin_centers  # use bin centers as grid and do the smooth version

    return smooth_lyapunov_dimension(grid, density, full_dim=full_dim)
