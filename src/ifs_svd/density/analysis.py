import torch
from ifs_svd.util.typing import *

__all__ = [
    "calculate_trace"
]

def calculate_trace(
    density: torch.Tensor,
    grid: torch.Tensor,
    func: Callable[[torch.Tensor], torch.Tensor]
) -> float:
    """
    Calculates the trace of a function of a matrix, tr(f(A)), from its spectral density.

    This function performs the numerical integration: tr(f(A)) = ∫ f(E)ρ(E) dE,
    where ρ(E) is the spectral density (density of states).

    Args:
        density (torch.Tensor): The spectral density. This can be a binned histogram
                                (with units of states per unit energy) or a smooth curve.
        grid (torch.Tensor): The energy axis. This should be the bin edges for a
                             histogram or the grid points for a smooth curve.
        func (Callable): A function that can be applied element-wise to a tensor
                         of energy values (e.g., lambda x: x, torch.exp, etc.).

    Returns:
        float: The estimated value of tr(f(A)).
    """
    # The device and dtype should be inferred from the inputs for consistency.
    device = density.device
    dtype = density.dtype

    if grid.shape[0] == density.shape[0] + 1:
        # --- Histogram Case ---
        # 'grid' represents bin edges.
        bin_centers = (grid[:-1] + grid[1:]) / 2.0
        bin_width = (grid[1] - grid[0]).item()
        
        # Apply the user-provided function to the energy at each bin center.
        func_values = func(bin_centers.to(device=device, dtype=dtype))
        
        # The integral is approximated as the sum of f(E_i) * rho(E_i) * dE over all bins.
        # Since 'density' is already ρ(E), we just need to multiply by the bin width dE.
        trace = torch.sum(func_values * density * bin_width)
        
    elif grid.shape[0] == density.shape[0]:
        # --- Smooth Curve Case ---
        # 'grid' represents the points on the energy axis.
        func_values = func(grid.to(device=device, dtype=dtype))
        
        # Use the trapezoidal rule for a more accurate numerical integration.
        trace = torch.trapezoid(func_values * density, grid)
        
    else:
        raise ValueError(
            "Shape mismatch between density and grid. For a histogram, len(grid) "
            f"({grid.shape[0]}) should be len(density) + 1 ({density.shape[0] + 1}). "
            f"For a smooth curve, they should be the same length."
        )
        
    return trace.item()
