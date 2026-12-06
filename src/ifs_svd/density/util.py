import matplotlib.pyplot as plt

import torch

from ifs_svd.util.typing import *


__all__ = ["smooth_density_from_samples", "plot_spectral_density"]


def smooth_density_from_samples(
    ritz_values: torch.Tensor,
    weights: torch.Tensor,
    energy_grid: torch.Tensor,
    kernel: Literal["gaussian", "lorentzian"],
    broadening: float,
) -> torch.Tensor:
    """
    Generates a smooth spectral density curve from discrete Ritz values and weights
    by convolving with a specified kernel.

    Args:
        ritz_values (torch.Tensor): A 1D tensor of Ritz values (quadrature nodes).
        weights (torch.Tensor): A 1D tensor of corresponding weights.
        energy_grid (torch.Tensor): A 1D tensor of energy points where the density will be evaluated.
        kernel (Literal['gaussian', 'lorentzian']): The smoothing kernel to use.
        broadening (float): The broadening parameter (sigma for Gaussian, gamma for Lorentzian).

    Returns:
        torch.Tensor: A 1D tensor representing the smoothed density on the energy_grid.
    """
    if broadening <= 0:
        raise ValueError("Broadening parameter must be positive.")
    # Reshape for broadcasting:
    # ritz_values: [num_ritz_values, 1]
    # energy_grid: [1, num_grid_points]
    ritz_values = ritz_values.unsqueeze(1)
    energy_grid = energy_grid.unsqueeze(0)

    if kernel == "gaussian":
        # Gaussian kernel: (1 / (sqrt(2*pi)*sigma)) * exp(-x^2 / (2*sigma^2))
        prefactor = 1.0 / (broadening * torch.sqrt(torch.tensor(2.0 * torch.pi, device=ritz_values.device)))
        exponent = -((energy_grid - ritz_values) ** 2) / (2 * broadening**2)
        kernel_matrix = prefactor * torch.exp(exponent)

    elif kernel == "lorentzian":
        # Lorentzian kernel: (1/pi) * (gamma / (x^2 + gamma^2))
        prefactor = broadening / torch.pi
        denominator = (energy_grid - ritz_values) ** 2 + broadening**2
        kernel_matrix = prefactor / denominator

    else:
        raise ValueError(f"Unknown kernel '{kernel}'. Choose 'gaussian' or 'lorentzian'.")

    # The density is the weighted sum of the kernels for each Ritz value
    # weights are [1, num_ritz_values]
    # kernel_matrix is [num_ritz_values, num_grid_points]
    # result is [1, num_grid_points]
    density = torch.matmul(weights.unsqueeze(0), kernel_matrix)

    return density.squeeze(0)


def plot_spectral_density(
    true_density_hist: Optional[torch.Tensor] = None,
    hist_bins: Optional[torch.Tensor] = None,
    hist_density: Optional[torch.Tensor] = None,
    hist_std_err: Optional[torch.Tensor] = None,
    smooth_density: Optional[torch.Tensor] = None,
    smooth_grid: Optional[torch.Tensor] = None,
    smooth_std_err: Optional[torch.Tensor] = None,
    deflated_eigenvalues: Optional[torch.Tensor] = None,
    title: str = "Spectral Density Estimation",
    output_file: Optional[str] = None,
    xlims=None,
):
    """A comprehensive plotting utility for spectral densities."""
    plt.figure(figsize=(12, 7))
    plt.title(title)
    plt.xlabel("Eigenvalue")
    plt.ylabel("Density of States")

    if true_density_hist is not None and hist_bins is not None:
        plt.stairs(
            true_density_hist.cpu().numpy(),
            hist_bins.cpu().numpy(),
            label="True Density (from diagonalization)",
            color="black",
            linewidth=2.5,
            zorder=5,
        )

    if hist_density is not None and hist_bins is not None:
        if hist_std_err is None:
            plt.stairs(
                hist_density.cpu().numpy(),
                hist_bins.cpu().numpy(),
                label="SLQ Histogram Estimate",
                color="darkorange",
                linestyle="--",
                linewidth=2,
            )
        else:
            bin_centers = (hist_bins[:-1] + hist_bins[1:]) / 2
            est_density_np = hist_density.cpu().numpy()

            # Plot SLQ Estimated Density
            plt.plot(
                bin_centers.cpu().numpy(),
                est_density_np,
                label="SLQ Estimate",
                color="red",
                marker="o",
                linestyle="--",
                linewidth=2,
            )

            std_err_np = hist_std_err.cpu().numpy()
            plt.fill_between(
                bin_centers.cpu().numpy(),
                est_density_np - std_err_np,
                est_density_np + std_err_np,
                color="red",
                alpha=0.2,
                label="Standard Error",
            )

    if smooth_density is not None and smooth_grid is not None:
        plt.plot(
            smooth_grid.cpu().numpy(),
            smooth_density.cpu().numpy(),
            label="Smoothed Density (SLQ/KPM)",
            color="red",
            linewidth=2,
            zorder=10,
        )
        if smooth_std_err is not None:
            plt.fill_between(
                smooth_grid.cpu().numpy(),
                (smooth_density - smooth_std_err).cpu().numpy(),
                (smooth_density + smooth_std_err).cpu().numpy(),
                color="red",
                alpha=0.2,
                label="Standard Error",
            )

    if deflated_eigenvalues is not None:
        y_max = plt.gca().get_ylim()[1]
        plt.vlines(
            deflated_eigenvalues.cpu().numpy(),
            ymin=0,
            ymax=y_max * 0.9,
            color="purple",
            linestyle="-.",
            linewidth=2,
            label=f"Deflated Eigenvalues ({len(deflated_eigenvalues)})",
        )
    if xlims is not None:
        plt.xlim(xlims)

    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    if output_file:
        plt.savefig(output_file, dpi=300)
        print(f"Plot saved to {output_file}")

    plt.show()
