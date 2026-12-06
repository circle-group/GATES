import time
import numpy as np
import scipy
import scipy.linalg
from matplotlib import pyplot as plt

import torch

from ifs_svd.lanczos import LanczosTorch
from ifs_svd.mvp_operator import MVPOperator, IdentityMVPOperator, MatrixMVPOperator
from ifs_svd.util.typing import *

from ifs_svd.density.util import smooth_density_from_samples, plot_spectral_density
from ifs_svd.density.analysis import calculate_trace

__all__ = ["KernelPolynomialMethodTorch"]

class KernelPolynomialMethodTorch:
    """
    Estimates the spectral density using the Kernel Polynomial Method (KPM).

    KPM expands the density of states into a series of Chebyshev polynomials and
    uses a stochastic trace estimation to find the expansion coefficients (moments).
    It is highly memory-efficient and often achieves higher resolution for a
    given number of matrix-vector products compared to SLQ, especially for the
    interior of the spectrum.
    """

    def __init__(
        self,
        mvp_op: Union[MVPOperator, Tensor],
        check_symmetry: bool = False,
        operation_dtype: Optional[torch.dtype] = None,
    ):
        """
        Initializes the KPM estimator.

        Args:
            matrix (any): A symmetric square matrix or a callable matvec function.
            device (torch.device): The device to run computations on.
            dtype (torch.dtype, optional): Data type for tensors. Defaults to torch.float32.
        """
        self.lanczos = LanczosTorch(mvp_op, check_symmetry=check_symmetry, operation_dtype=operation_dtype)

        self.mvp_op = mvp_op
        self.N = self.lanczos.N
        self.device = self.lanczos.device
        self.dtype = self.lanczos.dtype
        self.op_dtype = self.lanczos.op_dtype

    def _get_spectral_bounds(self, lanczos_steps: int, reortho_mode: str, verbosity: int = 0) -> Tuple[float, float]:
        """Estimates spectral bounds to scale the operator to the [-1, 1] interval."""
        if verbosity > 0:
            print("Estimating spectral bounds for KPM scaling...")
        # A small number of Lanczos steps is usually sufficient to find the spectral edges.
        alphas, betas = self.lanczos.run(
            torch.randn(self.N, device=self.device, dtype=self.dtype),
            num_steps=lanczos_steps,
            reortho_mode=reortho_mode,
        )
        T = self.lanczos.get_tridiagonal_matrix(alphas, betas)
        if T.numel() == 0:
            raise RuntimeError("Failed to estimate KPM spectral bounds.")
        ritz_values = torch.linalg.eigvalsh(T)

        e_min = ritz_values.min().item()
        e_max = ritz_values.max().item()

        return e_min, e_max
    
    def _get_center_scale(self, e_min: float, e_max: float):
        # Add a small safety margin
        center = (e_max + e_min) / 2
        half_width = (e_max - e_min) / 2
        scale = half_width * 1.05
        return center, scale

    def estimate_density(
        self,
        num_moments: int,
        num_vectors: int,
        num_grid_points: int,
        vector_dist: Literal["rademacher", "gaussian"] = "gaussian",
        bounds_lanczos_steps: int = 30,
        bounds_lanczos_reortho_mode: str = "none",
        spectral_bounds: Optional[Tuple[float, float]] = None,
        verbosity: int = 0,
    ) -> Dict[str, Any]:
        """
        Performs the KPM estimation.

        Args:
            num_moments (int): The number of Chebyshev moments to compute. This determines the resolution.
            num_vectors (int): The number of random vectors for the stochastic trace estimation.
            num_grid_points (int): The number of points on the energy grid for the final density.

        Returns:
            Dict[str, Any]: A dictionary containing 'smooth_density' and 'smooth_grid'.
        """
        if vector_dist not in ["rademacher", "gaussian"]:
            raise ValueError(f"Unknown vector_dist '{vector_dist}'. Choose 'rademacher' or 'gaussian'.")
        
        if spectral_bounds is None:
            spectral_bounds = self._get_spectral_bounds(
                bounds_lanczos_steps, bounds_lanczos_reortho_mode, verbosity=verbosity
            )
        e_min, e_max = spectral_bounds
        center, scale = self._get_center_scale(e_min, e_max)
        if verbosity > 0:
            print(f"KPM operator will be scaled with center={center:.3f} and scale={scale:.3f} (e_min={e_min:.2f}, e_max={e_max:.2f})")

        """Applies the affine transformation to map eigenvalues to [-1, 1]."""
        mvp_op = MatrixMVPOperator(self.mvp_op)
        I_op =  IdentityMVPOperator(self.mvp_op.shape[-1], dtype=self.mvp_op.dtype, device=self.mvp_op.device)
        scaled_op = (mvp_op - center * I_op) / scale

        # --- Stochastic Moment Calculation ---
        moments = torch.zeros(num_moments, device=self.device, dtype=self.dtype)
        for _ in range(num_vectors):
            # Generate a random vector
            if vector_dist == "rademacher":
                v = torch.randint(0, 2, (self.N,), device=self.device, dtype=self.dtype) * 2 - 1
            elif vector_dist == "gaussian":
                v = torch.randn(self.N, device=self.device, dtype=self.dtype)

            # Chebyshev recurrence: T_k(x) = 2*x*T_{k-1}(x) - T_{k-2}(x)
            # We compute moments mu_k = <v|T_k(A_scaled)|v>
            t_k_minus_1 = v
            moments[0] += torch.dot(v, t_k_minus_1)

            t_k = scaled_op @ v
            moments[1] += torch.dot(v, t_k)

            for k in range(2, num_moments):
                t_k_plus_1 = 2 * scaled_op @ t_k - t_k_minus_1
                moments[k] += torch.dot(v, t_k_plus_1)
                t_k_minus_1, t_k = t_k, t_k_plus_1

        moments /= num_vectors

        # --- Density Reconstruction ---
        # Apply Jackson kernel for damping to reduce Gibbs oscillations
        k = torch.arange(num_moments, device=self.device, dtype=self.dtype)
        N = float(num_moments)
        g_jackson = (
            (N - k + 1) * torch.cos(torch.pi * k / (N + 1))
            + torch.sin(torch.pi * k / (N + 1)) / np.tan(torch.pi / (N + 1))
        ) / (N + 1)
        damped_moments = moments * g_jackson

        # Reconstruct density using the cosine series expansion on a grid in [-1, 1]
        grid_scaled = torch.cos(
            torch.pi * (torch.arange(num_grid_points, device=self.device, dtype=self.dtype) + 0.5) / num_grid_points
        )

        # Create a matrix of Chebyshev polynomials evaluated at grid points
        chebyshev_matrix = torch.cos(
            torch.outer(torch.arange(num_moments, device=self.device, dtype=self.dtype), torch.acos(grid_scaled))
        )

        # Sum the series
        density_scaled = (1.0 / torch.pi / torch.sqrt(1 - grid_scaled**2)) * (
            damped_moments[0] + 2 * torch.sum(damped_moments[1:].view(-1, 1) * chebyshev_matrix[1:], dim=0)
        )

        # Scale back to the original energy range
        grid_original = grid_scaled * scale + center
        density_original = density_scaled / scale

        # Sort grid for plotting
        sorted_indices = torch.argsort(grid_original)

        return {
            "smooth_grid": grid_original[sorted_indices],
            "smooth_density": density_original[sorted_indices],
        }

# --- Example Usage ---
if __name__ == "__main__":    
    # Configuration
    matrix_size = 1000
    num_moments = 200
    num_vectors = 50
    num_grid_points = 800

    lanczos_steps = 100
    num_random_vectors = 200
    num_hist_bins = 100
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    dtype = torch.float32

    print("--- KPM Spectral Density Estimation ---")
    print(f"Matrix size: {matrix_size}x{matrix_size}")
    print(f"Number of moments: {num_moments}")
    print(f"Number of vectors: {num_vectors}\n")
    print(f"Number of grid points: {num_grid_points}\n")

    # Create a sample symmetric matrix (e.g., from a Gaussian Orthogonal Ensemble)
    A_rand = torch.randn(matrix_size, matrix_size, device=device, dtype=dtype)
    A_symmetric = (A_rand + A_rand.T) / np.sqrt(2 * matrix_size)  # Normalization for GOE

    from ifs_svd.density.slq import StochasticLanczosQuadratureTorch
    # Instantiate and run the SLQ algorithm
    slq = StochasticLanczosQuadratureTorch(mvp_op=A_symmetric)

    start_time = time.time()
    results = slq.estimate_density(
        num_vectors=num_random_vectors,
        lanczos_steps=lanczos_steps,
        vector_dist="rademacher",
        reortho_mode="none",
        num_bins=num_hist_bins,
        num_grid_points=num_grid_points,
        kernel="gaussian",
        broadening=0.05,
        verbosity=1,
    )
    end_time = time.time()

    est_density, std_err_density, bins = results["hist_density"], results["hist_std_err"], results["hist_bins"]
    smooth_density, std_err_smooth, smooth_grid = results["smooth_density"], results["smooth_std_err"], results["smooth_grid"]

    print(f"\nSLQ estimation completed in {end_time - start_time:.2f} seconds.")

    kpm = KernelPolynomialMethodTorch(
        mvp_op=A_symmetric
    )

    start_time = time.time()
    kpm_results = kpm.estimate_density(
        num_moments=num_moments,
        num_vectors=num_vectors,
        num_grid_points=num_grid_points,
        verbosity=1,
    )
    end_time = time.time()

    kpm_grid, kpm_density = kpm_results["smooth_grid"], kpm_results["smooth_density"]

    print(f"\nKPM estimation completed in {end_time - start_time:.2f} seconds.")
    print(kpm_density)
    print(kpm_grid)


    # Calculate error against the true density
    l1_error, true_density = slq.calculate_error(est_density, bins)
    print(f"SLQ L1 Distance (Error): {l1_error:.4f}\n")
    
    plot_spectral_density(
        true_density_hist=true_density, 
        hist_bins=bins, 
        hist_density=est_density,
        smooth_grid=smooth_grid,
        smooth_density=smooth_density,
        title="Spectral Density Estimation - SLQ",
    )
    plot_spectral_density(
        true_density_hist=true_density, 
        hist_bins=bins, 
        hist_density=est_density,
        smooth_grid=kpm_grid,
        smooth_density=kpm_density,
        title="Spectral Density Estimation - KPM",
    )

    trace_A = calculate_trace(
        density=results['hist_density'],
        grid=results['hist_bins'],
        func=lambda x: x
    )
    print(f"Estimated tr(A): {trace_A:.4f}")
    print(f"True tr(A): {torch.trace(A_symmetric).item():.4f}")
    true_trace_check = calculate_trace(
        density=true_density,
        grid=results['hist_bins'],
        func=lambda x: x
    )
    print(f"True tr(A) estimated: {true_trace_check:.4f}")

    # Calculate the Estrada Index, tr(exp(A))
    estrada_index = calculate_trace(
        density=results['hist_density'],
        grid=results['hist_bins'],
        func=torch.exp
    )
    print(f"Estimated Estrada Index tr(exp(A)): {estrada_index:.4f}")

    # For validation:
    true_eigenvalues = torch.linalg.eigvalsh(A_symmetric)
    true_estrada = torch.sum(torch.exp(true_eigenvalues)).item()
    print(f"True Estrada Index: {true_estrada:.4f}")
    print("   ")

    trace_A = calculate_trace(
        density=results['smooth_density'],
        grid=results['smooth_grid'],
        func=lambda x: x
    )
    print(f"Estimated tr(A) Smooth: {trace_A:.4f}")
    print(f"True tr(A): {torch.trace(A_symmetric).item():.4f}")

    # Calculate the Estrada Index, tr(exp(A))
    estrada_index = calculate_trace(
        density=results['smooth_density'],
        grid=results['smooth_grid'],
        func=torch.exp
    )
    print(f"Estimated Estrada Index tr(exp(A)) Smooth: {estrada_index:.4f}")
    
    # For validation:
    true_eigenvalues = torch.linalg.eigvalsh(A_symmetric)
    true_estrada = torch.sum(torch.exp(true_eigenvalues)).item()
    print(f"True Estrada Index: {true_estrada:.4f}")
    print("   ")

    trace_A = calculate_trace(
        density=kpm_results['smooth_density'],
        grid=kpm_results['smooth_grid'],
        func=lambda x: x
    )
    print(f"KPM Estimated tr(A) Smooth: {trace_A:.4f}")
    print(f"KPM True tr(A): {torch.trace(A_symmetric).item():.4f}")

    # Calculate the Estrada Index, tr(exp(A))
    estrada_index = calculate_trace(
        density=kpm_results['smooth_density'],
        grid=kpm_results['smooth_grid'],
        func=torch.exp
    )
    print(f"KPM Estimated Estrada Index tr(exp(A)) Smooth: {estrada_index:.4f}")

    # For validation:
    true_eigenvalues = torch.linalg.eigvalsh(A_symmetric)
    true_estrada = torch.sum(torch.exp(true_eigenvalues)).item()
    print(f"KPM True Estrada Index: {true_estrada:.4f}")
    print("   ")