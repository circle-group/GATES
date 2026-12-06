import time
import numpy as np
import scipy
import scipy.linalg
from matplotlib import pyplot as plt

import torch

from ifs_svd.block_lanczos import BlockLanczosTorch
from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

from ifs_svd.density.util import plot_spectral_density
from ifs_svd.density.analysis import calculate_trace
from ifs_svd.density.quantity import (
    EstimatedQuantity,
    HistogramQuantity,
    SmoothQuantity,
)

__all__ = ["BlockStochasticLanczosQuadratureTorch"]


class BlockStochasticLanczosQuadratureTorch:
    """
    Estimates the spectral density of a large symmetric matrix using the
    Block Stochastic Lanczos Quadrature (SLQ) method.
    """

    def __init__(
        self,
        mvp_op: Union[MVPOperator, Tensor],
        estimated_quantities: list[EstimatedQuantity],
        check_symmetry: bool = False,
        operation_dtype: Optional[torch.dtype] = None,
        width_margin: float = 0.1,
        min_width: float = 1e-8,
        repeat_init: int = 1,
        transform_fn=None,
    ):
        """
        Initializes the SLQ estimator.

        Args:
            mvp_op (torch.Tensor or MVPOperator): Symmetric matrix tensor or MVP operator.
        """
        self.lanczos = BlockLanczosTorch(
            mvp_op, check_symmetry=check_symmetry, operation_dtype=operation_dtype
        )

        self.mvp_op = mvp_op
        self.N = self.lanczos.N
        self.device = self.lanczos.device
        self.dtype = self.lanczos.dtype
        self.op_dtype = self.lanczos.op_dtype

        assert len(estimated_quantities) > 0
        self.estimated_quantities = estimated_quantities

        self.width_margin = width_margin
        self.min_width = min_width

        self.repeat_init = repeat_init

        self.transform_fn = transform_fn if transform_fn is not None else lambda x: x

    def _get_spectral_bounds(
        self, lanczos_steps: int, reortho_mode: str, block_size: int, verbosity: int = 0
    ) -> Tuple[float, float]:
        """Estimates spectral bounds [e_min, e_max] using a preliminary Lanczos run."""
        if verbosity > 0:
            print("Estimating spectral bounds...")
        min_val, max_val = None, None
        for i in range(self.repeat_init):
            v_probe = torch.randn(
                (self.N, block_size), device=self.device, dtype=self.dtype
            )

            alphas, betas = self.lanczos.run(
                v_probe, lanczos_steps, reortho_mode=reortho_mode
            )
            T = self.lanczos.get_tridiagonal_matrix(alphas, betas)
            # If the Lanczos run fails to produce any steps, raise an error.
            if T.numel() == 0:
                raise RuntimeError(
                    "Failed to estimate spectral bounds. The Lanczos run produced an empty "
                    "tridiagonal matrix. Check if 'lanczos_steps' is > 0 or if the operator is valid."
                )

            ritz_values = torch.linalg.eigvalsh(T)
            ritz_values = self.transform_fn(ritz_values)

            min_iter = ritz_values.min().item()
            max_iter = ritz_values.max().item()
            if min_val is None:
                min_val, max_val = min_iter, max_iter
            else:
                min_val = min(min_val, min_iter)
                max_val = max(max_val, max_iter)
        width = max_val - min_val

        # Use a margin proportional to the spectral width for robustness
        margin = self.width_margin * width
        margin = margin if margin > self.min_width else self.min_width
        e_min = min_val - margin
        e_max = max_val + margin

        if verbosity > 0:
            print(
                f"Spectral range estimated to be [{e_min:.4f}, {e_max:.4f}] with width {width:.5f}"
            )

        return e_min, e_max

    def estimate_density(
        self,
        num_vectors: int,
        lanczos_steps: int,
        block_size: int,
        reortho_mode: Literal[
            "none", "selective", "partial", "full", "full_2", "full_iter"
        ] = "none",
        vector_dist: Literal["rademacher", "gaussian"] = "rademacher",
        verbosity: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Performs SLQ estimation, providing either a binned histogram, a smoothed density, or both.

        Args:
            num_vectors (int): The number of random vectors to average over.
            lanczos_steps (int): The number of Lanczos steps for each vector.
            reortho_mode (str): Reorthogonalization mode for Lanczos.
            vector_dist (str): Distribution for random vectors.
            verbosity (int): Print the algorithm progress if > 0

        Returns:
            A dictionary containing the computed results
        """
        if vector_dist not in ["rademacher", "gaussian"]:
            raise ValueError(
                f"Unknown vector_dist '{vector_dist}'. Choose 'rademacher' or 'gaussian'."
            )
        assert block_size > 0

        if verbosity > 0:
            print(
                f"Running Block SLQ with {num_vectors} random '{vector_dist}' vectors..."
            )
            start_time = time.time()

        e_min, e_max = self._get_spectral_bounds(
            lanczos_steps, reortho_mode, block_size, verbosity=verbosity
        )
        results = {}

        count = 0
        for estimated_quantity in self.estimated_quantities:
            estimated_quantity.to(device=self.device, dtype=self.dtype)
            estimated_quantity.init_step(e_min, e_max, self.N)

        max_repeats = 1000
        for i in range(num_vectors):
            last_err = None
            for repeat in range(max_repeats + 1):
                if repeat >= max_repeats:
                    raise RuntimeError(
                        f"No converging lanczos run in {max_repeats} repeats, last error: {last_err}"
                    )
                try:
                    # Generate a random probing vector
                    if vector_dist == "rademacher":
                        v_start = (
                            torch.randint(
                                0, 2, (self.N, block_size), device=self.device
                            )
                            * 2
                            - 1
                        ).to(self.dtype)
                    elif vector_dist == "gaussian":
                        v_start = torch.randn(
                            (self.N, block_size), device=self.device, dtype=self.dtype
                        )

                    # Orthonormalize probes: Q0 has orthonormal columns (N x B)
                    q0, _ = torch.linalg.qr(v_start, mode="reduced")

                    # Run block Lanczos to get Ritz pairs
                    alphas, betas = self.lanczos.run(
                        q0, lanczos_steps, reortho_mode=reortho_mode
                    )
                    T = self.lanczos.get_tridiagonal_matrix(alphas, betas)
                    if T.numel() == 0:
                        continue  # Skip if Lanczos run was empty for this vector
                    ritz_values, ritz_vectors = torch.linalg.eigh(T)
                    # Found eigenvalues
                    break
                except Exception as e:
                    last_err = e
                    continue

            ritz_values = self.transform_fn(ritz_values)
            # Quadrature weights are sum of the squared first block_size components of T's eigenvectors
            weights = (ritz_vectors[:block_size, :] ** 2).sum(dim=0)
            # Normalize weights (as an alternative to diving N's with block size in estimated quantities)
            weights /= block_size

            count += 1

            for estimated_quantity in self.estimated_quantities:
                estimated_quantity.step(ritz_values, ritz_vectors, weights, count)

            every = max(1, num_vectors // 10)
            if verbosity > 0 and (i + 1) % every == 0:
                print(
                    f"SLQ Step {i+1} / {num_vectors}, {time.time() - start_time:.2f} seconds."
                )

        # --- Finalize results ---
        if count == 0:
            print("Warning: No valid samples were generated.")
            return results

        for estimated_quantity in self.estimated_quantities:
            quantity_results = estimated_quantity.finalize_step(count)
            results.update(quantity_results)

        if verbosity > 0:
            end_time = time.time()
            print(f"SLQ estimation completed in {end_time - start_time:.2f} seconds.")

        return results

    def calculate_error(
        self, estimated_density: torch.Tensor, bins: torch.Tensor
    ) -> Tuple[float, torch.Tensor]:
        """
        Calculates the L1 distance between the estimated density and the true density.

        Args:
            estimated_density (torch.Tensor): The histogram from estimate_density.
            bins (torch.Tensor): The bin edges from estimate_density.

        Returns:
            A tuple containing:
                - l1_error (float): The L1 distance error.
                - true_density (torch.Tensor): The true density histogram.
        """
        if not torch.is_tensor(self.mvp_op):
            raise TypeError(
                "Cannot calculate true eigenvalues for a matrix-free operator."
            )
        print("Calculating true eigenvalues for error comparison (can be slow)...")
        start_time = time.time()
        true_eigenvalues = torch.linalg.eigvalsh(self.mvp_op)
        torch.cuda.synchronize()
        end_time = time.time()
        print(
            f"True eigenvalue calculation completed in {end_time - start_time:.2f} seconds."
        )

        true_density_counts = torch.histogram(
            true_eigenvalues.cpu(), bins=bins.cpu()
        ).hist.to(self.device)
        e_min, e_max = bins[0].item(), bins[-1].item()
        num_bins = len(true_density_counts)
        bin_width = (e_max - e_min) / num_bins
        true_density_normalized = true_density_counts / bin_width

        # Normalize both densities to represent probability distributions for a fair comparison
        estimated_density_sum = estimated_density.sum()
        est_prob_density = (
            estimated_density / estimated_density_sum
            if estimated_density_sum > 0
            else estimated_density
        )
        true_density_sum = true_density_normalized.sum()
        true_prob_density = (
            true_density_normalized / true_density_sum
            if true_density_sum > 0
            else true_density_normalized
        )

        l1_error = torch.sum(torch.abs(est_prob_density - true_prob_density)).item()

        return l1_error, true_density_normalized


# --- Example Usage ---
if __name__ == "__main__":
    # Configuration
    matrix_size = 1000
    lanczos_steps = 100
    block_size = 3
    num_random_vectors = 200
    num_hist_bins = 100
    num_grid_points = 400
    device = (
        torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    )
    dtype = torch.float32

    print("--- SLQ Spectral Density Estimation ---")
    print(f"Matrix size: {matrix_size}x{matrix_size}")
    print(f"Lanczos steps per vector: {lanczos_steps}")
    print(f"Number of random vectors: {num_random_vectors}\n")

    # Create a sample symmetric matrix (e.g., from a Gaussian Orthogonal Ensemble)
    A_rand = torch.randn(matrix_size, matrix_size, device=device, dtype=dtype)
    A_symmetric = (A_rand + A_rand.T) / np.sqrt(
        2 * matrix_size
    )  # Normalization for GOE

    hist_quantity = HistogramQuantity(num_bins=num_hist_bins)
    smooth_quantity = SmoothQuantity(
        num_grid_points=num_grid_points,
        kernel="gaussian",
        broadening=0.05,
    )
    # Instantiate and run the SLQ algorithm
    slq = BlockStochasticLanczosQuadratureTorch(
        mvp_op=A_symmetric, estimated_quantities=[hist_quantity, smooth_quantity]
    )

    start_time = time.time()
    results = slq.estimate_density(
        num_vectors=num_random_vectors,
        lanczos_steps=lanczos_steps,
        block_size=block_size,
        vector_dist="rademacher",
        reortho_mode="full_iter",
        verbosity=1,
    )
    end_time = time.time()

    est_density, std_err_density, bins = (
        results["hist_density"],
        results["hist_std_err"],
        results["hist_bins"],
    )
    smooth_density, std_err_smooth, smooth_grid = (
        results["smooth_density"],
        results["smooth_std_err"],
        results["smooth_grid"],
    )

    print(f"\nSLQ estimation completed in {end_time - start_time:.2f} seconds.")

    # Calculate error against the true density
    l1_error, true_density = slq.calculate_error(est_density, bins)
    print(f"L1 Distance (Error): {l1_error:.4f}\n")

    plot_spectral_density(
        true_density_hist=true_density,
        hist_bins=bins,
        hist_density=est_density,
        smooth_grid=smooth_grid,
        smooth_density=smooth_density,
    )
    plot_spectral_density(
        true_density_hist=true_density,
        hist_bins=bins,
        hist_density=est_density,
        hist_std_err=std_err_density,
        smooth_grid=smooth_grid,
        smooth_density=smooth_density,
        smooth_std_err=std_err_smooth,
        title="Spectral Density Estimation w/ Variance",
    )

    trace_A = calculate_trace(
        density=results["hist_density"], grid=results["hist_bins"], func=lambda x: x
    )
    print(f"Estimated tr(A): {trace_A:.4f}")
    print(f"True tr(A): {torch.trace(A_symmetric).item():.4f}")
    true_trace_check = calculate_trace(
        density=true_density, grid=results["hist_bins"], func=lambda x: x
    )
    print(f"True tr(A) estimated: {true_trace_check:.4f}")

    # Calculate the Estrada Index, tr(exp(A))
    estrada_index = calculate_trace(
        density=results["hist_density"], grid=results["hist_bins"], func=torch.exp
    )
    print(f"Estimated Estrada Index tr(exp(A)): {estrada_index:.4f}")

    # For validation:
    true_eigenvalues = torch.linalg.eigvalsh(A_symmetric)
    true_estrada = torch.sum(torch.exp(true_eigenvalues)).item()
    print(f"True Estrada Index: {true_estrada:.4f}")
    print("   ")

    trace_A = calculate_trace(
        density=results["smooth_density"], grid=results["smooth_grid"], func=lambda x: x
    )
    print(f"Estimated tr(A) Smooth: {trace_A:.4f}")
    print(f"True tr(A): {torch.trace(A_symmetric).item():.4f}")

    # Calculate the Estrada Index, tr(exp(A))
    estrada_index = calculate_trace(
        density=results["smooth_density"], grid=results["smooth_grid"], func=torch.exp
    )
    print(f"Estimated Estrada Index tr(exp(A)) Smooth: {estrada_index:.4f}")

    # For validation:
    true_eigenvalues = torch.linalg.eigvalsh(A_symmetric)
    true_estrada = torch.sum(torch.exp(true_eigenvalues)).item()
    print(f"True Estrada Index: {true_estrada:.4f}")
