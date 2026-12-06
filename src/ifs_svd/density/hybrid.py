import time
import numpy as np
import scipy
import scipy.linalg
from matplotlib import pyplot as plt

import torch

from ifs_svd.lanczos import LanczosTorch
from ifs_svd.density.kpm import KernelPolynomialMethodTorch
from ifs_svd.mvp_operator import MVPOperator, IdentityMVPOperator, MatrixMVPOperator
from ifs_svd.util.typing import *

from ifs_svd.density.util import smooth_density_from_samples, plot_spectral_density
from ifs_svd.density.analysis import calculate_trace

__all__ = ["HybridDeflatedMethodTorch"]


class HybridDeflatedMethodTorch:
    """
    A hybrid method that uses Lanczos to deflate extremal eigenvalues and KPM
    to compute the spectral density of the remaining bulk.
    """

    def __init__(
        self,
        mvp_op: Union[MVPOperator, Tensor],
        num_deflation_vecs: int,
        lanczos_steps_defl: int,
        lanczos_init_reortho: Optional[str] = "none",
        check_symmetry: bool = False,
        operation_dtype: Optional[torch.dtype] = None,
        verbosity: int = 0,
    ):
        if verbosity > 0:
            print(f"Performing initial Lanczos run to find {num_deflation_vecs} extremal eigenvectors for deflation...")

        lanczos_for_evecs = LanczosTorch(mvp_op, check_symmetry=check_symmetry, operation_dtype=operation_dtype)

        self.mvp_op = mvp_op
        self.N = lanczos_for_evecs.N
        self.device = lanczos_for_evecs.device
        self.dtype = lanczos_for_evecs.dtype
        self.op_dtype = lanczos_for_evecs.op_dtype

        # Step 1: Find extremal eigenvectors using a matrix-free method (Lanczos)
        alphas, betas, Q = lanczos_for_evecs.run(
            torch.randn(self.N, device=self.device, dtype=self.dtype),
            num_steps=lanczos_steps_defl,
            reortho_mode=lanczos_init_reortho,  # Partial is a good balance for finding evecs
            return_q=True,
        )
        T = lanczos_for_evecs.get_tridiagonal_matrix(alphas, betas)
        ritz_values, ritz_vectors_T = torch.linalg.eigh(T)

        sorted_indices = torch.argsort(torch.abs(ritz_values), descending=True)
        self.deflation_evals = ritz_values[sorted_indices[:num_deflation_vecs]]

        ritz_vectors_A = Q @ ritz_vectors_T[:, sorted_indices[:num_deflation_vecs]]
        if verbosity > 0:
            print("Found deflation eigenvectors. Ready for KPM on the bulk.")

        # Step 2: Create the deflated operator
        self.deflated_op = self._create_deflated_operator(ritz_vectors_A)

        # Step 3: Instantiate KPM with the new deflated operator
        self.kpm_solver = KernelPolynomialMethodTorch(self.deflated_op, check_symmetry, operation_dtype)

    def _create_deflated_operator(self, vecs: torch.Tensor):
        """Creates a matrix-free operator that applies P @ A @ P."""

        V = MatrixMVPOperator(vecs)

        # P @ A @ P @ x = (I-VV')A(I-VV')x = A(x-VV'x) - VV'(A(x-VV'x))
        x_proj_op = IdentityMVPOperator(self.N, device=V.device, dtype=V.dtype) - V @ V.T
        Ax_ortho = self.mvp_op @ x_proj_op
        PAx_ortho = x_proj_op @ Ax_ortho

        return PAx_ortho

    def estimate_density(self, *args, **kwargs):
        """
        Runs the KPM estimation on the deflated system.
        Arguments are passed to the underlying `kpm_solver.estimate` method.
        """
        results = self.kpm_solver.estimate_density(*args, **kwargs)
        results["deflated_eigenvalues"] = self.get_deflated_eigenvalues()
        return results

    def get_deflated_eigenvalues(self) -> torch.Tensor:
        return self.deflation_evals


if __name__ == "__main__":
    # --- Configuration ---
    matrix_size = 500
    # Use more steps for the deflation run to ensure outliers are found accurately
    lanczos_steps_defl = 100
    num_deflate = 4  # Deflate 2 lowest and 2 highest eigenvalues
    dtype = torch.float32

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("CUDA is available. Running on GPU.")
    else:
        device = torch.device("cpu")
        print("CUDA not available. Running on CPU.")

    # --- Matrix Creation with Outliers ---
    print(f"\nCreating a {matrix_size}x{matrix_size} matrix with {num_deflate} outliers...")
    A_bulk_rand = torch.randn(matrix_size, matrix_size, device=device, dtype=dtype)
    A_bulk = (A_bulk_rand + A_bulk_rand.T) / np.sqrt(2 * matrix_size)

    outlier_matrix = torch.zeros(matrix_size, matrix_size, device=device, dtype=dtype)
    outlier_values = torch.tensor([-15.0, -12.0, 12.0, 15.0], device=device, dtype=dtype)
    for i in range(num_deflate):
        outlier_matrix[i, i] = outlier_values[i]

    A_full = A_bulk + outlier_matrix

    # --- Run Hybrid Method ---
    hybrid_runner = HybridDeflatedMethodTorch(
        A_full,
        num_deflation_vecs=num_deflate,
        lanczos_steps_defl=lanczos_steps_defl,
        lanczos_init_reortho="partial"
    )

    results = hybrid_runner.estimate_density(
        num_moments=200, 
        num_vectors=50, 
        num_grid_points=800, 
        verbosity=1,
    )

    # --- Plotting ---
    true_eigenvalues_full = torch.linalg.eigvalsh(A_full)
    true_eigenvalues_bulk = torch.linalg.eigvalsh(A_bulk)

    num_bins = 400
    true_density_hist_std, bins = torch.histogram(
        true_eigenvalues_full.cpu(),
        bins=num_bins
    )

    bin_width = (true_eigenvalues_full.max() - true_eigenvalues_full.min()) / num_bins
    true_density_normalized = true_density_hist_std / bin_width.cpu()

    plot_spectral_density(
        title="Hybrid Method: Lanczos Deflation + KPM on Bulk",
        smooth_density=results.get("smooth_density"),
        smooth_grid=results.get("smooth_grid"),
        deflated_eigenvalues=results.get("deflated_eigenvalues"),
        true_density_hist=true_density_normalized,
        hist_bins=bins,
    )
