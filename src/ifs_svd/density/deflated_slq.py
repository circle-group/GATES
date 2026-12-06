import time
import numpy as np
import scipy
import scipy.linalg
from matplotlib import pyplot as plt

import torch

from ifs_svd.lanczos import LanczosTorch
from ifs_svd.mvp_operator import MVPOperator, MatrixMVPOperator, IdentityMVPOperator
from ifs_svd.util.typing import *

from ifs_svd.density.slq import StochasticLanczosQuadratureTorch
from ifs_svd.density.util import smooth_density_from_samples, plot_spectral_density
from ifs_svd.density.analysis import calculate_trace

__all__ = ["DeflatedSLQTorch"]


class DeflatedSLQTorch:
    """
    Performs SLQ on a deflated operator to improve resolution on the bulk spectrum.
    This is a fully matrix-free implementation.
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
        # Use a robust reortho mode and enough steps to resolve the extremes
        alphas, betas, Q = lanczos_for_evecs.run(
            torch.randn(self.N, device=self.device, dtype=self.dtype),
            num_steps=lanczos_steps_defl,
            reortho_mode=lanczos_init_reortho,  # Partial is a good balance for finding evecs
            return_q=True,
        )
        T = lanczos_for_evecs.get_tridiagonal_matrix(alphas, betas)
        ritz_values, ritz_vectors_T = torch.linalg.eigh(T)

        # Sort to find the extremal values (by magnitude)
        sorted_indices = torch.argsort(torch.abs(ritz_values), descending=True)
        self.deflation_evals = ritz_values[sorted_indices[:num_deflation_vecs]]
        
        # Reconstruct the Ritz vectors (approximate eigenvectors) of the original operator
        ritz_vectors_A = Q @ ritz_vectors_T[:, sorted_indices[:num_deflation_vecs]]
        self.deflation_vecs = ritz_vectors_A
        if verbosity > 0:
            print("Found deflation eigenvectors. Ready for SLQ on the bulk.")
        
        # Step 2: Create the deflated operator
        self.deflated_op = self._create_deflated_operator(self.deflation_vecs)

        # Step 3: Instantiate SLQ with the new deflated operator
        self.slq_solver = StochasticLanczosQuadratureTorch(self.deflated_op, check_symmetry=check_symmetry, operation_dtype=operation_dtype)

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
        Runs the SLQ estimation on the deflated system.
        Arguments are passed to the underlying `slq_solver.estimate` method.
        """
        results = self.slq_solver.estimate_density(*args, **kwargs)
        results["deflated_eigenvalues"] = self.get_deflated_eigenvalues()
        return results

    def get_deflated_eigenvalues(self) -> torch.Tensor:
        return self.deflation_evals

if __name__ == "__main__":
    # --- Configuration ---
    matrix_size = 500
    lanczos_steps_bulk = 50  # Steps for the bulk estimation
    # Use more steps for the deflation run to ensure outliers are found accurately
    lanczos_steps_defl = 100
    num_random_vectors = 100
    num_deflation_vecs = 2  # Number of outlier eigenvalues to find and deflate
    dtype = torch.float32
    
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("CUDA is available. Running on GPU.")
    else:
        device = torch.device("cpu")
        print("CUDA not available. Running on CPU.")

    # --- Matrix Creation with Outlier Eigenvalues ---
    print(f"\nCreating a {matrix_size}x{matrix_size} matrix with {num_deflation_vecs} outliers...")
    # 1. Create the bulk part of the spectrum (e.g., GOE matrix with eigenvalues in [-2, 2])
    A_bulk_rand = torch.randn(matrix_size, matrix_size, device=device, dtype=dtype)
    A_bulk = (A_bulk_rand + A_bulk_rand.T) / np.sqrt(2 * matrix_size)
    
    # 2. Create the outlier part by adding large diagonal elements
    outlier_matrix = torch.zeros(matrix_size, matrix_size, device=device, dtype=dtype)
    outlier_values = torch.tensor([10.0, -10.0], device=device, dtype=dtype)
    for i in range(num_deflation_vecs):
        outlier_matrix[i, i] = outlier_values[i]
        
    # 3. Combine them to create the final matrix
    A_full = A_bulk + outlier_matrix
    
    # The DeflatedSLQ class is designed to work with matrix-free operators.
    # We define the matrix-vector product function for our full matrix.
    matvec_fn = MatrixMVPOperator(A_full, hermitian=True)

    # --- 1. Standard SLQ (for comparison) ---
    print("\n--- Running Standard SLQ (Expects Poor Bulk Resolution) ---")
    slq_standard = StochasticLanczosQuadratureTorch(A_full)
    results_standard = slq_standard.estimate_density(
        num_vectors=num_random_vectors,
        lanczos_steps=lanczos_steps_bulk,
        num_grid_points=300,
        kernel='gaussian',
        broadening=0.1,  # A broader kernel is needed due to the large spectral width
        num_bins=None,
    )
    
    # --- 2. Deflated SLQ ---
    print("\n--- Running Deflated SLQ (Expects High Bulk Resolution) ---")
    
    # The DeflatedSLQ class handles the two-stage process automatically:
    # 1. Finds extremal eigenvectors using a matrix-free Lanczos run.
    # 2. Creates a deflated operator internally.
    # 3. Runs SLQ on the deflated operator to resolve the bulk.
    deflated_slq = DeflatedSLQTorch(
        matvec_fn,
        num_deflation_vecs=num_deflation_vecs,
        lanczos_steps_defl=lanczos_steps_defl,
        lanczos_init_reortho="partial"
    )
    
    results_deflated = deflated_slq.estimate_density(
        num_vectors=num_random_vectors,
        lanczos_steps=lanczos_steps_bulk,
        num_grid_points=300,
        kernel='gaussian',
        broadening=0.05,  # A narrower kernel can be used due to smaller spectral width
        num_bins=None,
        verbosity=1,
    )

    # --- 3. Plotting ---
    # For validation, we compute the true eigenvalues of the full and bulk matrices.
    true_eigenvalues_full = torch.linalg.eigvalsh(A_full)
    true_eigenvalues_bulk = torch.linalg.eigvalsh(A_bulk)

    std_grid = results_standard['smooth_grid']
    half_step_std = (std_grid[1] - std_grid[0]) / 2.0
    bins_std = torch.cat([std_grid - half_step_std, std_grid[-1:] + half_step_std])
    
    true_density_hist_std, _ = torch.histogram(
        true_eigenvalues_full.cpu(),
        bins=bins_std.cpu()
    )
    # Normalize it by bin width to be a true density
    bin_width_std = (bins_std[1] - bins_std[0]).item()
    true_density_hist_std /= bin_width_std

    plot_spectral_density(
        title="Standard SLQ on Matrix with Outliers (Poor Bulk Resolution)",
        true_density_hist=true_density_hist_std,
        hist_bins=bins_std,
        smooth_density=results_standard.get('smooth_density'),
        smooth_grid=results_standard.get('smooth_grid'),
        smooth_std_err=results_standard.get('smooth_std_err')
    )

    # --- Plot for deflated SLQ ---
    # Create histogram bins that match the grid of the deflated SLQ result.
    deflated_grid = results_deflated['smooth_grid']
    half_step_deflated = (deflated_grid[1] - deflated_grid[0]) / 2.0
    bins_deflated = torch.cat([deflated_grid - half_step_deflated, deflated_grid[-1:] + half_step_deflated])

    # Calculate the true density histogram for the bulk
    true_density_hist_deflated, _ = torch.histogram(
        true_eigenvalues_full.cpu(),
        bins=bins_deflated.cpu()
    )
    # Normalize it
    bin_width_deflated = (bins_deflated[1] - bins_deflated[0]).item()
    true_density_hist_deflated /= bin_width_deflated

    plot_spectral_density(
        title="Deflated SLQ on Matrix with Outliers (High Bulk Resolution)",
        true_density_hist=true_density_hist_std,
        hist_bins=bins_std,
        smooth_density=results_deflated.get('smooth_density'),
        smooth_grid=results_deflated.get('smooth_grid'),
        smooth_std_err=results_deflated.get('smooth_std_err'),
        deflated_eigenvalues=results_deflated.get('deflated_eigenvalues')
    )