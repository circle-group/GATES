import numpy as np
import scipy
import scipy.linalg

import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

__all__ = ["BlockLanczosTorch"]


class BlockLanczosTorch:
    """
    A PyTorch implementation of the Block Lanczos algorithm for symmetric matrices or MVP Operators.

    This algorithm computes the tridiagonal representation (T) of a symmetric operator (A) in a Krylov subspace.
    The eigenvalues of T (Ritz values) provide excellent approximations of the extreme eigenvalues of A.
    """

    def __init__(
        self,
        mvp_op: Union[MVPOperator, Tensor],
        check_symmetry: bool = False,
        operation_dtype: Optional[torch.dtype] = None,
    ):
        """
        Args:
            mvp_op (torch.Tensor or MVPOperator): A symmetric square matrix tensor or MVP operator.
            check_symmetry (bool): Check whether the matrix/operator is symmetric, default False.
            operation_dtype: (torch.dtype, optional): Allows performing internal operations with
                a different dtype than the operator, default None.
        """
        self.shape = mvp_op.shape
        if len(self.shape) != 2:
            raise ValueError(
                "Input matrix or mvp operator must have 2 dimensions, batched input is not yet supported."
            )
        if self.shape[0] != self.shape[1]:
            raise ValueError("Input matrix or mvp operator must be square.")
        self.is_mvp_op = isinstance(mvp_op, MVPOperator)
        if check_symmetry:
            if self.is_mvp_op and not mvp_op.hermitian:
                raise ValueError("Input mvp operator must be symmetric/hermitian.")
            elif not self.is_mvp_op and not torch.allclose(mvp_op, mvp_op.T):
                raise ValueError("Input matrix must be symmetric.")

        self.mvp_op = mvp_op
        self.device = self.mvp_op.device
        self.dtype = self.mvp_op.dtype
        self.op_dtype = operation_dtype if operation_dtype is not None else self.dtype
        self.N = self.shape[0]

    def run(
        self,
        start_matrix: torch.Tensor,
        num_steps: int,
        reortho_mode: Literal["none", "full", "full_2", "full_iter"] = "none",
        return_q: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        """
        Executes the Lanczos iteration with a choice of reorthogonalization strategy.

        Args:
            start_matrix (torch.Tensor): The initial matrix for the block iteration.
            num_steps (int): The number of Lanczos steps to perform.
            reortho_mode (str, optional): The reorthogonalization mode. Defaults to 'none'.
                - 'none': Classic Lanczos. Fastest, lowest memory, but can be numerically unstable
                  for a large number of steps, leading to spurious duplicate eigenvalues.
                - 'full': Reorthogonalizes against all previous basis vectors at every step.
                  Guarantees stability at the highest computational cost.
            return_q (bool, optional): If True, the function also returns the computed basis
                matrix Q. This is required for reconstructing eigenvectors (Ritz vectors).
                Defaults to False.

        Returns:
            Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
            If return_q is False, returns a tuple of (alphas, betas).
            If return_q is True, returns a tuple of (alphas, betas, Q).
            - alphas: Diagonal elements of the tridiagonal matrix T, (num_stepsxBxB)
            - betas: Off-diagonal elements of T, (num_stepsxBxB)
            - Q: The (NxBxnum_steps) matrix of Lanczos basis vectors (if requested).
        """
        if num_steps <= 0:
            raise ValueError("Number of steps must be positive")
        if num_steps > self.N:
            num_steps = self.N
        if len(start_matrix.shape) != 2 or start_matrix.shape[0] != self.N:
            raise ValueError(f"Start matrix must have size {self.N}xB.")
        block_size = start_matrix.shape[1]

        # NxB, BxB
        q, b_prev = torch.linalg.qr(start_matrix)
        q_prev = torch.zeros_like(q)

        alphas = torch.zeros(
            num_steps, block_size, block_size, device=self.device, dtype=self.op_dtype
        )
        betas = torch.zeros(
            num_steps, block_size, block_size, device=self.device, dtype=self.op_dtype
        )

        # The Q matrix is always needed for reortho modes or if it needs to be returned.
        needs_q_matrix = reortho_mode != "none" or return_q

        if needs_q_matrix:
            Q = torch.zeros(
                self.N,
                block_size,
                num_steps + 1,
                device=self.device,
                dtype=self.op_dtype,
            )
            Q[:, :, 0] = q
        elif reortho_mode == "none":  # 'none' mode
            Q = None
        else:
            raise ValueError(f"Unknown reorthogonalization mode {reortho_mode}")

        for j in range(num_steps):
            # Matrix Vector Product
            a_q = (self.mvp_op @ q.to(self.dtype)).to(self.op_dtype)
            w = a_q - q_prev @ b_prev.T
            alpha = q.T @ w

            # for symmetric input and orthonormal q, alpha should be symmetric,
            # but floating point errors can accumulate, ensure alpha remains symmetric
            alpha = 0.5 * (alpha + alpha.T)

            alphas[j] = alpha

            w_proj = w - q @ alpha  # N x b

            # Reorthogonalization
            if reortho_mode == "full":
                # Can split the following into a loop instead if memory becomes an issue
                Qj = Q[:, :, : j + 1].reshape(self.N, -1)
                # Project w_proj against all previous Lanczos vectors
                w_proj -= Qj @ (Qj.T @ w_proj)
            elif reortho_mode == "full_2":
                # Can split the following into a loop instead if memory becomes an issue
                Qj = Q[:, :, : j + 1].reshape(self.N, -1)
                for _ in range(2):
                    # Project w_proj against all previous Lanczos vectors
                    w_proj -= Qj @ (Qj.T @ w_proj)
            elif reortho_mode == "full_iter":
                for i in range(j + 1):
                    Qi = Q[:, :, i]
                    w_proj -= Qi @ (Qi.T @ w_proj)

            q_next, b = torch.linalg.qr(w_proj)
            if torch.min(torch.abs(torch.diagonal(b))) < 1e-10:
                # Subspace exhausted
                if return_q:
                    return alphas[: j + 1], betas[:j], Q[:, :, : j + 1]
                else:
                    return alphas[: j + 1], betas[:j]

            betas[j] = b

            q, q_prev = q_next, q
            b_prev = b

            # --- Update for next iteration ---
            if needs_q_matrix:
                Q[:, :, j + 1] = q

        if return_q:
            return alphas, betas[:-1], Q[:, :, :num_steps]
        else:
            return alphas, betas[:-1]

    @staticmethod
    def get_tridiagonal_matrix(
        alphas: torch.Tensor, betas: torch.Tensor
    ) -> torch.Tensor:
        """
        Constructs the tridiagonal matrix T from its diagonal and off-diagonal elements.

        Args:
            alphas (torch.Tensor): Diagonal elements.
            betas (torch.Tensor): Off-diagonal elements.

        Returns:
            The symmetric tridiagonal matrix.
        """
        num_steps = alphas.shape[0]
        block_size = alphas.shape[1]
        if num_steps == 1:
            return alphas[0].view(block_size, block_size)

        T = torch.zeros(
            (num_steps * block_size, num_steps * block_size),
            device=alphas.device,
            dtype=alphas.dtype,
        )
        for j in range(num_steps):
            r = slice(j * block_size, (j + 1) * block_size)
            T[r, r] = alphas[j]
            if j < num_steps - 1:
                r_next = slice((j + 1) * block_size, (j + 2) * block_size)
                T[r_next, r] = betas[j]
                T[r, r_next] = betas[j].T

        return T

    def get_ritz_values(
        self, alphas: torch.Tensor, betas: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes the eigenvalues (Ritz values) of the tridiagonal matrix T.

        Args:
            alphas (torch.Tensor): Diagonal elements of T.
            betas (torch.Tensor): Off-diagonal elements of T.

        Returns:
            torch.Tensor: A tensor containing the eigenvalues of T.
        """
        T = self.get_tridiagonal_matrix(alphas, betas)
        ritz_values = torch.linalg.eigvalsh(T)
        return ritz_values


# --- Example Usage ---
if __name__ == "__main__":
    # Configuration
    matrix_size = 1000
    lanczos_steps = 50
    block_size = 3
    device = (
        torch.device("cuda:4") if torch.cuda.is_available() else torch.device("cpu")
    )
    dtype = torch.float32

    print(f"Running on device: {device}")
    print(f"Matrix size: {matrix_size}x{matrix_size}")
    print(f"Lanczos steps: {lanczos_steps}\n")

    # Create a large, symmetric sample matrix on the GPU
    # We create a random matrix and make it symmetric by A = A + A.T
    A_rand = torch.randn(matrix_size, matrix_size, device=device, dtype=dtype)
    A_symmetric = A_rand + A_rand.T

    # For comparison, compute the true eigenvalues of the original matrix
    print("\n--- For Comparison (Direct Eigenvalue Decomposition) ---")
    print("Computing true eigenvalues of the full matrix (can be slow)...")
    true_eigenvalues, _ = torch.linalg.eigh(A_symmetric)
    true_eigenvalues_sorted = torch.sort(true_eigenvalues).values

    print("Smallest 5 true eigenvalues:")
    print(true_eigenvalues_sorted[:5].cpu().numpy())
    print("\nLargest 5 true eigenvalues:")
    print(true_eigenvalues_sorted[-5:].cpu().numpy())

    # Instantiate and run the Lanczos algorithm
    lanczos = BlockLanczosTorch(mvp_op=A_symmetric)

    # Create a random starting vector
    v_start = torch.randn((matrix_size, block_size), device=device, dtype=dtype)

    errors = dict()
    for reortho_mode in ["none", "full", "full_2"]:
        # Run the algorithm
        alphas, betas = lanczos.run(
            start_matrix=v_start, num_steps=lanczos_steps, reortho_mode=reortho_mode
        )

        # Get the Ritz values (approximated eigenvalues)
        ritz_values = lanczos.get_ritz_values(alphas, betas)
        ritz_values_sorted, _ = torch.sort(ritz_values)

        print(
            f"\n--- Lanczos Algorithm - {reortho_mode} Reorthogonalization Results ---"
        )
        print(f"Computed {len(ritz_values)} Ritz values.")
        print("Smallest 5 Ritz values:")
        print(ritz_values_sorted[:5].cpu().numpy())
        print("\nLargest 5 Ritz values:")
        print(ritz_values_sorted[-5:].cpu().numpy())

        # Check the accuracy
        # Compare the largest and smallest eigenvalues
        largest_ritz = ritz_values_sorted[-1]
        largest_true = true_eigenvalues_sorted[-1]
        smallest_ritz = ritz_values_sorted[0]
        smallest_true = true_eigenvalues_sorted[0]

        print("\n--- Accuracy Check ---")
        print(
            f"Approximation error for largest eigenvalue: {torch.abs(largest_ritz - largest_true):.6f}"
        )
        print(
            f"Approximation error for smallest eigenvalue: {torch.abs(smallest_ritz - smallest_true):.6f}"
        )

        errors[reortho_mode] = {
            "smallest_mae": torch.nn.functional.l1_loss(
                ritz_values_sorted[:5].cpu(),
                true_eigenvalues_sorted[:5].cpu(),
            ).item(),
            "largest_mae": torch.nn.functional.l1_loss(
                ritz_values_sorted[-5:].cpu(),
                true_eigenvalues_sorted[-5:].cpu(),
            ).item(),
        }

    print("\n\n")
    for reortho_mode, mode_errors in errors.items():
        print(
            f"Reortho Mode: {reortho_mode}, Smallest 5 MAE: {mode_errors['smallest_mae']:.3f}, Largest 5 MAE: {mode_errors['largest_mae']:.3f}"
        )
