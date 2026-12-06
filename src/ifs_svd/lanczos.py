import numpy as np
import scipy
import scipy.linalg

import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

__all__ = ["LanczosTorch"]


class LanczosTorch:
    """
    A PyTorch implementation of the Lanczos algorithm for symmetric matrices or MVP Operators.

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
        start_vector: torch.Tensor,
        num_steps: int,
        reortho_mode: Literal[
            "none", "selective", "partial", "full", "full_2", "full_iter"
        ] = "none",
        return_q: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        """
        Executes the Lanczos iteration with a choice of reorthogonalization strategy.

        Args:
            start_vector (torch.Tensor): The initial vector for the iteration.
            num_steps (int): The number of Lanczos steps to perform.
            reortho_mode (str, optional): The reorthogonalization mode. Defaults to 'none'.
                - 'none': Classic Lanczos. Fastest, lowest memory, but can be numerically unstable
                  for a large number of steps, leading to spurious duplicate eigenvalues.
                - 'selective': Reorthogonalizes the vector against the previous basis only when a
                  potential loss of orthogonality is detected. A good balance of speed and stability.
                - 'partial': Reorthogonalizes against converged Ritz vectors. More targeted than
                  'selective' and often more efficient than 'full'.
                - 'full': Reorthogonalizes against all previous basis vectors at every step.
                  Guarantees stability at the highest computational cost.
                - 'full_2': Uses the 'twice is enough' principle and applies gram-schmidt twice when reorthonogalizing.
                  Should have less rounding errors in orthogonalization compared to full above which does only 1 iteration
            return_q (bool, optional): If True, the function also returns the computed basis
                matrix Q. This is required for reconstructing eigenvectors (Ritz vectors).
                Defaults to False.

        Returns:
            Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
            If return_q is False, returns a tuple of (alphas, betas).
            If return_q is True, returns a tuple of (alphas, betas, Q).
            - alphas: Diagonal elements of the tridiagonal matrix T.
            - betas: Off-diagonal elements of T.
            - Q: The (n x num_steps) matrix of Lanczos basis vectors (if requested).
        """
        if num_steps <= 0:
            raise ValueError("Number of steps must be positive")
        if num_steps > self.N:
            num_steps = self.N
        if start_vector.shape[0] != self.N:
            raise ValueError(f"Start vector must have length {self.N}.")

        alphas = torch.zeros(num_steps, device=self.device, dtype=self.op_dtype)
        betas = torch.zeros(num_steps, device=self.device, dtype=self.op_dtype)

        # The Q matrix is always needed for reortho modes or if it needs to be returned.
        needs_q_matrix = reortho_mode != "none" or return_q

        q_start = start_vector.to(device=self.device, dtype=self.op_dtype)
        q_norm = torch.linalg.norm(q_start)
        if q_norm == 0:
            raise ValueError("Start vector cannot be the zero vector.")
        q_start /= q_norm

        if needs_q_matrix:
            Q = torch.zeros(
                self.N, num_steps + 1, device=self.device, dtype=self.op_dtype
            )
            Q[:, 0] = q_start
            # Tolerance for orthogonality
            ortho_tol = (torch.finfo(self.op_dtype).eps) ** 0.5
        elif reortho_mode == "none":  # 'none' mode
            Q = None
            q, q_prev = q_start, torch.zeros_like(q_start)
        else:
            raise ValueError(f"Unknown reorthogonalization mode {reortho_mode}")

        for j in range(num_steps):
            current_q = Q[:, j] if needs_q_matrix else q

            # Matrix Vector Product
            w = (self.mvp_op @ current_q.to(self.dtype)).to(self.op_dtype)

            # Calculate the diagonal element of T
            alpha = torch.dot(w, current_q)
            alphas[j] = alpha

            # Calculate the next candidate using the three-term recurrence
            # w_proj = A*q_j - alpha_j*q_j - beta_{j-1}*q_{j-1}
            if j == 0:
                w_proj = w - alpha * current_q
            else:
                # Start with the standard three-term recurrence
                prev_q = Q[:, j - 1] if needs_q_matrix else q_prev
                w_proj = w - alpha * current_q - betas[j - 1] * prev_q

            if reortho_mode == "full":
                Qj = Q[:, : j + 1]
                # Project w_proj against all previous Lanczos vectors
                w_proj -= Qj @ (Qj.T @ w_proj)
            elif reortho_mode == "full_2":
                Qj = Q[:, : j + 1]
                for _ in range(2):
                    w_proj -= Qj @ (Qj.T @ w_proj)
            elif reortho_mode == "full_iter":
                for i in range(j + 1):
                    Qi = Q[:, i]
                    w_proj -= Qi * torch.linalg.vecdot(w_proj, Qi)
            elif reortho_mode == "selective":
                inner_prods = Q[:, : j + 1].T @ w_proj
                # Check for loss of orthogonality
                if torch.max(torch.abs(inner_prods)) > ortho_tol:
                    # If lost, perform a correction (iterated Gram-Schmidt)
                    w_proj -= Q[:, : j + 1] @ inner_prods
            elif reortho_mode == "partial" and j > 0:
                T_j = self.get_tridiagonal_matrix(alphas[:j], betas[: j - 1])
                ritz_vals, ritz_vecs_T = torch.linalg.eigh(T_j)

                residuals = torch.abs(betas[j - 1] * ritz_vecs_T[-1, :])
                converged_mask = residuals < (ortho_tol * torch.linalg.norm(T_j))

                if torch.any(converged_mask):
                    converged_ritz_vecs = Q[:, :j] @ ritz_vecs_T[:, converged_mask]
                    w_proj -= converged_ritz_vecs @ (converged_ritz_vecs.T @ w_proj)

            beta = torch.linalg.norm(w_proj)
            betas[j] = beta

            if beta < 1e-10:
                # Subspace exhausted
                if return_q:
                    return alphas[: j + 1], betas[:j], Q[:, : j + 1]
                else:
                    return alphas[: j + 1], betas[:j]

            # --- Update for next iteration ---
            if needs_q_matrix:
                Q[:, j + 1] = w_proj / beta
            else:
                q_prev = q
                q = w_proj / beta

        if return_q:
            return alphas, betas[:-1], Q[:, :num_steps]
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
        if num_steps == 1:
            return alphas[0].view(1, 1)

        T = torch.zeros(
            (num_steps, num_steps), device=alphas.device, dtype=alphas.dtype
        )
        T.diagonal(0).copy_(alphas)
        T.diagonal(1).copy_(betas)
        T.diagonal(-1).copy_(betas)
        return T

    def get_ritz_values(
        self,
        alphas: torch.Tensor,
        betas: torch.Tensor,
        solver: Literal["torch", "torch_float64", "scipy"] = "torch",
    ) -> torch.Tensor:
        """
        Computes the eigenvalues (Ritz values) of the tridiagonal matrix T.

        Args:
            alphas (torch.Tensor): Diagonal elements of T.
            betas (torch.Tensor): Off-diagonal elements of T.
            solver (str): Backend for the small tridiagonal eigensolve.

        Returns:
            torch.Tensor: A tensor containing the eigenvalues of T.
        """
        if solver == "torch":
            T = self.get_tridiagonal_matrix(alphas, betas)
            return torch.linalg.eigvalsh(T)
        if solver == "torch_float64":
            T = self.get_tridiagonal_matrix(alphas, betas).to(torch.float64)
            T = 0.5 * (T + T.T)
            return torch.linalg.eigvalsh(T)
        if solver == "scipy":
            alpha_np = alphas.detach().to(torch.float64).cpu().numpy()
            beta_np = betas.detach().to(torch.float64).cpu().numpy()
            ritz_values = scipy.linalg.eigh_tridiagonal(
                alpha_np,
                beta_np,
                eigvals_only=True,
                check_finite=False,
            )
            return torch.from_numpy(ritz_values).to(alphas.device)
        raise ValueError(f"Unknown Ritz solver '{solver}'")

    def get_ritz_pairs(
        self,
        alphas: torch.Tensor,
        betas: torch.Tensor,
        solver: Literal["torch", "torch_float64", "scipy"] = "torch",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the eigenvalues and eigenvectors of the tridiagonal matrix T.

        Args:
            alphas (torch.Tensor): Diagonal elements of T.
            betas (torch.Tensor): Off-diagonal elements of T.
            solver (str): Backend for the small tridiagonal eigensolve.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Ritz values and eigenvectors of T.
        """
        if solver == "torch":
            T = self.get_tridiagonal_matrix(alphas, betas)
            return torch.linalg.eigh(T)
        if solver == "torch_float64":
            T = self.get_tridiagonal_matrix(alphas, betas).to(torch.float64)
            T = 0.5 * (T + T.T)
            return torch.linalg.eigh(T)
        if solver == "scipy":
            alpha_np = alphas.detach().to(torch.float64).cpu().numpy()
            beta_np = betas.detach().to(torch.float64).cpu().numpy()
            ritz_values, ritz_vectors = scipy.linalg.eigh_tridiagonal(
                alpha_np,
                beta_np,
                eigvals_only=False,
                check_finite=False,
            )
            return (
                torch.from_numpy(ritz_values).to(alphas.device),
                torch.from_numpy(ritz_vectors).to(alphas.device),
            )
        raise ValueError(f"Unknown Ritz solver '{solver}'")


# --- Example Usage ---
if __name__ == "__main__":
    # Configuration
    matrix_size = 1000
    lanczos_steps = 50
    device = (
        torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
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
    lanczos = LanczosTorch(mvp_op=A_symmetric)

    # Create a random starting vector
    v_start = torch.randn(matrix_size, device=device, dtype=dtype)

    errors = dict()
    for reortho_mode in ["none", "selective", "partial", "full", "full_2", "full_iter"]:
        # Run the algorithm
        alphas, betas = lanczos.run(
            start_vector=v_start, num_steps=lanczos_steps, reortho_mode=reortho_mode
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
