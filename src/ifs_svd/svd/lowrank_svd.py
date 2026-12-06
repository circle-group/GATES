import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

from .qb_decomposer import QBDecomposer


class LowRankSVD:
    def __init__(self, qb_decomposer: QBDecomposer, svd_driver=None):
        self.qb_decomposer = qb_decomposer
        self.svd_driver = svd_driver

    def __call__(
        self,
        A: Union[Tensor, MVPOperator],
        k: int,
        s: int = 5,
        eps: Optional[float] = None,
        compute_uv=True,
    ):
        r"""
        Return the singular value decomposition ``(U, S, V)`` (when `compute_uv` is true)
        or singular values :math:`S` (when `compute_uv` is False) of a low-rank approximation
        of a matrix, batches of matrices or matrix-vector product operator :math:`A` such that
        :math:`A \approx U \operatorname{diag}(S) V^{\text{H}}`.

        The returned approximation will have rank at most :math:`k`. The approximation produced
        by the randomized phase of the algorithm will attempt to approximate :math:`A` to within
        :math:`\epsilon` error, but will not produce an approximation of rank greater than :math:`k + s`

        Parameters
        ----------
        A : Tensor or MVPOperator
            With shape (..., M, N)
        k : int
            Target rank
        s : int
            Oversampling parameter on rank
        eps : float
            Target :math:`\epsilon` for the approximation, default None.
        compute_uv : bool, Optional
            Whether or not to compute :math:`U` and :math:`V^{\text{H}}` in addition to :math:`S`, default True.

        Returns
        -------
        U : Tensor, Optional, only when compute_uv is True
        S : Tensor
        Vh: Tensor, Optional, only when compute_uv is True

        Notes
        -----
        The implementation is based on the Algorithm 3 from
        Murray et al., 2023.

        References
        -----

        - Riley Murray, James Demmel, Michael W. Mahoney, N. Benjamin Erichson,
          Maksim Melnichenko, Osman Asif Malik, Laura Grigori et al.,
          Randomized numerical linear algebra: A perspective on the
          field with an eye to software, arXiv:2302.11474  [math.NA], 2023
          (available at `arXiv <https://arxiv.org/abs/2302.11474>`_).
        """
        m, n = A.shape[-2:]
        transpose = m < n  # TODO: parameter?
        # Assume that A is tall
        if transpose:
            A = A.mH

        Q, B = self.qb_decomposer(A, k + s, eps=eps)
        r = min(k, Q.shape[-1])

        if not compute_uv:
            S = torch.linalg.svdvals(B, driver=self.svd_driver)
            S = S[..., :r]
            return S

        Uhat, S, Vh = torch.linalg.svd(B, full_matrices=False, driver=self.svd_driver)
        U = Q @ Uhat

        U = Q @ U

        U, S, Vh = U[..., :, :r], S[..., :r], Vh[..., :r, :]
        if transpose:
            # Transpose back to the input shape
            return Vh.mH, S, U.mH
        else:
            return U, S, Vh
