import abc
import math

import torch

from ifs_svd.mvp_operator import MVPOperator, MatrixMVPOperator
from ifs_svd.util.typing import *

from .tall_sketch_op_gen import TallSketchOpGen
from .range_finder import RangeFinder


class QBDecomposer(abc.ABC):
    def __init__(self):
        pass

    @abc.abstractmethod
    def __call__(
        self, A: Union[Tensor, MVPOperator], k: int, eps: Optional[float] = None
    ) -> tuple[Tensor, Tensor]:
        raise NotImplementedError


class QBDecomposerRF(QBDecomposer):
    """
    QB1
    """

    def __init__(self, range_finder: RangeFinder):
        super().__init__()

        self.range_finder = range_finder

    def __call__(
        self, A: Union[Tensor, MVPOperator], k: int, eps: Optional[float] = None
    ) -> tuple[Tensor, Tensor]:
        Q = self.range_finder(A, k, eps=eps)
        B = Q.mH @ A
        return Q, B


class QBDecomposerIncrementalRF(QBDecomposer):
    """
    QB2 without adaptive eps/frobenius norm
    """

    def __init__(self, range_finder: RangeFinder, block_size: int = 1):
        super().__init__()

        self.range_finder = range_finder
        assert block_size >= 1
        self.block_size = block_size

    def __call__(
        self, A: Union[Tensor, MVPOperator], k: int, eps: Optional[float] = None
    ) -> tuple[Tensor, Tensor]:
        assert 1 <= k <= min(A.shape[-2], A.shape[-1])
        mvp_op = isinstance(A, MVPOperator)

        Q = None
        B = None

        d = 0
        while k > d:
            block_size = min(self.block_size, k - d)
            Q_i = self.range_finder(A, block_size)
            if Q is not None:
                Q_i = torch.linalg.qr(
                    Q_i - Q @ (Q.mH @ Q_i)
                ).Q  # For numerical stability
            B_i = Q_i.mH @ A
            if B is None:
                B = B_i
            else:
                B = torch.cat((B, B_i), dim=-2)
            if Q is None:
                Q = Q_i
            else:
                Q = torch.cat((Q, Q_i), dim=-1)
            d = d + block_size
            if mvp_op:
                A = A - MatrixMVPOperator(Q_i) @ MatrixMVPOperator(
                    B_i
                )  # Implicit in the case of MVPOperator, don't materialize Q_i @ B_i
            else:
                A = A - Q_i @ B_i
        return Q, B


class QBDecomposerPassEfficient(QBDecomposer):
    """
    QB3 without adaptive eps/frobenius norm
    """

    def __init__(self, tall_sketch_op_gen: TallSketchOpGen, block_size: int = 1):
        super().__init__()

        self.tall_sketch_op_gen = tall_sketch_op_gen
        assert block_size >= 1
        self.block_size = block_size

    def __call__(
        self, A: Union[Tensor, MVPOperator], k: int, eps: Optional[float] = None
    ) -> tuple[Tensor, Tensor]:
        assert 1 <= k <= min(A.shape[-2], A.shape[-1])

        Q = None  # ..., m, d
        B = None  # ..., d, n

        S = self.tall_sketch_op_gen(A, k)  # ..., n, k

        # TODO: The following can be done in one pass for matrix A, not sure for MVPOperator A
        G = A @ S  # ..., m, k
        H = A.mH @ G  # ..., n, k
        max_blocks = math.ceil(k / self.block_size)

        i = 0
        while i < max_blocks:
            b_start = i * self.block_size
            b_end = min((i + 1) * self.block_size, k)
            S_i = S[..., :, b_start:b_end]  # ..., n, b
            Y_i = G[..., :, b_start:b_end]  # ..., m, b
            if Q is not None:
                Y_i = Y_i - Q @ (
                    B @ S_i
                )  # (..., m, b) - (..., m, d) @ ((..., d, n) @ (..., n, b))
            Q_i, R_i = torch.linalg.qr(Y_i)  # (..., m, b), (..., b, b)
            if Q is not None:
                # For numerical stability
                Q_i = Q_i - Q @ (
                    Q.mH @ Q_i
                )  # (..., m, b) - (..., m, d) @ ((..., d, m) @ (..., m, b))
                Q_i, Rhat_i = torch.linalg.qr(Q_i)  # (..., m, b), (..., b, b)
                R_i = Rhat_i @ R_i  # (..., b, b) @ (..., b, b)
            B_i = H[..., :, b_start:b_end].mH  # ..., b, n
            if Q is not None:
                B_i = (
                    B_i - (Y_i.mH @ Q) @ B + (B @ S_i).mH @ B
                )  # (..., b, n) - ((..., b, m) @ (..., m, d)) @ (..., d, n) - ((..., d, n) @ (..., n, b))* @ (..., d, n)
            B_i = torch.linalg.solve_triangular(R_i.mH, B_i, upper=False)

            if B is None:
                B = B_i
            else:
                B = torch.cat((B, B_i), dim=-2)
            if Q is None:
                Q = Q_i
            else:
                Q = torch.cat((Q, Q_i), dim=-1)
            i = i + 1
        return Q, B
