import abc

import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

from .sketch_op_gen import SketchOpGen


class TallSketchOpGen(abc.ABC):
    def __init__(self, niter: int, stabilizer_iter: int = 1):
        self.niter = niter
        self.stabilizer_iter = stabilizer_iter

        assert niter >= 0
        assert stabilizer_iter >= 1

    @abc.abstractmethod
    def __call__(self, A: Union[Tensor, MVPOperator], k: int) -> Tensor:
        assert 1 <= k <= min(A.shape[-2], A.shape[-1])


def _lu_stabilizer(A: Tensor):
    P, L, _ = torch.linalg.lu(A, pivot=True)
    return P @ L


class TallSketchOpGenPower(TallSketchOpGen):
    def __init__(
        self,
        niter: int,
        sketch_op_gen: SketchOpGen,
        stabilizer_iter: int = 1,
        stabilizer: Optional[str] = "QR",
    ):
        super().__init__(niter, stabilizer_iter)

        self.sketch_op_gen = sketch_op_gen
        if stabilizer == "QR":
            self.stabilizer = lambda A: torch.linalg.qr(A, mode="reduced").Q
        elif stabilizer == "LU":
            self.stabilizer = _lu_stabilizer
        elif stabilizer is None:
            self.stabilizer = lambda A: A
        else:
            raise ValueError(
                f"Expected stabilizer to be one of 'QR', 'LU' or None, found: {stabilizer}"
            )

    def __call__(self, A: Union[Tensor, MVPOperator], k: int) -> Tensor:
        super().__call__(A, k)
        m, n = A.shape[-2:]

        i = 0
        if self.niter % 2 == 0:
            S = self.sketch_op_gen(n, k)
        else:
            S = A.mH @ self.sketch_op_gen(m, k)
            i += 1
            if i % self.stabilizer_iter == 0:
                S = self.stabilizer(S)
        while self.niter - i >= 2:
            S = A @ S
            i += 1
            if i % self.stabilizer_iter == 0:
                S = self.stabilizer(S)
            S = A.mH @ S
            i += 1
            if i % self.stabilizer_iter == 0:
                S = self.stabilizer(S)
        return S
