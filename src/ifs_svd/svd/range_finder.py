import abc

import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

from .tall_sketch_op_gen import TallSketchOpGen


class RangeFinder(abc.ABC):
    def __init__(self):
        pass

    @abc.abstractmethod
    def __call__(
        self, A: Union[Tensor, MVPOperator], k: int, eps: Optional[float] = None
    ) -> Tensor:
        raise NotImplementedError


class RangeFinderOrth(RangeFinder):
    def __init__(self, tall_sketch_op_gen: TallSketchOpGen):
        super().__init__()

        self.tall_sketch_op_gen = tall_sketch_op_gen

    def __call__(
        self, A: Union[Tensor, MVPOperator], k: int, eps: Optional[float] = None
    ) -> Tensor:
        S = self.tall_sketch_op_gen(A, k)
        Y = A @ S
        Q = torch.linalg.qr(Y, mode="reduced").Q
        return Q
