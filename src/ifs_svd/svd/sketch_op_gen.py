import abc

import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *


class SketchOpGen(abc.ABC):
    def __init__(
        self, dtype=None, device=None, generator: Optional[torch.Generator] = None
    ):
        self._dtype = dtype
        self._device = device
        self._generator = generator

    @property
    def factory_kwargs(self):
        return {"dtype": self._dtype, "device": self._device}

    @property
    def generator(self):
        if self._generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            self._generator = torch.Generator(self._device)
            self._generator.manual_seed(seed)
        return self._generator

    @property
    def orthonormal(self):
        return False

    @abc.abstractmethod
    def __call__(self, n: int, k: int) -> Tensor:
        raise NotImplementedError


class GaussianSketchOpGen(SketchOpGen):
    def __init__(self, dtype=None, device=None, generator=None):
        super().__init__(dtype, device, generator)

    def __call__(self, n, k):
        return torch.randn(n, k, generator=self.generator, **self.factory_kwargs)


class UniformSketchOpGen(SketchOpGen):
    def __init__(
        self, from_: float = -1, to: float = 1, dtype=None, device=None, generator=None
    ):
        super().__init__(dtype, device, generator)

        self.from_ = from_
        self.to = to

    def __call__(self, n, k):
        return torch.empty((n, k), **self.factory_kwargs).uniform_(
            self.from_, self.to, generator=self.generator
        )


def powermh(mat, power):
    eigvals, eigvecs = torch.linalg.eigh(mat)
    eigvals_f = torch.pow(eigvals, power)
    eigvals_f = torch.diag_embed(eigvals_f)
    transp_eigvecs = eigvecs.mH

    return torch.matmul(torch.matmul(eigvecs, eigvals_f), transp_eigvecs)


class StiefelSketchOpGen(SketchOpGen):
    def __init__(self, dtype=None, device=None, generator=None):
        super().__init__(dtype, device, generator)

    @property
    def orthonormal(self):
        return True

    def __call__(self, n, k):
        r"""From geomstats

        Sample on St(n,k) from the uniform distribution.

        If :math:`Z(k,n) \sim N(0,1)`, then :math:`St(n,k) \sim U`,
        according to Haar measure:
        :math:`St(n,k) := Z(Z^TZ)^{-1/2}`.
        """
        std_normal = torch.randn(n, k, generator=self.generator, **self.factory_kwargs)
        std_normal_transpose = std_normal.mT
        aux = torch.matmul(std_normal_transpose, std_normal)
        inv_sqrt_aux = powermh(aux, -1.0 / 2)
        samples = torch.matmul(std_normal, inv_sqrt_aux)

        return samples
