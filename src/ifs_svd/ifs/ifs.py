import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

__all__ = ["IteratedFunctionSystem"]


class IteratedFunctionSystem:
    def __init__(
        self,
        functions: Iterable[Union[Tensor, MVPOperator]],
        probs: Optional[Union[Iterable[float], Tensor]] = None,
        generator: Optional[torch.Generator] = None,
    ):
        self.functions = list(functions)
        assert len(functions) > 0, "Expected at least one function"
        self.dtype = self.functions[0].dtype
        self.device = self.functions[0].device
        self.shape = self.functions[0].shape
        for f in self.functions:
            assert isinstance(f, Tensor) or isinstance(
                f, MVPOperator
            ), f"Expected all functions to be Tensors or MVP Operators, found {type(f)}"
            assert (
                f.dtype == self.dtype
            ), f"Expected all functions to have the same dtype, found {f.dtype} != {self.dtype}"
            assert (
                f.device == self.device
            ), f"Expected all functions to be on the same device, found {f.device} != {self.device}"
            assert (
                len(f.shape) >= 2 and f.shape[-2] == f.shape[-1]
            ), f"Expected all tensors or operators to be square shaped, found {f.shape}"
            assert (
                f.shape == self.shape
            ), f"Expected all functions to have the same shape, found {f.shape} != {self.shape}"
        self.N = len(self.functions)
        if probs is None:
            probs = torch.full(
                (self.N,),
                fill_value=1.0 / self.N,
                dtype=torch.float,
                device=self.device,
            )
        else:
            if not isinstance(probs, Tensor):
                probs = torch.tensor(probs, dtype=torch.float, device=self.device)
            assert len(probs.shape) == 1 and probs.shape[0] == self.N
            total = probs.sum(dim=0)
            assert total > 0, "Sum of probabilities should be positive"
            probs = probs / total  # Normalize to 1
        self.probs = probs

        if generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator()
            generator.manual_seed(seed)
        self.generator = generator

    def _sample_sequence(self, sample_size: int, replacement: bool = True) -> list[int]:
        assert sample_size >= 1, "sample_size should be greater than 0"
        if sample_size > self.N:
            assert (
                replacement
            ), "Cannot sample without replacement when sample_size > number of functions"
        return torch.multinomial(
            self.probs, sample_size, replacement=replacement, generator=self.generator
        )

    def sample_function_sequence(
        self, sample_size: int, replacement: bool = True
    ) -> list[Union[Tensor, MVPOperator]]:
        seq = self._sample_sequence(sample_size, replacement)
        return [self.functions[i] for i in seq]

    def sample_ifs_call(
        self, length: int, replacement: bool = True
    ) -> Union[Tensor, MVPOperator]:
        function_seq = self.sample_function_sequence(length, replacement)
        out_fn = function_seq[0]
        for f in function_seq[1:]:
            out_fn = f @ out_fn
        return out_fn
