from collections.abc import Iterable, Iterator, Sequence, Sized
from typing import Generic, Optional, TypeVar, Union, List
import itertools
import random

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.func as func
import torch.linalg as linalg
from torch.utils.data import Sampler, BatchSampler

# custom batch sampler that returns batches of different sizes (given as input).
class SizedBatchSampler(Sampler):
    def __init__(self, data_source, batch_sizes=[], seed=0):
        self.data_source = data_source
        self.batch_sizes = batch_sizes
        # Get all indices and shuffle them.
        self.indices = list(range(len(self.data_source)))
        rng = random.Random(seed)
        rng.shuffle(self.indices)

        assert sum(batch_sizes) <= len(
            self.indices
        ), "Given batch sizes are too big for the data source"

    def __iter__(self):
        ptr = 0
        for idx in range(len(self)):
            batch_size = self.batch_sizes[idx]
            datum = self.indices[ptr : ptr + batch_size]
            ptr += batch_size
            yield datum

    def __len__(self):
        return len(self.batch_sizes)

class InfiniteRandomSampler(Sampler[int]):
    data_source: Sized
    replacement: bool

    def __init__(
        self,
        data_source: Sized,
        replacement: bool = False,
        generator=None,
    ) -> None:
        self.data_source = data_source
        self.replacement = replacement
        self.generator = generator
        # Arbitrary large number of samples, mainly because Sampler needs to have a __len__ function
        self.num_samples = 1e100

        if not isinstance(self.replacement, bool):
            raise TypeError(
                f"replacement should be a boolean value, but got replacement={self.replacement}"
            )
    
    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)
        if self.generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator()
            generator.manual_seed(seed)
        else:
            generator = self.generator

        if self.replacement:
            while True:
                yield from torch.randint(
                    high=n, size=(32,), dtype=torch.int64, generator=generator
                ).tolist() 
        else:
            while True:
                yield from torch.randperm(n, generator=generator).tolist()

    def __len__(self) -> int:
        return self.num_samples

class InfiniteFixedSubsetsBatchSampler(Sampler[List[int]]):
    def __init__(self, sampler: Union[Sampler[int], Iterable[int]], batch_size: int, n_fixed_subsets: int, random_subsets: bool = True, generator=None) -> None:
        # Since collections.abc.Iterable does not check for `__getitem__`, which
        # is one way for an object to be an iterable, we don't do an `isinstance`
        # check here.
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or \
                batch_size <= 0:
            raise ValueError(f"batch_size should be a positive integer value, but got batch_size={batch_size}")
        if not isinstance(n_fixed_subsets, int) or n_fixed_subsets <= 0:
            raise ValueError(f"n_fixed_subsets should be a positive integer value, but got n_fixed_subsets={n_fixed_subsets}")
        if not isinstance(random_subsets, bool):
            raise ValueError(f"random_subsets should be a boolean value, but got drop_last={random_subsets}")
        self.sampler = sampler
        self.batch_size = batch_size
        self.n_fixed_subsets = n_fixed_subsets
        self.random_subsets = random_subsets
        self.generator = generator

        # Arbitrary large number of samples, mainly because Sampler needs to have a __len__ function
        self.num_samples = 1e100

        self.fixed_subsets = list(itertools.islice(self._random_batch_iterator(), self.n_fixed_subsets))

    def _random_batch_iterator(self) -> Iterator[List[int]]:
        batch = [0] * self.batch_size
        idx_in_batch = 0
        for idx in self.sampler:
            batch[idx_in_batch] = idx
            idx_in_batch += 1
            if idx_in_batch == self.batch_size:
                yield batch
                idx_in_batch = 0
                batch = [0] * self.batch_size
        if idx_in_batch > 0:
            yield batch[:idx_in_batch]
        
    def __iter__(self) -> Iterator[List[int]]:
        if not self.random_subsets:
            while True:
                yield from self.fixed_subsets
        else:
            if self.generator is None:
                seed = int(torch.empty((), dtype=torch.int64).random_().item())
                generator = torch.Generator()
                generator.manual_seed(seed)
            else:
                generator = self.generator

            n = len(self.fixed_subsets)
            while True:
                indices = torch.randperm(n, generator=generator).tolist()
                for idx in indices:
                    yield self.fixed_subsets[idx]

    def __len__(self) -> int:
        return self.num_samples
