from functools import wraps
import collections.abc
import copy

import torch

from .typing import *
from typing import ParamSpec


def map_type(arg, target_type, fn: Callable):
    elem_type = type(arg)
    if isinstance(arg, target_type):
        return fn(arg)
    elif isinstance(arg, Tensor):
        return arg
    elif isinstance(arg, ndarray):
        return arg
    elif isinstance(arg, collections.abc.Mapping):
        try:
            if isinstance(arg, collections.abc.MutableMapping):
                # The mapping type may have extra properties, so we can't just
                # use `type(data)(...)` to create the new mapping.
                # Create a clone and update it if the mapping type is mutable.
                clone = copy.copy(arg)
                clone.update({key: map_type(arg[key], target_type, fn) for key in arg})
                return clone
            else:
                return elem_type(
                    {key: map_type(arg[key], target_type, fn) for key in arg}
                )
        except TypeError:
            # The mapping type may not support `copy()` / `update(mapping)`
            # or `__init__(iterable)`.
            return {key: map_type(arg[key], target_type, fn) for key in arg}
    elif isinstance(arg, tuple) and hasattr(arg, "_fields"):  # namedtuple
        return elem_type(*(map_type(d, target_type, fn) for d in arg))
    elif isinstance(arg, tuple):
        return [map_type(d, target_type, fn) for d in arg]  # Backwards compatibility.
    elif isinstance(arg, collections.abc.Sequence) and not isinstance(
        arg, (str, bytes)
    ):
        try:
            if isinstance(arg, collections.abc.MutableSequence):
                # The sequence type may have extra properties, so we can't just
                # use `type(data)(...)` to create the new sequence.
                # Create a clone and update it if the sequence type is mutable.
                clone = copy.copy(arg)  # type: ignore[arg-type]
                for i, d in enumerate(arg):
                    clone[i] = map_type(d, target_type, fn)
                return clone
            else:
                return elem_type([map_type(d, target_type, fn) for d in arg])
        except TypeError:
            # The sequence type may not support `copy()` / `__setitem__(index, item)`
            # or `__init__(iterable)` (e.g., `range`).
            return [map_type(d, target_type, fn) for d in arg]
    else:
        return arg


def tensor_ndarray_wrapper(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        dtype = None
        device = None

        def map_fn(x: Tensor) -> ndarray:
            nonlocal dtype, device
            if dtype is None:
                dtype = x.dtype
            else:
                assert (
                    dtype == x.dtype
                ), f"Expected same dtype for all tensors, found {x.dtype} != {dtype}"
            if device is None:
                device = x.device
            else:
                assert (
                    device == x.device
                ), f"Expected same device for all tensors, found {x.device} != {device}"
            return x.detach().cpu().numpy()

        args = map_type(args, Tensor, map_fn)
        kwargs = map_type(args, Tensor, map_fn)
        result = fn(*args, **kwargs)

        def map_result(x: ndarray) -> Tensor:
            return torch.from_numpy(x).to(dtype=dtype, device=device)

        return map_type(result, ndarray, map_result)

    return wrapper
