import numbers
import operator

import torch

from .typing import *

__all__ = ["isscalar", "isintlike"]


def isscalar(x) -> bool:
    if torch.is_tensor(x):
        return len(x.shape) == 0 or (len(x.shape) == 1 and x.shape[0] == 1)
    return type(x) is ScalarType or isinstance(x, numbers.Number)


def isintlike(x) -> bool:
    """Is x appropriate as an index? Returns True
    if it can be cast safely to a machine int.
    """
    # Fast-path check to eliminate non-scalar values. operator.index would
    # catch this case too, but the exception catching is slow.
    if torch.is_tensor(x):
        is_scalar = len(x.shape) == 0 or (len(x.shape) == 1 and x.shape[0] == 1)
        return is_scalar and not x.dtype.is_floating_point
    try:
        operator.index(x)
    except (TypeError, ValueError):
        try:
            loose_int = bool(int(x) == x)
        except (TypeError, ValueError):
            return False
        if loose_int:
            msg = "Inexact indices not allowed"
            raise ValueError(msg)
        return loose_int
    return True
