import numpy as np
import scipy
import scipy.linalg

import torch

from ifs_svd.util.typing import *

__all__ = [
    "block_diagonal_svdvals",
]

def block_diagonal_svdvals(blocks: List[Float[Tensor, "... A A"]], svdval_fn: Callable[[Float[Tensor, "... M N"]], Float[Tensor, "... k"]]):
    svdvals = torch.cat([svdval_fn(block) for block in blocks], dim=-1)
    svdvals = torch.sort(svdvals, descending=True, dim=-1)
    return svdvals

