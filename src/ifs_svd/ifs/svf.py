import torch

from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

__all__ = ["batch_svf", "batch_log_svf", "batch_log_svf_limit"]


def batch_svf(singular_values: torch.Tensor, s: torch.Tensor, dtype=None):
    B, D = singular_values.shape
    # (S,) = s.shape
    s_min, s_max = s.min(), s.max()
    assert (
        0 < s_min and s_max <= D
    ), f"batch_svf is only implemented for 0 < s <= D where D is number of parameters, found [{s_min},{s_max}]"

    s_ceil = s.ceil()
    s_ceil_m1 = s_ceil - 1
    s_ceil_m1_idx = s_ceil_m1.long()
    coef = s - s_ceil_m1

    s_ceil_max = s_ceil.max().long()
    # Only cumsum until the max s necessary, i.e., :s_ceil.max()
    # TODO: Test this part, also test casting floats to long for s_ceil_max and s_ceil_m1_idx
    singular_values = singular_values[:, :s_ceil_max]

    svd_0 = torch.cat((singular_values.new_ones((B, 1)), singular_values), dim=1)
    svd_0_cs = svd_0.cumprod(dim=1, dtype=dtype)
    svf = torch.index_select(svd_0_cs, 1, s_ceil_m1_idx)
    svf = svf * torch.index_select(singular_values, 1, s_ceil_m1_idx).to(dtype).pow(
        coef.to(dtype)
    )

    return svf


def batch_log_svf(log_singular_values: torch.Tensor, s: torch.Tensor, dtype=None):
    B, D = log_singular_values.shape
    # (S,) = s.shape
    s_min, s_max = s.min(), s.max()
    assert (
        0 < s_min and s_max <= D
    ), f"batch_log_svf is only implemented for 0 < s <= D where D is number of parameters, found [{s_min},{s_max}]"

    # singular_values = singular_values.log()

    s_ceil = s.ceil()
    s_ceil_m1 = s_ceil - 1
    s_ceil_m1_idx = s_ceil_m1.long()
    coef = s - s_ceil_m1

    s_ceil_max = s_ceil.max().long()
    # Only cumsum until the max s necessary, i.e., :s_ceil.max()
    # TODO: Test this part, also test casting floats to long for s_ceil_max and s_ceil_m1_idx
    log_singular_values = log_singular_values[:, :s_ceil_max]

    svd_0 = torch.cat(
        (log_singular_values.new_zeros((B, 1)), log_singular_values), dim=1
    )
    svd_0_cs = svd_0.cumsum(dim=1, dtype=dtype)
    log_svf = torch.index_select(svd_0_cs, 1, s_ceil_m1_idx)
    log_svf = log_svf + coef.to(dtype) * torch.index_select(
        log_singular_values, 1, s_ceil_m1_idx
    ).to(dtype)

    return log_svf


def batch_log_svf_limit(
    log_singular_values: torch.Tensor,
    r: torch.LongTensor,
    s: torch.Tensor,
    log_T: torch.Tensor,
    dtype=None,
):
    # r >= 1
    return log_T + (1.0 / (r.to(log_singular_values.dtype))).unsqueeze(
        1
    ) * batch_log_svf(log_singular_values, s, dtype)
