from abc import ABC, abstractmethod
import time
import numpy as np
import scipy
import scipy.linalg
from matplotlib import pyplot as plt

import torch

from ifs_svd.lanczos import LanczosTorch
from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.util.typing import *

from ifs_svd.density.util import smooth_density_from_samples, plot_spectral_density
from ifs_svd.density.analysis import calculate_trace

__all__ = ["EstimatedQuantity", "HistogramQuantity", "SmoothQuantity", "IndicatorQuantity", "ValueWeightTrackerQuantity"]


class EstimatedQuantity(ABC):
    def __init__(self, device=None, dtype=None):
        self.device = device
        self.dtype = dtype

        self.reset()

    def reset(self):
        self.e_min = None
        self.e_max = None
        self.N = None
        self.count = None

    def init_step(self, e_min: float, e_max: float, N: int):
        self.e_min = e_min
        self.e_max = e_max
        self.N = N

    @abstractmethod
    def _step(self, ritz_values, ritz_vectors, weights):
        pass

    def step(self, ritz_values, ritz_vectors, weights, count):
        self.count = count
        self._step(ritz_values, ritz_vectors, weights)

    def finalize_step(self, count: int):
        self.count = count

        return dict()

    def to(self, device=None, dtype=None):
        if device is not None:
            self.device = device
        if dtype is not None:
            self.dtype = dtype


class HistogramQuantity(EstimatedQuantity):
    def __init__(self, num_bins: int = 50, device=None, dtype=None):
        super().__init__(device, dtype)

        assert num_bins > 0
        self.num_bins = num_bins

    def init_step(self, e_min, e_max, N):
        super().init_step(e_min, e_max, N)
        self.bins = torch.linspace(
            e_min, e_max, self.num_bins + 1, device=self.device, dtype=self.dtype
        )
        self.mean_hist = torch.zeros(
            self.num_bins, device=self.device, dtype=self.dtype
        )
        self.m2_hist = torch.zeros(
            self.num_bins, device=self.device, dtype=self.dtype
        )  # Sum of squares of differences

    def _step(self, ritz_values, ritz_vectors, weights):
        hist = torch.histogram(
            ritz_values.cpu(), bins=self.bins.cpu(), weight=weights.cpu()
        ).hist.to(self.device)

        # Welford update for histogram
        delta = hist - self.mean_hist
        self.mean_hist += delta / self.count
        self.m2_hist += delta * (hist - self.mean_hist)

    def finalize_step(self, count):
        results = super().finalize_step(count)
        results["hist_bins"] = self.bins
        bin_width = (self.e_max - self.e_min) / self.num_bins

        results["hist_density"] = self.N * self.mean_hist / bin_width
        variance_hist = (
            self.m2_hist / (count - 1)
            if count > 1
            else torch.zeros_like(self.mean_hist)
        )
        results["hist_std_err"] = (self.N / bin_width) * torch.sqrt(variance_hist)
        return results


class SmoothQuantity(EstimatedQuantity):
    def __init__(
        self,
        num_grid_points: int = 400,
        kernel: Literal["gaussian", "lorentzian"] = "gaussian",
        broadening: float = 0.05,
        device=None,
        dtype=None,
    ):
        super().__init__(device, dtype)

        assert num_grid_points > 0
        self.num_grid_points = num_grid_points

        assert kernel in ["gaussian", "lorentzian"]
        self.kernel = kernel

        self.broadening = broadening

    def init_step(self, e_min, e_max, N):
        super().init_step(e_min, e_max, N)
        self.grid = torch.linspace(
            e_min, e_max, self.num_grid_points, device=self.device, dtype=self.dtype
        )
        self.mean_smooth = torch.zeros(
            self.num_grid_points, device=self.device, dtype=self.dtype
        )
        self.m2_smooth = torch.zeros(
            self.num_grid_points, device=self.device, dtype=self.dtype
        )

    def _step(self, ritz_values, ritz_vectors, weights):
        smooth_curve = smooth_density_from_samples(
            ritz_values, weights, self.grid, self.kernel, self.broadening
        )

        # Welford update for smooth density
        delta = smooth_curve - self.mean_smooth
        self.mean_smooth += delta / self.count
        self.m2_smooth += delta * (smooth_curve - self.mean_smooth)

    def finalize_step(self, count):
        results = super().finalize_step(count)
        results["smooth_grid"] = self.grid

        results["smooth_density"] = self.N * self.mean_smooth
        variance_smooth = (
            self.m2_smooth / (count - 1)
            if count > 1
            else torch.zeros_like(self.mean_smooth)
        )
        results["smooth_std_err"] = self.N * torch.sqrt(variance_smooth)

        return results


class IndicatorQuantity(EstimatedQuantity):
    def __init__(
        self,
        indicator_grid_points: int = 200,
        indicator_kernel: Literal["sigmoid", "erf"] = "sigmoid",
        indicator_smoothing: float = 0.05,
        transform_fn=None,
        device=None,
        dtype=None,
    ):
        super().__init__(device, dtype)

        assert indicator_grid_points > 0
        self.indicator_grid_points = indicator_grid_points

        assert indicator_kernel in ["sigmoid", "erf"]
        self.indicator_kernel = indicator_kernel

        self.indicator_smoothing = indicator_smoothing
        self.transform_fn = transform_fn if transform_fn is not None else lambda x: x

    def init_step(self, e_min, e_max, N):
        super().init_step(e_min, e_max, N)
        self.ind_grid = torch.linspace(
            e_min,
            e_max,
            self.indicator_grid_points,
            device=self.device,
            dtype=self.dtype,
        )
        self.J_mean = torch.zeros(
            self.indicator_grid_points, device=self.device, dtype=self.dtype
        )
        self.J_m2 = torch.zeros(
            self.indicator_grid_points, device=self.device, dtype=self.dtype
        )
        self.S_mean = torch.zeros(
            self.indicator_grid_points, device=self.device, dtype=self.dtype
        )
        self.S_m2 = torch.zeros(
            self.indicator_grid_points, device=self.device, dtype=self.dtype
        )

    def _step(self, ritz_values, ritz_vectors, weights):
        # Shape: (k,) → (1,k)
        rv = ritz_values.unsqueeze(0)  # (1, k)
        w = weights.unsqueeze(0)  # (1, k)
        g = self.ind_grid.unsqueeze(1)  # (G, 1)

        rv, g = self.transform_fn(rv), self.transform_fn(g)
        # Smooth indicator H(λ - α)
        if self.indicator_kernel == "sigmoid":
            # smoother than hard step, cheap to evaluate
            H = torch.sigmoid((rv - g) / self.indicator_smoothing)
        elif self.indicator_kernel == "erf":
            H = 0.5 * (
                1 + torch.erf((rv - g) / (self.indicator_smoothing * 1.41421356237))
            )
        else:
            raise ValueError("Unknown indicator kernel")

        # J(α) = ∫ 1_{λ ≥ α} dμ(λ)  ≈  n * Σ_i w_i H(λ_i - α)
        J_curve = self.N * (w * H).sum(dim=1)  # (G,)

        # S(α) = ∫ λ 1_{λ ≥ α} dμ(λ)  ≈  n * Σ_i λ_i w_i H(λ_i - α)
        S_curve = self.N * (w * (rv * H)).sum(dim=1)  # (G,)

        # Welford update for J
        delta_J = J_curve - self.J_mean
        self.J_mean += delta_J / self.count
        self.J_m2 += delta_J * (J_curve - self.J_mean)

        # Welford update for S
        delta_S = S_curve - self.S_mean
        self.S_mean += delta_S / self.count
        self.S_m2 += delta_S * (S_curve - self.S_mean)

    def finalize_step(self, count):
        results = super().finalize_step(count)
        results["indicator_grid"] = self.ind_grid

        results["indicator_J"] = self.J_mean
        results["indicator_S"] = self.S_mean

        J_var = self.J_m2 / (count - 1) if count > 1 else torch.zeros_like(self.J_mean)
        S_var = self.S_m2 / (count - 1) if count > 1 else torch.zeros_like(self.S_mean)
        results["indicator_J_stderr"] = torch.sqrt(J_var)
        results["indicator_S_stderr"] = torch.sqrt(S_var)

        return results


class ValueWeightTrackerQuantity(EstimatedQuantity):
    def __init__(self, device=None, dtype=None):
        super().__init__(device, dtype)

        self.ritz_values = []
        self.weights = []

    def init_step(self, e_min, e_max, N):
        super().init_step(e_min, e_max, N)

        self.ritz_values = []
        self.weights = []

    def _step(self, ritz_values, ritz_vectors, weights):
        self.ritz_values.append(ritz_values.cpu())
        self.weights.append(weights.cpu())

    def finalize_step(self, count):
        results = super().finalize_step(count)
        results["ritz_values"] = self.ritz_values
        results["weights"] = self.weights
        return results
