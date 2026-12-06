#!/usr/bin/env python
# Copyright 2020 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Estimate sharpness dimension and RDS sharpness for causal language model checkpoints.

Adapted from the Hugging Face Transformers run_clm.py example.
"""

import logging
import math
import os
import sys
from dataclasses import dataclass, field
from itertools import chain

import datasets
import evaluate
import torch
import torch.nn.functional as F
from datasets import IterableDataset, IterableDatasetDict, load_dataset
import ifs_svd

import transformers
from ifs_svd.density import StochasticLanczosQuadratureTorch, ValueWeightTrackerQuantity
from ifs_svd.mvp_operator import MVPOperator
from ifs_svd.density.util import smooth_density_from_samples
from ifs_svd.ifs.lyapunov import density_lyapunov_dimension
from ifs_svd.util.func import (
    hessian_vector_product,
    hessian_vector_product_revrev,
    model_parameters_to_vector,
    vector_to_model_parameters,
)
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_CAUSAL_LM_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    is_torch_xla_available,
    set_seed,
)
from transformers.testing_utils import CaptureLogger
from transformers.utils import check_min_version
from transformers.utils.versions import require_version


check_min_version("5.3.0")

require_version("datasets>=2.14.0", "Install the experiment dependencies with: python -m pip install -e '.[experiments]' from the repository root")

logger = logging.getLogger(__name__)


MODEL_CONFIG_CLASSES = list(MODEL_FOR_CAUSAL_LM_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune, or train from scratch.
    """

    model_name_or_path: str | None = field(
        default=None,
        metadata={
            "help": (
                "The model checkpoint for weights initialization. Don't set if you want to train a model from scratch."
            )
        },
    )
    model_type: str | None = field(
        default=None,
        metadata={"help": "If training from scratch, pass a model type from the list: " + ", ".join(MODEL_TYPES)},
    )
    config_overrides: str | None = field(
        default=None,
        metadata={
            "help": (
                "Override some existing default config settings when a model is trained from scratch. Example: "
                "n_embd=10,resid_pdrop=0.2,scale_attn_weights=false,summary_type=cls_index"
            )
        },
    )
    config_name: str | None = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: str | None = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: str | None = field(
        default=None,
        metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    token: str = field(
        default=None,
        metadata={
            "help": (
                "The token to use as HTTP bearer authorization for remote files. If not specified, will use the token "
                "generated when running `hf auth login` (stored in `~/.huggingface`)."
            )
        },
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to trust the execution of code from datasets/models defined on the Hub."
                " This option should only be set to `True` for repositories you trust and in which you have read the"
                " code, as it will execute code present on the Hub on your local machine."
            )
        },
    )
    dtype: str | None = field(
        default=None,
        metadata={
            "help": (
                "Override the default `torch.dtype` and load the model under this dtype. If `auto` is passed, the "
                "dtype will be automatically derived from the model's weights."
            ),
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )

    def __post_init__(self):
        if self.config_overrides is not None and (self.config_name is not None or self.model_name_or_path is not None):
            raise ValueError(
                "--config_overrides can't be used in combination with --config_name or --model_name_or_path"
            )


@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """

    dataset_name: str | None = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: str | None = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    train_file: str | None = field(default=None, metadata={"help": "The input training data file (a text file)."})
    validation_file: str | None = field(
        default=None,
        metadata={"help": "An optional input evaluation data file to evaluate the perplexity on (a text file)."},
    )
    max_train_samples: int | None = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    max_eval_samples: int | None = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
                "value if set."
            )
        },
    )
    streaming: bool = field(default=False, metadata={"help": "Enable streaming mode"})
    block_size: int | None = field(
        default=None,
        metadata={
            "help": (
                "Optional input sequence length after tokenization. "
                "The training dataset will be truncated in block of this size for training. "
                "Default to the model max input length for single sentence inputs (take into account special tokens)."
            )
        },
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    validation_split_percentage: int | None = field(
        default=5,
        metadata={
            "help": "The percentage of the train set used as validation set in case there's no validation split"
        },
    )
    preprocessing_num_workers: int | None = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    keep_linebreaks: bool = field(
        default=True, metadata={"help": "Whether to keep line breaks when using TXT files or not."}
    )

    def __post_init__(self):
        if self.streaming:
            require_version("datasets>=2.0.0", "The streaming feature requires `datasets>=2.0.0`")

        if self.dataset_name is None and self.train_file is None and self.validation_file is None:
            raise ValueError("Need either a dataset name or a training/validation file.")
        else:
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1]
                assert extension in ["csv", "json", "txt"], "`train_file` should be a csv, a json or a txt file."
            if self.validation_file is not None:
                extension = self.validation_file.split(".")[-1]
                assert extension in ["csv", "json", "txt"], "`validation_file` should be a csv, a json or a txt file."


@dataclass
class AnalysisArguments:
    """
    Arguments for post-training Hessian spectral analysis.
    """

    hessian_batch_size: int = field(
        default=8,
        metadata={
            "help": (
                "Microbatch size used to form Hessian-vector-product estimates during analysis. "
                "For GPT-2 small on a single H200, 8 is a conservative default."
            )
        },
    )
    hessian_accumulation_steps: int = field(
        default=16,
        metadata={
            "help": (
                "Number of microbatches averaged together for each Hessian operator evaluation. "
                "The effective analysis batch size is hessian_batch_size * hessian_accumulation_steps."
            )
        },
    )
    hessian_max_train_samples: int | None = field(
        default=4096,
        metadata={
            "help": (
                "Maximum number of train-eval examples used for Hessian analysis. "
                "Set to None to use the full train-eval dataset."
            )
        },
    )
    hessian_num_random_vectors: int = field(
        default=64,
        metadata={
            "help": "Number of SLQ probe vectors for the raw-Hessian analysis run.",
        },
    )
    hessian_lanczos_steps: int = field(
        default=160,
        metadata={
            "help": "Lanczos steps per SLQ probe. 160 is a stable heavy-duty default for GPT-2 small on one H200.",
        },
    )
    hessian_reortho_mode: str = field(
        default="full",
        metadata={
            "help": "Reorthogonalization mode for SLQ and top-eigenvalue Lanczos runs.",
        },
    )
    hessian_vector_dist: str = field(
        default="rademacher",
        metadata={
            "help": "Probe-vector distribution for SLQ. Choose from 'rademacher' or 'gaussian'.",
        },
    )
    hessian_ritz_solver: str = field(
        default="torch",
        metadata={
            "help": "Backend for the SLQ tridiagonal Ritz eigensolves.",
            "choices": ["torch", "torch_float64", "scipy"],
        },
    )
    hessian_repeat_init: int = field(
        default=1,
        metadata={
            "help": (
                "Number of preliminary Lanczos probes used to estimate spectral bounds. "
                "For the current tracker-only SLQ pipeline, 1 keeps the overhead low."
            ),
        },
    )
    hessian_width_margin: float = field(
        default=0.2,
        metadata={
            "help": "Relative margin added around estimated spectral bounds for histogram/smoothing grids.",
        },
    )
    hessian_min_width: float = field(
        default=1e-6,
        metadata={
            "help": "Minimum absolute spectral width margin used in SLQ bound initialization.",
        },
    )
    hessian_num_hist_bins: int = field(
        default=512,
        metadata={
            "help": "Number of bins for raw Hessian eigenvalue histograms reconstructed from SLQ.",
        },
    )
    hessian_num_grid_points: int = field(
        default=1024,
        metadata={
            "help": "Number of grid points for smoothed spectral-density estimates.",
        },
    )
    hessian_broadening: float = field(
        default=0.03,
        metadata={
            "help": "Kernel broadening used for smooth density estimates.",
        },
    )
    hessian_indicator_grid_points: int = field(
        default=512,
        metadata={
            "help": "Number of grid points for indicator-based cumulative spectral summaries.",
        },
    )
    hessian_indicator_smoothing: float = field(
        default=0.03,
        metadata={
            "help": "Smoothing scale used for indicator-based spectral summaries.",
        },
    )
    hessian_indicator_kernel: str = field(
        default="sigmoid",
        metadata={
            "help": "Indicator smoothing kernel. Choose from 'sigmoid' or 'erf'.",
        },
    )
    hessian_log_sval_eps: float = field(
        default=1e-12,
        metadata={
            "help": "Clamp epsilon used when transforming Hessian eigenvalues to log singular values of I - eta H.",
        },
    )
    hessian_track_raw_quadrature: bool = field(
        default=True,
        metadata={
            "help": "Store raw Ritz values and weights so downstream analyses can be computed offline.",
        },
    )
    hessian_forward_ad: bool = field(
        default=False,
        metadata={
            "help": (
                "Use forward-mode AD for HVPs. Disabled by default because GPT-2 attention kernels "
                "commonly do not support forward AD."
            ),
        },
    )
    sharpness_lanczos_steps: int = field(
        default=256,
        metadata={
            "help": "Lanczos steps for the separate top-eigenvalue run used as a classical sharpness estimate.",
        },
    )
    sharpness_num_restarts: int = field(
        default=8,
        metadata={
            "help": "Independent Lanczos restarts for the top-eigenvalue sharpness estimate.",
        },
    )
    sharpness_vector_dist: str = field(
        default="gaussian",
        metadata={
            "help": "Start-vector distribution for the separate top-eigenvalue Lanczos run.",
        },
    )
    sharpness_ritz_solver: str = field(
        default="torch",
        metadata={
            "help": "Backend for the final sharpness Ritz eigensolve.",
            "choices": ["torch", "torch_float64", "scipy"],
        },
    )


class CausalLMCriterion:
    def __init__(self, ignore_index: int = -100):
        self.ignore_index = ignore_index

    def __call__(self, outputs, labels: torch.Tensor) -> torch.Tensor:
        loss = getattr(outputs, "loss", None)
        if loss is not None:
            return loss

        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=self.ignore_index,
        )


def make_clm_flat_call_loss(model, criterion):
    def loss_functional_flat(params_flat: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        params = vector_to_model_parameters(params_flat, model)
        outputs = torch.func.functional_call(model, params, (), batch)
        return criterion(outputs, batch["labels"])

    return loss_functional_flat


def make_clm_hvp_operator_factory(model, criterion, forward_ad: bool = True, to_dtype=None):
    flat_call = make_clm_flat_call_loss(model, criterion)
    params_vec = model_parameters_to_vector(model).detach()

    hvp_fn = hessian_vector_product
    if not forward_ad:
        hvp_fn = lambda f, p, t: hessian_vector_product_revrev(f, p, t)[0]

    N = params_vec.shape[0]
    device = params_vec.device
    dtype = params_vec.dtype
    to_dtype = dtype if to_dtype is None else to_dtype

    def hvp_call(batch: dict[str, torch.Tensor], tangent: torch.Tensor) -> torch.Tensor:
        batch_on_device = {
            key: value.to(device=device)
            for key, value in batch.items()
        }
        fn = lambda params_vec: flat_call(params_vec, batch_on_device)
        return hvp_fn(fn, (params_vec,), (tangent.to(dtype),)).to(to_dtype)

    def hvp_op_factory(batch: dict[str, torch.Tensor]) -> MVPOperator:
        matvec_fn = lambda tangent: hvp_call(batch, tangent)
        matmat_fn = torch.func.vmap(matvec_fn, in_dims=1, out_dims=1)
        return MVPOperator(
            shape=torch.Size((N, N)),
            matvec=matvec_fn,
            matmat=matmat_fn,
            hermitian=True,
            dtype=dtype,
            device=device,
        )

    return hvp_op_factory


class HessianIterator:
    def __init__(
        self,
        hvp_op_factory,
        analysis_batches: list[dict[str, torch.Tensor]],
        accumulation_steps: int,
        seed: int,
    ):
        if len(analysis_batches) == 0:
            raise ValueError("analysis_batches must be non-empty")
        if accumulation_steps <= 0:
            raise ValueError("accumulation_steps must be positive")

        self.hvp_op_factory = hvp_op_factory
        self.analysis_batches = analysis_batches
        self.accumulation_steps = accumulation_steps

        generator = torch.Generator()
        generator.manual_seed(seed)
        self._generator = generator
        self._perm = torch.randperm(len(analysis_batches), generator=self._generator).tolist()
        self._offset = 0

    def _next_batch(self) -> dict[str, torch.Tensor]:
        if self._offset >= len(self._perm):
            self._perm = torch.randperm(
                len(self.analysis_batches), generator=self._generator
            ).tolist()
            self._offset = 0

        batch = self.analysis_batches[self._perm[self._offset]]
        self._offset += 1
        return batch

    def __call__(self, *args, **kwargs) -> MVPOperator:
        batches = [self._next_batch() for _ in range(self.accumulation_steps)]
        base_op = self.hvp_op_factory(batches[0])
        scale = 1.0 / len(batches)

        def matvec_fn(tangent: torch.Tensor) -> torch.Tensor:
            out = base_op.matvec(tangent)
            for batch in batches[1:]:
                out = out + self.hvp_op_factory(batch).matvec(tangent)
            return out * scale

        def matmat_fn(tangent: torch.Tensor) -> torch.Tensor:
            out = base_op.matmat(tangent)
            for batch in batches[1:]:
                out = out + self.hvp_op_factory(batch).matmat(tangent)
            return out * scale

        return MVPOperator(
            shape=base_op.shape,
            matvec=matvec_fn,
            matmat=matmat_fn,
            hermitian=base_op.hermitian,
            dtype=base_op.dtype,
            device=base_op.device,
        )


class LanczosExpectation(ifs_svd.LanczosTorch):
    def __init__(self, mvp_op_operator, check_symmetry: bool = False, operation_dtype=None):
        self.mvp_op_operator = mvp_op_operator
        mvp_op = self.mvp_op_operator()
        super().__init__(mvp_op, check_symmetry=check_symmetry, operation_dtype=operation_dtype)

    def update_mvp_op(self):
        self.mvp_op = self.mvp_op_operator()

    def run(self, start_vector, num_steps, reortho_mode="none", return_q=False):
        self.update_mvp_op()
        return super().run(start_vector, num_steps, reortho_mode, return_q)


class SLQExpectation(StochasticLanczosQuadratureTorch):
    def __init__(
        self,
        mvp_op_operator,
        estimated_quantities,
        check_symmetry: bool = False,
        operation_dtype=None,
        ritz_solver: str = "torch",
        width_margin: float = 0.1,
        min_width: float = 1e-8,
        repeat_init: int = 1,
        transform_fn=None,
    ):
        lanczos_expect = LanczosExpectation(
            mvp_op_operator,
            check_symmetry=check_symmetry,
            operation_dtype=operation_dtype,
        )
        super().__init__(
            lanczos_expect.mvp_op,
            estimated_quantities,
            check_symmetry=check_symmetry,
            operation_dtype=operation_dtype,
            ritz_solver=ritz_solver,
            width_margin=width_margin,
            min_width=min_width,
            repeat_init=repeat_init,
            transform_fn=transform_fn,
        )
        self.lanczos = lanczos_expect


def split_streaming_dataset(
    full_streaming_dataset,
    validation_percentage: int = 5,
) -> IterableDatasetDict:
    """
    Splits a streaming dataset into
    training and validation IterableDatasets, and supports methods like .map(), .filter(),
    .take() and properties like .features on the resulting streams.

    Args:
        full_streaming_dataset (Dataset): The name of the dataset to load (e.g., "HuggingFaceFW/fineweb").
        validation_percentage (int): The proportion of the dataset to be used for validation split.

    Returns:
        IterableDatasetDict: An IterableDatasetDict containing two IterableDataset objects: (train_stream, validation_stream).
    """
    if not (0 < validation_percentage < 100):
        raise ValueError(
            f"validation_percentage must be between 0 and 100 (exclusive). Passed: {validation_percentage}"
        )

    def split_generator(is_train: bool):
        for i, example in enumerate(full_streaming_dataset):
            if is_train:
                if i % 100 > validation_percentage:
                    yield example
            else:
                if i % 100 < validation_percentage:
                    yield example

    features = full_streaming_dataset.features
    train_stream = IterableDataset.from_generator(split_generator, gen_kwargs={"is_train": True}, features=features)
    validation_stream = IterableDataset.from_generator(
        split_generator, gen_kwargs={"is_train": False}, features=features
    )

    return IterableDatasetDict({"train": train_stream, "validation": validation_stream})


def build_analysis_batches(
    train_dataset,
    batch_size: int,
    max_samples: int | None,
    seed: int,
):
    """
    Build a fixed seeded subset of train-eval batches for Hessian analysis.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    dataset_len = len(train_dataset)
    if dataset_len == 0:
        raise ValueError("train_dataset must be non-empty")

    num_samples = dataset_len if max_samples is None else min(dataset_len, max_samples)
    generator = torch.Generator()
    generator.manual_seed(seed)
    selected_indices = torch.randperm(dataset_len, generator=generator)[:num_samples].tolist()

    analysis_batches = []
    for start in range(0, len(selected_indices), batch_size):
        batch_indices = selected_indices[start : start + batch_size]
        examples = [train_dataset[int(idx)] for idx in batch_indices]
        batch = default_data_collator(examples)
        analysis_batches.append(batch)

    return analysis_batches


def build_hessian_analysis_context(model, train_dataset, analysis_args, seed: int):
    """
    Prepare the fixed train-eval batch stream and the stochastic effective-batch
    Hessian operator used by SLQ and top-eigenvalue Lanczos analysis.
    """
    criterion = CausalLMCriterion()
    analysis_batches = build_analysis_batches(
        train_dataset=train_dataset,
        batch_size=analysis_args.hessian_batch_size,
        max_samples=analysis_args.hessian_max_train_samples,
        seed=seed,
    )
    hvp_op_factory = make_clm_hvp_operator_factory(
        model,
        criterion,
        forward_ad=analysis_args.hessian_forward_ad,
        to_dtype=torch.float64,
    )
    hessian_iterator = HessianIterator(
        hvp_op_factory=hvp_op_factory,
        analysis_batches=analysis_batches,
        accumulation_steps=analysis_args.hessian_accumulation_steps,
        seed=seed,
    )
    lanczos_expectation = LanczosExpectation(
        hessian_iterator,
        check_symmetry=False,
        operation_dtype=torch.float32,
    )

    return {
        "criterion": criterion,
        "analysis_batches": analysis_batches,
        "hvp_op_factory": hvp_op_factory,
        "hessian_iterator": hessian_iterator,
        "lanczos_expectation": lanczos_expectation,
    }


def run_sharpness_lanczos(lanczos_expectation, analysis_args, seed: int):
    """
    Estimate the top Hessian eigenvalue with repeated stochastic Lanczos runs.
    """
    generator = torch.Generator(device=lanczos_expectation.device)
    generator.manual_seed(seed)

    largest_ritz_values = []
    for _ in range(analysis_args.sharpness_num_restarts):
        if analysis_args.sharpness_vector_dist == "rademacher":
            v_start = (
                torch.randint(
                    0,
                    2,
                    (lanczos_expectation.N,),
                    device=lanczos_expectation.device,
                    generator=generator,
                ).to(lanczos_expectation.dtype)
                * 2
                - 1
            )
        elif analysis_args.sharpness_vector_dist == "gaussian":
            v_start = torch.randn(
                lanczos_expectation.N,
                device=lanczos_expectation.device,
                dtype=lanczos_expectation.dtype,
                generator=generator,
            )
        else:
            raise ValueError(
                f"Unknown sharpness_vector_dist '{analysis_args.sharpness_vector_dist}'."
            )

        alphas, betas = lanczos_expectation.run(
            v_start,
            analysis_args.sharpness_lanczos_steps,
            reortho_mode=analysis_args.hessian_reortho_mode,
        )
        ritz_values = lanczos_expectation.get_ritz_values(
            alphas,
            betas,
            solver=analysis_args.sharpness_ritz_solver,
        )
        largest_ritz_values.append(ritz_values.max().detach().cpu())

    largest_ritz_tensor = torch.stack(largest_ritz_values)
    return {
        "sharpness_num_restarts": analysis_args.sharpness_num_restarts,
        "sharpness_lanczos_steps": analysis_args.sharpness_lanczos_steps,
        "sharpness_ritz_solver": analysis_args.sharpness_ritz_solver,
        "sharpness_lambda_max": largest_ritz_tensor.max().item(),
        "sharpness_lambda_max_mean": largest_ritz_tensor.mean().item(),
        "sharpness_lambda_max_std": (
            largest_ritz_tensor.std(unbiased=True).item()
            if len(largest_ritz_values) > 1
            else 0.0
        ),
    }


def transform_log_svals(ritz_values_list, eta: float, eps: float):
    transformed_values = []
    for values in ritz_values_list:
        transformed_values.append(torch.log(torch.clamp(torch.abs(1 - eta * values), min=eps)))
    return transformed_values


def estimate_density_from_quadrature(
    ritz_values_list,
    weights_list,
    full_dim: int,
    num_bins: int,
    num_grid_points: int,
    kernel: str,
    broadening: float,
):
    if len(ritz_values_list) == 0:
        raise ValueError("ritz_values_list must be non-empty")

    all_values = torch.cat([values.to(torch.float64) for values in ritz_values_list])
    min_val = all_values.min().item()
    max_val = all_values.max().item()
    if max_val <= min_val:
        max_val = min_val + 1e-6

    bins = torch.linspace(min_val, max_val, num_bins + 1, dtype=torch.float64)
    grid = torch.linspace(min_val, max_val, num_grid_points, dtype=torch.float64)

    histograms = []
    smooth_curves = []
    for values, weights in zip(ritz_values_list, weights_list):
        values = values.to(torch.float64)
        weights = weights.to(torch.float64)
        histograms.append(torch.histogram(values, bins=bins, weight=weights).hist)
        smooth_curves.append(
            smooth_density_from_samples(
                values,
                weights,
                grid,
                kernel=kernel,
                broadening=broadening,
            )
        )

    hist_stack = torch.stack(histograms)
    smooth_stack = torch.stack(smooth_curves)

    mean_hist = hist_stack.mean(dim=0)
    mean_smooth = smooth_stack.mean(dim=0)
    if hist_stack.shape[0] > 1:
        hist_stderr = hist_stack.std(dim=0, unbiased=True) / math.sqrt(hist_stack.shape[0])
        smooth_stderr = smooth_stack.std(dim=0, unbiased=True) / math.sqrt(smooth_stack.shape[0])
    else:
        hist_stderr = torch.zeros_like(mean_hist)
        smooth_stderr = torch.zeros_like(mean_smooth)

    bin_width = (max_val - min_val) / num_bins
    return {
        "bins": bins,
        "hist_density": full_dim * (mean_hist / bin_width),
        "hist_stderr": full_dim * (hist_stderr / bin_width),
        "grid": grid,
        "smooth_density": full_dim * mean_smooth,
        "smooth_stderr": full_dim * smooth_stderr,
        "value_min": min_val,
        "value_max": max_val,
    }


def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, AnalysisArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, training_args, analysis_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args, analysis_args = parser.parse_args_into_dataclasses()

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if training_args.should_log:
        # The default of training_args.log_level is passive, so we set log level at info here to have that default.
        transformers.utils.logging.set_verbosity_info()

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_process_index}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, "
        + f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")
    logger.info(f"Analysis parameters {analysis_args}")

    # Set seed before initializing model.
    set_seed(training_args.seed)

    if data_args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        raw_datasets = load_dataset(
            data_args.dataset_name,
            data_args.dataset_config_name,
            cache_dir=model_args.cache_dir,
            token=model_args.token,
            streaming=data_args.streaming,
            trust_remote_code=model_args.trust_remote_code,
        )
        if "validation" not in raw_datasets:
            if data_args.streaming:
                dataset_stream = load_dataset(
                    data_args.dataset_name,
                    data_args.dataset_config_name,
                    split="train",
                    cache_dir=model_args.cache_dir,
                    token=model_args.token,
                    streaming=data_args.streaming,
                    trust_remote_code=model_args.trust_remote_code,
                )
                raw_datasets = split_streaming_dataset(dataset_stream, data_args.validation_split_percentage)
            else:
                raw_datasets["validation"] = load_dataset(
                    data_args.dataset_name,
                    data_args.dataset_config_name,
                    split=f"train[:{data_args.validation_split_percentage}%]",
                    cache_dir=model_args.cache_dir,
                    token=model_args.token,
                    streaming=data_args.streaming,
                    trust_remote_code=model_args.trust_remote_code,
                )
                raw_datasets["train"] = load_dataset(
                    data_args.dataset_name,
                    data_args.dataset_config_name,
                    split=f"train[{data_args.validation_split_percentage}%:]",
                    cache_dir=model_args.cache_dir,
                    token=model_args.token,
                    streaming=data_args.streaming,
                    trust_remote_code=model_args.trust_remote_code,
                )
    else:
        data_files = {}
        dataset_args = {}
        if data_args.train_file is not None:
            data_files["train"] = data_args.train_file
        if data_args.validation_file is not None:
            data_files["validation"] = data_args.validation_file
        extension = (
            data_args.train_file.split(".")[-1]
            if data_args.train_file is not None
            else data_args.validation_file.split(".")[-1]
        )
        if extension == "txt":
            extension = "text"
            dataset_args["keep_linebreaks"] = data_args.keep_linebreaks
        raw_datasets = load_dataset(
            extension,
            data_files=data_files,
            cache_dir=model_args.cache_dir,
            token=model_args.token,
            **dataset_args,
        )
        # If no validation data is there, validation_split_percentage will be used to divide the dataset.
        if "validation" not in raw_datasets:
            if data_args.streaming:
                dataset_stream = load_dataset(
                    extension,
                    data_files=data_files,
                    split="train",
                    cache_dir=model_args.cache_dir,
                    token=model_args.token,
                    **dataset_args,
                )
                raw_datasets = split_streaming_dataset(dataset_stream, data_args.validation_split_percentage)
            else:
                raw_datasets["validation"] = load_dataset(
                    extension,
                    data_files=data_files,
                    split=f"train[:{data_args.validation_split_percentage}%]",
                    cache_dir=model_args.cache_dir,
                    token=model_args.token,
                    **dataset_args,
                )

                raw_datasets["train"] = load_dataset(
                    extension,
                    data_files=data_files,
                    split=f"train[{data_args.validation_split_percentage}%:]",
                    cache_dir=model_args.cache_dir,
                    token=model_args.token,
                    **dataset_args,
                )


    # Load pretrained model and tokenizer
    #
    # Distributed training:
    # The .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.

    config_kwargs = {
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "token": model_args.token,
        "trust_remote_code": model_args.trust_remote_code,
    }
    if model_args.config_name:
        config = AutoConfig.from_pretrained(model_args.config_name, **config_kwargs)
    elif model_args.model_name_or_path:
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, **config_kwargs)
    else:
        config = CONFIG_MAPPING[model_args.model_type]()
        logger.warning("You are instantiating a new config instance from scratch.")
        if model_args.config_overrides is not None:
            logger.info(f"Overriding config: {model_args.config_overrides}")
            config.update_from_string(model_args.config_overrides)
            logger.info(f"New config: {config}")

    tokenizer_kwargs = {
        "cache_dir": model_args.cache_dir,
        "use_fast": model_args.use_fast_tokenizer,
        "revision": model_args.model_revision,
        "token": model_args.token,
        "trust_remote_code": model_args.trust_remote_code,
    }
    if model_args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name, **tokenizer_kwargs)
    elif model_args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, **tokenizer_kwargs)
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this script. "
            "You can do it from another script, save it, and load it from here, using --tokenizer_name."
        )
    
    assert model_args.model_name_or_path
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        from_tf=bool(".ckpt" in model_args.model_name_or_path),
        config=config,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
        dtype=dtype,
        attn_implementation="eager",
    )
    n_params = sum({p.data_ptr(): p.numel() for p in model.parameters()}.values())
    logger.info(f"Loaded model from {model_args.model_name_or_path} - Total size={n_params / 2**20:.2f}M params")

    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))

    column_names = list(raw_datasets["train"].features)
    text_column_name = "text" if "text" in column_names else column_names[0]

    # since this will be pickled to avoid _LazyModule error in Hasher force logger loading before tokenize_function
    tok_logger = transformers.utils.logging.get_logger("transformers.tokenization_utils_base")

    def tokenize_function(examples):
        with CaptureLogger(tok_logger) as cl:
            output = tokenizer(examples[text_column_name])
        # clm input could be much much longer than block_size
        if "Token indices sequence length is longer than the" in cl.out:
            tok_logger.warning(
                "^^^^^^^^^^^^^^^^ Please ignore the warning above - this long input will be chunked into smaller bits"
                " before being passed to the model."
            )
        return output

    with training_args.main_process_first(desc="dataset map tokenization"):
        if not data_args.streaming:
            tokenized_datasets = raw_datasets.map(
                tokenize_function,
                batched=True,
                num_proc=data_args.preprocessing_num_workers,
                remove_columns=column_names,
                load_from_cache_file=not data_args.overwrite_cache,
                desc="Running tokenizer on dataset",
            )
        else:
            tokenized_datasets = raw_datasets.map(
                tokenize_function,
                batched=True,
                remove_columns=column_names,
            )
    if hasattr(config, "max_position_embeddings"):
        max_pos_embeddings = config.max_position_embeddings
    else:
        # Define a default value if the attribute is missing in the config.
        max_pos_embeddings = 1024

    if data_args.block_size is None:
        block_size = tokenizer.model_max_length
        if block_size > max_pos_embeddings:
            logger.warning(
                f"The tokenizer picked seems to have a very large `model_max_length` ({tokenizer.model_max_length}). "
                f"Using block_size={min(1024, max_pos_embeddings)} instead. You can change that default value by passing --block_size xxx."
            )
            if max_pos_embeddings > 0:
                block_size = min(1024, max_pos_embeddings)
            else:
                block_size = 1024
    else:
        if data_args.block_size > tokenizer.model_max_length:
            logger.warning(
                f"The block_size passed ({data_args.block_size}) is larger than the maximum length for the model "
                f"({tokenizer.model_max_length}). Using block_size={tokenizer.model_max_length}."
            )
        block_size = min(data_args.block_size, tokenizer.model_max_length)

    # Main data processing function that will concatenate all texts from our dataset and generate chunks of block_size.
    def group_texts(examples):
        # Concatenate all texts.
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the small remainder, and if the total_length < block_size  we exclude this batch and return an empty dict.
        # We could add padding if the model supported it instead of this drop, you can customize this part to your needs.
        total_length = (total_length // block_size) * block_size
        # Split by chunks of max_len.
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    # Note that with `batched=True`, this map processes 1,000 texts together, so group_texts throws away a remainder
    # for each of those groups of 1,000 texts. You can adjust that batch_size here but a higher value might be slower
    # to preprocess.
    #
    # To speed up this part, we use multiprocessing. See the documentation of the map method for more information:
    # https://huggingface.co/docs/datasets/process#map

    with training_args.main_process_first(desc="grouping texts together"):
        if not data_args.streaming:
            lm_datasets = tokenized_datasets.map(
                group_texts,
                batched=True,
                num_proc=data_args.preprocessing_num_workers,
                load_from_cache_file=not data_args.overwrite_cache,
                desc=f"Grouping texts in chunks of {block_size}",
            )
        else:
            lm_datasets = tokenized_datasets.map(
                group_texts,
                batched=True,
            )

    assert training_args.do_train and training_args.do_eval and training_args.do_predict
    if training_args.do_train:
        if "train" not in tokenized_datasets:
            raise ValueError("--do_train requires a train dataset")
        full_train_dataset = lm_datasets["train"]
        train_dataset = full_train_dataset
        if data_args.max_train_samples is not None:
            if data_args.streaming:
                train_dataset = train_dataset.take(data_args.max_train_samples)
            else:
                max_train_samples = min(len(train_dataset), data_args.max_train_samples)
                train_dataset = train_dataset.select(range(max_train_samples))

    if training_args.do_eval:
        if "validation" not in tokenized_datasets:
            raise ValueError("--do_eval requires a validation dataset")
        eval_dataset = lm_datasets["validation"]
        if data_args.max_eval_samples is not None:
            if data_args.streaming:
                eval_dataset = eval_dataset.take(data_args.max_eval_samples)
            else:
                max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
                eval_dataset = eval_dataset.select(range(max_eval_samples))

        def preprocess_logits_for_metrics(logits, labels):
            if isinstance(logits, tuple):
                # Depending on the model and config, logits may contain extra tensors,
                # like past_key_values, but logits always come first
                logits = logits[0]
            return logits.argmax(dim=-1)

        metric = evaluate.load("accuracy", cache_dir=model_args.cache_dir)

        def compute_metrics(eval_preds):
            preds, labels = eval_preds
            # preds have the same shape as the labels, after the argmax(-1) has been calculated
            # by preprocess_logits_for_metrics but we need to shift the labels
            labels = labels[:, 1:].reshape(-1)
            preds = preds[:, :-1].reshape(-1)
            return metric.compute(predictions=preds, references=labels)
    
    if training_args.do_predict:
        if not training_args.do_eval:
            raise ValueError("--do_predict requires --do_eval")
        if "test" not in tokenized_datasets:
            raise ValueError("--do_predict requires a test dataset")
        test_dataset = lm_datasets["test"]

    # Initialize our Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        processing_class=tokenizer,
        # Data collator will default to DataCollatorWithPadding, so we change it.
        data_collator=default_data_collator,
        compute_metrics=compute_metrics if training_args.do_eval and not is_torch_xla_available() else None,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics
        if training_args.do_eval and not is_torch_xla_available()
        else None,
    )

    logger.info("*** Train-set evaluation ***")

    train_metrics = trainer.evaluate(
        eval_dataset=train_dataset,
        metric_key_prefix="analysis_train",
    )

    train_metrics["analysis_train_samples"] = (
        len(train_dataset) if not data_args.streaming else data_args.max_train_samples
    )
    try:
        train_metrics["analysis_train_perplexity"] = math.exp(train_metrics["analysis_train_loss"])
    except OverflowError:
        train_metrics["analysis_train_perplexity"] = float("inf")

    trainer.log_metrics("analysis_train_eval", train_metrics)
    trainer.save_metrics("analysis_train_eval", train_metrics)
    
    # Test
    logger.info("*** Test ***")

    test_output = trainer.predict(test_dataset, metric_key_prefix="analysis_test")
    metrics = test_output.metrics

    max_test_samples = len(test_dataset) #  if not data_args.streaming else data_args.max_test_samples
    metrics["analysis_test_samples"] = max_test_samples

    try:
        perplexity = math.exp(metrics["analysis_test_loss"])
    except OverflowError:
        perplexity = float("inf")
    metrics["analysis_test_perplexity"] = perplexity

    metrics["analysis_loss_gap_raw"] = metrics["analysis_test_loss"] - train_metrics["analysis_train_loss"]
    metrics["analysis_loss_gap"] = abs(metrics["analysis_loss_gap_raw"]) 
    metrics["analysis_perplexity_gap_raw"] = metrics["analysis_test_perplexity"] - train_metrics["analysis_train_perplexity"]
    metrics["analysis_perplexity_gap"] = abs(metrics["analysis_perplexity_gap_raw"]) 

    trainer.log_metrics("analysis_test", metrics)
    trainer.save_metrics("analysis_test", metrics)

    hessian_analysis = build_hessian_analysis_context(
        model=model,
        train_dataset=full_train_dataset,
        analysis_args=analysis_args,
        seed=training_args.seed,
    )
    logger.info(
        "Prepared Hessian analysis context with %d fixed microbatches "
        "(batch_size=%d, accumulation_steps=%d, effective_batch_size=%d).",
        len(hessian_analysis["analysis_batches"]),
        analysis_args.hessian_batch_size,
        analysis_args.hessian_accumulation_steps,
        analysis_args.hessian_batch_size * analysis_args.hessian_accumulation_steps,
    )

    logger.info("*** Hessian Sharpness Lanczos ***")
    sharpness_metrics = run_sharpness_lanczos(
        hessian_analysis["lanczos_expectation"],
        analysis_args=analysis_args,
        seed=training_args.seed,
    )
    trainer.log_metrics("analysis_sharpness", sharpness_metrics)
    trainer.save_metrics("analysis_sharpness", sharpness_metrics)

    logger.info("*** Hessian SLQ ***")
    if not analysis_args.hessian_track_raw_quadrature:
        raise ValueError("The current Hessian SLQ pipeline requires hessian_track_raw_quadrature=True.")
    raw_quantities = [ValueWeightTrackerQuantity()]
    density_slq = SLQExpectation(
        mvp_op_operator=hessian_analysis["hessian_iterator"],
        estimated_quantities=raw_quantities,
        operation_dtype=torch.float32,
        ritz_solver=analysis_args.hessian_ritz_solver,
        width_margin=analysis_args.hessian_width_margin,
        min_width=analysis_args.hessian_min_width,
        repeat_init=analysis_args.hessian_repeat_init,
    )
    density_res = density_slq.estimate_density(
        num_vectors=analysis_args.hessian_num_random_vectors,
        lanczos_steps=analysis_args.hessian_lanczos_steps,
        reortho_mode=analysis_args.hessian_reortho_mode,
        vector_dist=analysis_args.hessian_vector_dist,
        verbosity=1
    )

    hessian_density_artifact = {}
    hessian_density_metrics = {
        "hessian_slq_num_vectors": analysis_args.hessian_num_random_vectors,
        "hessian_slq_lanczos_steps": analysis_args.hessian_lanczos_steps,
        "hessian_analysis_num_microbatches": len(hessian_analysis["analysis_batches"]),
    }
    if analysis_args.hessian_track_raw_quadrature:
        raw_ritz_values = density_res["ritz_values"]
        raw_weights = density_res["weights"]
        log_sval_ritz_values = transform_log_svals(
            raw_ritz_values,
            eta=training_args.learning_rate,
            eps=analysis_args.hessian_log_sval_eps,
        )

        raw_hessian_density = estimate_density_from_quadrature(
            raw_ritz_values,
            raw_weights,
            full_dim=hessian_analysis["lanczos_expectation"].N,
            num_bins=analysis_args.hessian_num_hist_bins,
            num_grid_points=analysis_args.hessian_num_grid_points,
            kernel="gaussian",
            broadening=analysis_args.hessian_broadening,
        )
        log_sval_density = estimate_density_from_quadrature(
            log_sval_ritz_values,
            raw_weights,
            full_dim=hessian_analysis["lanczos_expectation"].N,
            num_bins=analysis_args.hessian_num_hist_bins,
            num_grid_points=analysis_args.hessian_num_grid_points,
            kernel="gaussian",
            broadening=analysis_args.hessian_broadening,
        )
        full_dim = hessian_analysis["lanczos_expectation"].N
        log_sval_kaplan_yorke_hist = density_lyapunov_dimension(
            log_sval_density["bins"],
            log_sval_density["hist_density"],
            full_dim=full_dim,
            mode="hist",
        )
        log_sval_kaplan_yorke_smooth = density_lyapunov_dimension(
            log_sval_density["grid"],
            log_sval_density["smooth_density"],
            full_dim=full_dim,
            mode="smooth",
        )
        rds_probe_maxima = torch.stack([values.max().to(torch.float64) for values in log_sval_ritz_values])
        rds_sharpness_metrics = {
            "rds_sharpness_log_sval_max": rds_probe_maxima.max().item(),
            "rds_sharpness_log_sval_max_mean": rds_probe_maxima.mean().item(),
            "rds_sharpness_log_sval_max_std": (
                rds_probe_maxima.std(unbiased=True).item() if len(rds_probe_maxima) > 1 else 0.0
            ),
            "log_sval_kaplan_yorke_hist": log_sval_kaplan_yorke_hist,
            "log_sval_kaplan_yorke_smooth": log_sval_kaplan_yorke_smooth,
        }

        hessian_density_artifact = {
            "raw_ritz_values": raw_ritz_values,
            "raw_weights": raw_weights,
            "raw_hessian_density": raw_hessian_density,
            "log_sval_density": log_sval_density,
            "sharpness_metrics": sharpness_metrics,
            "rds_sharpness_metrics": rds_sharpness_metrics,
            "analysis_config": {
                "hessian_batch_size": analysis_args.hessian_batch_size,
                "hessian_accumulation_steps": analysis_args.hessian_accumulation_steps,
                "hessian_effective_batch_size": (
                    analysis_args.hessian_batch_size * analysis_args.hessian_accumulation_steps
                ),
                "hessian_max_train_samples": analysis_args.hessian_max_train_samples,
                "hessian_num_random_vectors": analysis_args.hessian_num_random_vectors,
                "hessian_lanczos_steps": analysis_args.hessian_lanczos_steps,
                "hessian_ritz_solver": analysis_args.hessian_ritz_solver,
                "hessian_forward_ad": analysis_args.hessian_forward_ad,
                "sharpness_lanczos_steps": analysis_args.sharpness_lanczos_steps,
                "sharpness_ritz_solver": analysis_args.sharpness_ritz_solver,
            },
        }
        hessian_density_metrics.update(
            {
                "hessian_raw_density_min": raw_hessian_density["value_min"],
                "hessian_raw_density_max": raw_hessian_density["value_max"],
                "hessian_log_sval_density_min": log_sval_density["value_min"],
                "hessian_log_sval_density_max": log_sval_density["value_max"],
                "rds_sharpness_log_sval_max": rds_sharpness_metrics["rds_sharpness_log_sval_max"],
                "rds_sharpness_log_sval_max_mean": rds_sharpness_metrics["rds_sharpness_log_sval_max_mean"],
                "rds_sharpness_log_sval_max_std": rds_sharpness_metrics["rds_sharpness_log_sval_max_std"],
                "log_sval_kaplan_yorke_hist": rds_sharpness_metrics["log_sval_kaplan_yorke_hist"],
                "log_sval_kaplan_yorke_smooth": rds_sharpness_metrics["log_sval_kaplan_yorke_smooth"],
            }
        )

    hessian_density_path = os.path.join(training_args.output_dir, "analysis_hessian_density.pt")
    torch.save(hessian_density_artifact, hessian_density_path)
    trainer.save_metrics("analysis_hessian_density", hessian_density_metrics)

    kwargs = {"finetuned_from": model_args.model_name_or_path, "tasks": "text-generation"}
    if data_args.dataset_name is not None:
        kwargs["dataset_tags"] = data_args.dataset_name
        if data_args.dataset_config_name is not None:
            kwargs["dataset_args"] = data_args.dataset_config_name
            kwargs["dataset"] = f"{data_args.dataset_name} {data_args.dataset_config_name}"
        else:
            kwargs["dataset"] = data_args.dataset_name

    if training_args.push_to_hub:
        trainer.push_to_hub(**kwargs)
    else:
        trainer.create_model_card(**kwargs)


def _mp_fn(index):
    # For xla_spawn (TPUs)
    main()


if __name__ == "__main__":
    main()
