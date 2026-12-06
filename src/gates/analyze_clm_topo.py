#!/usr/bin/env python
"""Forward-trajectory topological analysis for causal language models."""

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path

import datasets
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from sklearn.metrics.pairwise import pairwise_distances
from torch.utils.data import DataLoader

from gates.analyze_clm import DataTrainingArguments, ModelArguments, split_streaming_dataset
from transformers import (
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


from gates.topology import E_alpha, calculate_ph_dim_from_dm


check_min_version("5.3.0")
require_version("datasets>=2.14.0", "Install the experiment dependencies with: python -m pip install -e '.[experiments]' from the repository root")

logger = logging.getLogger(__name__)


@dataclass
class TopologyArguments:
    topo_enable_dd: bool = field(
        default=True,
        metadata={"help": "Enable data-dependent topology metrics based on per-example loss vectors."},
    )
    topo_enable_euc: bool = field(
        default=False,
        metadata={"help": "Enable Euclidean topology metrics based on full flattened weight snapshots."},
    )
    topo_enable_e_alpha: bool = field(
        default=True,
        metadata={"help": "Compute E_alpha on the requested distance matrices."},
    )
    topo_enable_phdim: bool = field(
        default=False,
        metadata={"help": "Compute PH dimension on the requested distance matrices."},
    )
    topo_num_points: int = field(
        default=64,
        metadata={"help": "Number of recorded optimizer-step snapshots in the forward trajectory."},
    )
    topo_record_every: int = field(
        default=1,
        metadata={"help": "Record one trajectory point every this many optimizer steps."},
    )
    topo_alpha: float = field(
        default=1.0,
        metadata={"help": "Alpha used by E_alpha and PH-dimension calculations."},
    )
    topo_dd_num_examples: int = field(
        default=2048,
        metadata={"help": "Fixed number of grouped train examples used for the data-dependent loss vectors."},
    )
    topo_dd_metric: str = field(
        default="manhattan",
        metadata={"help": "Metric used between per-example loss vectors.", "choices": ["manhattan", "euclidean"]},
    )
    topo_phdim_min_points: int = field(
        default=16,
        metadata={"help": "Minimum subsample size for PH-dimension estimation."},
    )
    topo_phdim_point_jump: int = field(
        default=8,
        metadata={"help": "Point-count increment for PH-dimension estimation."},
    )
    topo_save_distance_matrices: bool = field(
        default=False,
        metadata={"help": "Persist the Euclidean/data-dependent distance matrices inside the artifact file."},
    )
    topo_merge_all_results: bool = field(
        default=True,
        metadata={"help": "Merge topology metrics into all_results.json."},
    )


def safe_json_dump(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp_path, path)


def topology_mode_tag(topology_args: TopologyArguments) -> str:
    if topology_args.topo_enable_dd and topology_args.topo_enable_euc:
        return "both"
    if topology_args.topo_enable_dd:
        return "dd"
    if topology_args.topo_enable_euc:
        return "euc"
    raise ValueError("At least one topology mode must be enabled.")


def suffix_metric_keys(metrics: dict, mode_tag: str) -> dict:
    return {f"{key}_{mode_tag}": value for key, value in metrics.items()}


def merge_topology_results(output_dir: Path, mode_tag: str, payload: dict) -> None:
    aggregate_path = output_dir / "analysis_topo_results.json"
    if aggregate_path.exists():
        with aggregate_path.open() as fh:
            aggregate = json.load(fh)
    else:
        aggregate = {}
    aggregate[mode_tag] = payload
    safe_json_dump(aggregate_path, aggregate)


def load_lm_datasets(model_args, data_args, tokenizer):
    if data_args.dataset_name is not None:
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

    column_names = list(raw_datasets["train"].features)
    text_column_name = "text" if "text" in column_names else column_names[0]
    tok_logger = transformers.utils.logging.get_logger("transformers.tokenization_utils_base")

    def tokenize_function(examples):
        with CaptureLogger(tok_logger) as cl:
            output = tokenizer(examples[text_column_name])
        if "Token indices sequence length is longer than the" in cl.out:
            tok_logger.warning(
                "^^^^^^^^^^^^^^^^ Please ignore the warning above - this long input will be chunked into smaller bits"
                " before being passed to the model."
            )
        return output

    with training_args_main_process_first(data_args):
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

    max_pos_embeddings = 1024
    if hasattr(tokenizer, "model_max_length"):
        max_pos_embeddings = min(max_pos_embeddings, tokenizer.model_max_length)

    if data_args.block_size is None:
        block_size = max_pos_embeddings
    else:
        block_size = min(data_args.block_size, tokenizer.model_max_length)

    def group_texts(examples):
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        total_length = (total_length // block_size) * block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    with training_args_main_process_first(data_args, desc=f"grouping texts in chunks of {block_size}"):
        if not data_args.streaming:
            lm_datasets = tokenized_datasets.map(
                group_texts,
                batched=True,
                num_proc=data_args.preprocessing_num_workers,
                load_from_cache_file=not data_args.overwrite_cache,
                desc=f"Grouping texts in chunks of {block_size}",
            )
        else:
            lm_datasets = tokenized_datasets.map(group_texts, batched=True)

    return lm_datasets


class _NoopContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def training_args_main_process_first(data_args, desc: str = ""):
    del data_args
    return _NoopContext()


def select_subset(dataset, max_samples, streaming):
    if max_samples is None:
        return dataset
    if streaming:
        return dataset.take(max_samples)
    return dataset.select(range(min(len(dataset), max_samples)))


def compute_sequence_losses(model, dataset, batch_size):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=default_data_collator)
    model.eval()
    per_example_losses = []
    total_items = 0
    total_loss = 0.0

    for batch in dataloader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        labels = batch["labels"]
        with torch.no_grad():
            outputs = model(**batch)
            logits = outputs.logits.float()
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            token_losses = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
                ignore_index=-100,
            ).view(shift_labels.shape)
            valid_mask = shift_labels.ne(-100)
            token_counts = valid_mask.sum(dim=-1).clamp_min(1)
            seq_losses = (token_losses * valid_mask).sum(dim=-1) / token_counts
        per_example_losses.append(seq_losses.cpu())
        total_items += int(token_counts.sum().item())
        total_loss += float((seq_losses * token_counts).sum().item())

    loss_vector = torch.cat(per_example_losses, dim=0).numpy().astype(np.float32)
    mean_loss = total_loss / max(total_items, 1)
    return {
        "loss_vector": loss_vector,
        "mean_loss": mean_loss,
        "num_examples": int(loss_vector.shape[0]),
        "num_tokens": total_items,
    }


def flatten_model_params(model):
    chunks = []
    for param in model.parameters():
        chunks.append(param.detach().view(-1).to(dtype=torch.float32, device="cpu"))
    return torch.cat(chunks, dim=0).numpy()


def compute_distance_matrix(vectors, metric):
    return pairwise_distances(vectors, metric=metric).astype(np.float64, copy=False)


def compute_topology_metrics(distance_matrix, topology_args):
    metrics = {}
    if topology_args.topo_enable_e_alpha:
        metrics["e_alpha"] = float(E_alpha(distance_matrix, alpha=topology_args.topo_alpha))
    if topology_args.topo_enable_phdim:
        max_points = distance_matrix.shape[0]
        min_points = min(topology_args.topo_phdim_min_points, max_points - 1)
        if min_points < 2:
            raise ValueError("Need at least 3 trajectory points for PH dimension.")
        point_jump = max(1, topology_args.topo_phdim_point_jump)
        metrics["phdim"] = float(
            calculate_ph_dim_from_dm(
                distance_matrix,
                min_points=min_points,
                max_points=max_points,
                point_jump=point_jump,
                alpha=topology_args.topo_alpha,
            )
        )
    return metrics


def collect_forward_trajectory(trainer, model, train_dataset, dd_dataset, topology_args):
    optimizer = trainer.create_optimizer()
    model.zero_grad(set_to_none=True)
    model.train()

    train_dataloader = trainer.get_train_dataloader()
    data_iter = iter(train_dataloader)

    records = {
        "weight_vectors": [],
        "loss_vectors": [],
        "steps": [],
        "dd_eval_wall_times": [],
    }
    optimizer_steps = 0
    grad_accum = max(1, trainer.args.gradient_accumulation_steps)

    records["steps"].append(0)
    if topology_args.topo_enable_euc:
        records["weight_vectors"].append(flatten_model_params(model))
    if topology_args.topo_enable_dd:
        dd_start = time.time()
        dd_eval = compute_sequence_losses(model, dd_dataset, trainer.args.per_device_eval_batch_size)
        records["loss_vectors"].append(dd_eval["loss_vector"])
        records["dd_eval_wall_times"].append(time.time() - dd_start)
    logger.info(
        "Recorded topology point %d/%d at optimizer step %d.",
        len(records["steps"]),
        topology_args.topo_num_points,
        0,
    )

    while len(records["steps"]) < topology_args.topo_num_points:
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_dataloader)
                batch = next(data_iter)
            batch = trainer._prepare_inputs(batch)
            loss = trainer.compute_loss(model, batch)
            loss.backward()
        optimizer.step()
        optimizer_steps += 1

        if optimizer_steps % topology_args.topo_record_every != 0:
            continue

        records["steps"].append(optimizer_steps)

        if topology_args.topo_enable_euc:
            records["weight_vectors"].append(flatten_model_params(model))

        if topology_args.topo_enable_dd:
            dd_start = time.time()
            dd_eval = compute_sequence_losses(model, dd_dataset, trainer.args.per_device_eval_batch_size)
            records["loss_vectors"].append(dd_eval["loss_vector"])
            records["dd_eval_wall_times"].append(time.time() - dd_start)

        logger.info(
            "Recorded topology point %d/%d at optimizer step %d.",
            len(records["steps"]),
            topology_args.topo_num_points,
            optimizer_steps,
        )

    return records


def merge_into_all_results(output_dir: Path, metrics: dict, enabled: bool):
    if not enabled:
        return
    all_results_path = output_dir / "all_results.json"
    if all_results_path.exists():
        with all_results_path.open() as fh:
            all_results = json.load(fh)
    else:
        all_results = {}
    all_results.update(metrics)
    safe_json_dump(all_results_path, all_results)


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, TopologyArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args, topology_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args, topology_args = parser.parse_args_into_dataclasses()

    if not topology_args.topo_enable_dd and not topology_args.topo_enable_euc:
        raise ValueError("At least one of --topo_enable_dd or --topo_enable_euc must be enabled.")
    if not topology_args.topo_enable_e_alpha and not topology_args.topo_enable_phdim:
        raise ValueError("At least one of --topo_enable_e_alpha or --topo_enable_phdim must be enabled.")

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    transformers.utils.logging.set_verbosity_info()
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
        training_args.local_process_index,
        training_args.device,
        training_args.n_gpu,
        training_args.parallel_mode.value == "distributed",
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("Topology parameters %s", topology_args)

    set_seed(training_args.seed)

    config_kwargs = {
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "token": model_args.token,
        "trust_remote_code": model_args.trust_remote_code,
    }
    if model_args.config_name:
        config = AutoConfig.from_pretrained(model_args.config_name, **config_kwargs)
    else:
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, **config_kwargs)

    tokenizer_kwargs = {
        "cache_dir": model_args.cache_dir,
        "use_fast": model_args.use_fast_tokenizer,
        "revision": model_args.model_revision,
        "token": model_args.token,
        "trust_remote_code": model_args.trust_remote_code,
    }
    if model_args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name, **tokenizer_kwargs)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, **tokenizer_kwargs)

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
    logger.info(
        "Loaded model from %s - Total size=%.2fM params",
        model_args.model_name_or_path,
        sum({p.data_ptr(): p.numel() for p in model.parameters()}.values()) / 2**20,
    )

    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))

    lm_datasets = load_lm_datasets(model_args, data_args, tokenizer)
    full_train_dataset = lm_datasets["train"]
    train_dataset = select_subset(full_train_dataset, data_args.max_train_samples, data_args.streaming)
    dd_dataset = select_subset(full_train_dataset, topology_args.topo_dd_num_examples, data_args.streaming)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=None if is_torch_xla_available() else None,
        preprocess_logits_for_metrics=None,
    )

    logger.info(
        "Collecting forward trajectory with %d points, record_every=%d, dd=%s, euc=%s.",
        topology_args.topo_num_points,
        topology_args.topo_record_every,
        topology_args.topo_enable_dd,
        topology_args.topo_enable_euc,
    )
    if topology_args.topo_enable_dd:
        logger.info(
            "Using a fixed DD subset of %d grouped train examples throughout the trajectory.",
            len(dd_dataset) if not data_args.streaming else topology_args.topo_dd_num_examples,
        )
    collect_start = time.time()
    trajectory = collect_forward_trajectory(trainer, model, train_dataset, dd_dataset, topology_args)
    collect_wall = time.time() - collect_start

    mode_tag = topology_mode_tag(topology_args)

    metrics = {
        "analysis_topo_num_points": len(trajectory["steps"]),
        "analysis_topo_record_every": topology_args.topo_record_every,
        "analysis_topo_forward_optimizer_steps": trajectory["steps"][-1] if trajectory["steps"] else 0,
        "analysis_topo_alpha": topology_args.topo_alpha,
        "analysis_topo_collect_runtime": collect_wall,
    }
    artifact = {
        "trajectory_steps": trajectory["steps"],
        "topology_config": {
            "topo_enable_dd": topology_args.topo_enable_dd,
            "topo_enable_euc": topology_args.topo_enable_euc,
            "topo_enable_e_alpha": topology_args.topo_enable_e_alpha,
            "topo_enable_phdim": topology_args.topo_enable_phdim,
            "topo_num_points": topology_args.topo_num_points,
            "topo_record_every": topology_args.topo_record_every,
            "topo_alpha": topology_args.topo_alpha,
            "topo_dd_metric": topology_args.topo_dd_metric,
            "topo_dd_num_examples": topology_args.topo_dd_num_examples,
            "topo_phdim_min_points": topology_args.topo_phdim_min_points,
            "topo_phdim_point_jump": topology_args.topo_phdim_point_jump,
        },
    }

    if topology_args.topo_enable_dd:
        dd_vectors = np.stack(trajectory["loss_vectors"], axis=0)
        dd_dm = compute_distance_matrix(dd_vectors, topology_args.topo_dd_metric)
        dd_metrics = compute_topology_metrics(dd_dm, topology_args)
        metrics["analysis_topo_dd_num_examples"] = dd_vectors.shape[1]
        metrics["analysis_topo_dd_metric"] = topology_args.topo_dd_metric
        metrics["analysis_topo_dd_eval_runtime_mean"] = (
            float(np.mean(trajectory["dd_eval_wall_times"])) if trajectory["dd_eval_wall_times"] else 0.0
        )
        if "e_alpha" in dd_metrics:
            metrics["analysis_topo_e_alpha_dd"] = dd_metrics["e_alpha"]
        if "phdim" in dd_metrics:
            metrics["analysis_topo_phdim_dd"] = dd_metrics["phdim"]
        artifact["loss_vectors_shape"] = dd_vectors.shape
        if topology_args.topo_save_distance_matrices:
            artifact["dd_distance_matrix"] = dd_dm

    if topology_args.topo_enable_euc:
        euc_vectors = np.stack(trajectory["weight_vectors"], axis=0)
        euc_dm = compute_distance_matrix(euc_vectors, "euclidean")
        euc_metrics = compute_topology_metrics(euc_dm, topology_args)
        metrics["analysis_topo_euc_num_parameters"] = euc_vectors.shape[1]
        if "e_alpha" in euc_metrics:
            metrics["analysis_topo_e_alpha_euc"] = euc_metrics["e_alpha"]
        if "phdim" in euc_metrics:
            metrics["analysis_topo_phdim_euc"] = euc_metrics["phdim"]
        artifact["weight_vectors_shape"] = euc_vectors.shape
        if topology_args.topo_save_distance_matrices:
            artifact["euc_distance_matrix"] = euc_dm

    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"analysis_topo_results_{mode_tag}.json"
    artifact_path = output_dir / f"analysis_topo_artifact_{mode_tag}.pt"
    safe_json_dump(results_path, metrics)
    torch.save(artifact, artifact_path)
    merge_topology_results(output_dir, mode_tag, metrics)
    merge_into_all_results(output_dir, suffix_metric_keys(metrics, mode_tag), topology_args.topo_merge_all_results)

    logger.info("Saved topology metrics to %s", results_path)
    logger.info("Saved topology artifact to %s", artifact_path)


if __name__ == "__main__":
    main()
