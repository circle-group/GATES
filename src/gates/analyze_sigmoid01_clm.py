#!/usr/bin/env python
"""Sigmoid-0/1 evaluation for causal language models."""

import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path

import datasets
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

import transformers
from gates.analyze_clm import DataTrainingArguments, ModelArguments, split_streaming_dataset
from gates.sigmoid01loss import ForCausalLMSigmoid01Loss
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    default_data_collator,
    set_seed,
)
from transformers.testing_utils import CaptureLogger
from transformers.utils.versions import require_version


require_version("datasets>=2.14.0", "To fix: pip install datasets>=2.14.0")

logger = logging.getLogger(__name__)


@dataclass
class SigmoidEvalArguments:
    per_device_eval_batch_size: int = field(
        default=8,
        metadata={"help": "Batch size used for train-eval and test-eval."},
    )
    output_dir: str | None = field(
        default=None,
        metadata={"help": "Directory where the evaluation JSON files will be written."},
    )
    seed: int = field(
        default=42,
        metadata={"help": "Random seed for deterministic dataset operations."},
    )
    sigmoid01_precision: float = field(
        default=1.0,
        metadata={"help": "Precision parameter for the sigmoid 0-1 surrogate."},
    )
    overwrite_all_results: bool = field(
        default=True,
        metadata={"help": "Merge the new metrics into all_results.json if it already exists."},
    )
    max_test_samples: int | None = field(
        default=None,
        metadata={"help": "Optional cap on test examples, mainly for debugging."},
    )


def safe_json_dump(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp_path, path)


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

    if hasattr(tokenizer, "model_max_length"):
        tokenizer_max_length = tokenizer.model_max_length
    else:
        tokenizer_max_length = 1024

    if data_args.block_size is None:
        block_size = tokenizer_max_length
        if block_size > 1024:
            block_size = 1024
    else:
        block_size = min(data_args.block_size, tokenizer_max_length)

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

    train_dataset = lm_datasets["train"]
    if data_args.max_train_samples is not None:
        if data_args.streaming:
            train_dataset = train_dataset.take(data_args.max_train_samples)
        else:
            train_dataset = train_dataset.select(range(min(len(train_dataset), data_args.max_train_samples)))

    test_dataset = lm_datasets["test"]
    return train_dataset, test_dataset


def evaluate_sigmoid01(model, dataset, batch_size, precision, ignore_index=-100):
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=default_data_collator,
    )
    model.eval()
    total_loss = 0.0
    total_items = 0
    start_time = time.time()

    for batch in dataloader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        labels = batch["labels"]
        with torch.no_grad():
            outputs = model(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask"))
            shift_labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
            num_items = (shift_labels != ignore_index).sum()
            if num_items.item() == 0:
                continue
            loss = ForCausalLMSigmoid01Loss(
                outputs.logits,
                labels,
                vocab_size=outputs.logits.shape[-1],
                num_items_in_batch=num_items,
                ignore_index=ignore_index,
                shift_labels=shift_labels,
                precision=precision,
            )
        total_loss += float(loss.detach().cpu()) * int(num_items.detach().cpu())
        total_items += int(num_items.detach().cpu())

    runtime = time.time() - start_time
    mean_loss = total_loss / total_items if total_items > 0 else float("nan")
    return {
        "sigmoid01_loss": mean_loss,
        "sigmoid01_items": total_items,
        "sigmoid01_runtime": runtime,
        "sigmoid01_samples": len(dataset),
    }


def merge_all_results(output_dir: Path, metrics: dict) -> None:
    all_results_path = output_dir / "all_results.json"
    if all_results_path.exists():
        with all_results_path.open() as fh:
            payload = json.load(fh)
    else:
        payload = {}
    payload.update(metrics)
    safe_json_dump(all_results_path, payload)


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, SigmoidEvalArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, eval_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, eval_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    transformers.utils.logging.set_verbosity_info()
    logger.setLevel(logging.INFO)
    datasets.utils.logging.set_verbosity(logging.INFO)
    transformers.utils.logging.set_verbosity(logging.INFO)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    set_seed(eval_args.seed)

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
        config=config,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
        dtype=dtype,
        attn_implementation="eager",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    logger.info("Loaded model from %s onto %s", model_args.model_name_or_path, device)

    train_dataset, test_dataset = load_lm_datasets(model_args, data_args, tokenizer)
    if eval_args.max_test_samples is not None:
        if data_args.streaming:
            test_dataset = test_dataset.take(eval_args.max_test_samples)
        else:
            test_dataset = test_dataset.select(range(min(len(test_dataset), eval_args.max_test_samples)))

    output_dir = Path(eval_args.output_dir or model_args.model_name_or_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("*** Sigmoid 0-1 Train-set evaluation ***")
    train_metrics = evaluate_sigmoid01(
        model=model,
        dataset=train_dataset,
        batch_size=eval_args.per_device_eval_batch_size,
        precision=eval_args.sigmoid01_precision,
    )
    train_results = {
        "analysis_train_sigmoid01_loss": train_metrics["sigmoid01_loss"],
        "analysis_train_sigmoid01_items": train_metrics["sigmoid01_items"],
        "analysis_train_sigmoid01_runtime": train_metrics["sigmoid01_runtime"],
        "analysis_train_sigmoid01_samples": train_metrics["sigmoid01_samples"],
        "analysis_sigmoid01_precision": eval_args.sigmoid01_precision,
    }
    safe_json_dump(output_dir / "analysis_sigmoid01_train_eval_results.json", train_results)

    logger.info("*** Sigmoid 0-1 Test evaluation ***")
    test_metrics = evaluate_sigmoid01(
        model=model,
        dataset=test_dataset,
        batch_size=eval_args.per_device_eval_batch_size,
        precision=eval_args.sigmoid01_precision,
    )
    test_results = {
        "analysis_test_sigmoid01_loss": test_metrics["sigmoid01_loss"],
        "analysis_test_sigmoid01_items": test_metrics["sigmoid01_items"],
        "analysis_test_sigmoid01_runtime": test_metrics["sigmoid01_runtime"],
        "analysis_test_sigmoid01_samples": test_metrics["sigmoid01_samples"],
        "analysis_sigmoid01_precision": eval_args.sigmoid01_precision,
    }
    safe_json_dump(output_dir / "analysis_sigmoid01_test_results.json", test_results)

    merged_results = {}
    merged_results.update(train_results)
    merged_results.update(test_results)
    merged_results["analysis_sigmoid01_gap_raw"] = (
        merged_results["analysis_test_sigmoid01_loss"] - merged_results["analysis_train_sigmoid01_loss"]
    )
    merged_results["analysis_sigmoid01_gap"] = abs(merged_results["analysis_sigmoid01_gap_raw"])

    safe_json_dump(output_dir / "analysis_sigmoid01_results.json", merged_results)
    if eval_args.overwrite_all_results:
        merge_all_results(output_dir, merged_results)

    logger.info("Saved sigmoid 0-1 evaluation results to %s", output_dir)


if __name__ == "__main__":
    main()
