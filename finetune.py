"""
finetune.py - Single-run LoRA / Q-LoRA training executor

This script is intentionally a one-run executor. The Agent is responsible for
the multi-round autoresearch loop, while this script focuses on:

- loading the chosen model and dataset
- running one bounded training/eval job
- writing a structured result payload
- optionally appending a row to results.tsv

Usage:
    uv run finetune.py --config config/user_session.yaml
    uv run finetune.py --config config/user_session.yaml --load-in-4bit
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_default_config() -> dict:
    return {
        "base_model": "Qwen/Qwen2.5-0.5B",
        "quantization": {
            "load_in_4bit": False,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_use_double_quant": True,
        },
        "lora": {
            "r": 8,
            "alpha": 16,
            "dropout": 0.1,
            "target_modules": ["q_proj", "v_proj"],
        },
        "training": {
            "learning_rate": 1e-4,
            "batch_size": 1,
            "gradient_accumulation_steps": 8,
            "num_epochs": 1,
            "max_seq_length": 512,
            "time_budget": 60,
            "min_experiments": 6,
            "strategy": "balanced",
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "fp16": False,
            "bf16": True,
            "gradient_checkpointing": True,
        },
        "data": {
            "train_file": "data/processed/train.json",
            "val_file": "data/processed/val.json",
            "max_samples": None,
            "max_val_samples": None,
        },
        "checkpoint": {
            "output_dir": "checkpoints",
            "save_total_limit": 3,
        },
        "hardware": {
            "max_vram_gb": 6.4,
            "safe_margin": 0.8,
        },
        "logging": {
            "log_to_file": True,
            "log_file": "run.log",
        },
        "timeout": {
            "stuck_detection_multiplier": 4,
        },
    }


def merge_missing_defaults(config: dict) -> dict:
    defaults = get_default_config()

    for key, value in defaults.items():
        if key not in config:
            config[key] = value
            continue

        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                config[key].setdefault(sub_key, sub_value)

    return config


def build_result_payload(config: dict, exp_id: str, metrics: dict) -> dict:
    return {
        "schema_version": "1.0",
        "timestamp": datetime.now().isoformat(),
        "exp_id": exp_id,
        "base_model": config["base_model"],
        "strategy": config["training"].get("strategy", "balanced"),
        "min_experiments": config["training"].get("min_experiments", 6),
        "time_budget": config["training"]["time_budget"],
        "train_file": config["data"]["train_file"],
        "val_file": config["data"]["val_file"],
        "quantization": {
            "load_in_4bit": config.get("quantization", {}).get("load_in_4bit", False),
            "bnb_4bit_quant_type": config.get("quantization", {}).get(
                "bnb_4bit_quant_type", "nf4"
            ),
            "bnb_4bit_compute_dtype": config.get("quantization", {}).get(
                "bnb_4bit_compute_dtype", "bfloat16"
            ),
        },
        "lora": {
            "r": config["lora"]["r"],
            "alpha": config["lora"]["alpha"],
            "dropout": config["lora"]["dropout"],
            "target_modules": config["lora"]["target_modules"],
        },
        "training": {
            "learning_rate": config["training"]["learning_rate"],
            "batch_size": config["training"]["batch_size"],
            "gradient_accumulation_steps": config["training"][
                "gradient_accumulation_steps"
            ],
            "max_seq_length": config["training"]["max_seq_length"],
            "gradient_checkpointing": config["training"].get(
                "gradient_checkpointing", False
            ),
            "bf16": config["training"]["bf16"],
            "fp16": config["training"]["fp16"],
        },
        "metrics": metrics,
    }


def load_dataset_records(
    train_file: str,
    val_file: str,
    max_samples: int | None = None,
    max_val_samples: int | None = None,
):
    if not os.path.exists(train_file):
        print(f"[WARN] train file not found: {train_file}")
        return None, None

    with open(train_file, "r", encoding="utf-8") as file:
        train_data = json.load(file)

    if os.path.exists(val_file):
        with open(val_file, "r", encoding="utf-8") as file:
            val_data = json.load(file)
    else:
        split_index = int(len(train_data) * 0.9)
        val_data = train_data[split_index:]
        train_data = train_data[:split_index]

    if max_samples:
        train_data = train_data[:max_samples]
    if max_val_samples:
        val_data = val_data[:max_val_samples]

    print(f"[INFO] train samples: {len(train_data)}")
    print(f"[INFO] val samples: {len(val_data)}")
    return train_data, val_data


def preprocess_function(examples, tokenizer, max_length: int):
    texts = []
    for instruction, user_input, output in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        if user_input:
            text = (
                f"### Instruction:\n{instruction}\n\n"
                f"### Input:\n{user_input}\n\n"
                f"### Response:\n{output}"
            )
        else:
            text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
        texts.append(text)

    result = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None,
    )
    result["labels"] = [token_ids.copy() for token_ids in result["input_ids"]]
    return result


def get_compute_dtype(name: str):
    return getattr(torch, name)


def load_model_and_tokenizer(model_name: str, quantization_config: dict):
    print(f"[INFO] loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_qlora = quantization_config.get("load_in_4bit", False)

    if use_qlora:
        print("[INFO] mode: Q-LoRA (4-bit)")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quantization_config.get(
                "bnb_4bit_quant_type", "nf4"
            ),
            bnb_4bit_compute_dtype=get_compute_dtype(
                quantization_config.get("bnb_4bit_compute_dtype", "bfloat16")
            ),
            bnb_4bit_use_double_quant=quantization_config.get(
                "bnb_4bit_use_double_quant", True
            ),
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="cuda:0",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        print("[INFO] mode: standard LoRA")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16,
            device_map="cuda:0",
            trust_remote_code=True,
        )

    total_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"[INFO] model params: {total_params:,}")
    return model, tokenizer


def setup_lora(model, lora_config: dict):
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_config["r"],
        lora_alpha=lora_config["alpha"],
        lora_dropout=lora_config["dropout"],
        target_modules=lora_config["target_modules"],
        bias="none",
    )

    model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"[INFO] trainable params: {trainable:,} / {total:,} "
        f"({100 * trainable / total:.2f}%)"
    )
    return model


class TimeBudgetCallback(TrainerCallback):
    def __init__(self, time_budget: int):
        self.time_budget = time_budget
        self.start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_begin(self, args, state, control, **kwargs):
        if self.start_time is None:
            self.start_time = time.time()

        if time.time() - self.start_time >= self.time_budget:
            print(f"\n[INFO] time budget reached: {self.time_budget}s")
            control.should_training_stop = True


class TimeBudgetTrainer(Trainer):
    def __init__(self, time_budget: int = 60, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback(TimeBudgetCallback(time_budget))


def save_resume_state(exp_id: str, config: dict, checkpoint_path: Path):
    state = {
        "last_round": exp_id,
        "last_config": config,
        "best_checkpoint": str(checkpoint_path),
        "timestamp": datetime.now().isoformat(),
    }
    with open("resume_state.json", "w", encoding="utf-8") as file:
        json.dump(state, file, indent=2, ensure_ascii=False)
    print("[INFO] resume_state.json saved")


def save_experiment_result(results: dict, result_file: str | None = None):
    checkpoint_path = Path(results["metrics"]["checkpoint_path"])
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    checkpoint_result_file = checkpoint_path / "result.json"
    with open(checkpoint_result_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
    print(f"[INFO] structured result saved: {checkpoint_result_file}")

    if result_file:
        with open(result_file, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)
        print(f"[INFO] structured result saved: {result_file}")


def append_results_tsv(
    results: dict,
    results_tsv: str,
    config_changes: str = "",
    status: str = "completed",
    decision_reason: str = "",
    prompt_eval_summary: str = "",
    notes: str = "",
):
    fieldnames = [
        "exp_id",
        "timestamp",
        "base_model",
        "config_changes",
        "train_loss",
        "val_loss",
        "perplexity",
        "peak_vram_mb",
        "duration_sec",
        "checkpoint_path",
        "prompt_eval_summary",
        "status",
        "decision_reason",
        "notes",
    ]

    metrics = results["metrics"]
    row = {
        "exp_id": results["exp_id"],
        "timestamp": results["timestamp"],
        "base_model": results["base_model"],
        "config_changes": config_changes,
        "train_loss": f"{metrics['train_loss']:.6f}",
        "val_loss": f"{metrics['val_loss']:.6f}",
        "perplexity": f"{metrics['perplexity']:.2f}",
        "peak_vram_mb": f"{metrics['peak_vram_mb']:.1f}",
        "duration_sec": metrics["duration_sec"],
        "checkpoint_path": metrics["checkpoint_path"],
        "prompt_eval_summary": prompt_eval_summary,
        "status": status,
        "decision_reason": decision_reason,
        "notes": notes,
    }

    file_exists = os.path.exists(results_tsv) and os.path.getsize(results_tsv) > 0
    with open(results_tsv, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter="\t")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"[INFO] results appended to: {results_tsv}")


def train(config: dict, exp_id: str = "001"):
    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available")
        return None

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"[INFO] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
    )
    print(f"[INFO] strategy: {config['training'].get('strategy', 'balanced')}")
    print(f"[INFO] min_experiments: {config['training'].get('min_experiments', 6)}")

    model, tokenizer = load_model_and_tokenizer(
        config["base_model"], config.get("quantization", {})
    )
    model = setup_lora(model, config["lora"])

    train_data, val_data = load_dataset_records(
        config["data"]["train_file"],
        config["data"]["val_file"],
        config["data"].get("max_samples"),
        config["data"].get("max_val_samples"),
    )
    if train_data is None:
        print("[ERROR] failed to load train data")
        return None

    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)
    max_length = config["training"]["max_seq_length"]

    train_dataset = train_dataset.map(
        lambda batch: preprocess_function(batch, tokenizer, max_length),
        batched=True,
        remove_columns=train_dataset.column_names,
    )
    val_dataset = val_dataset.map(
        lambda batch: preprocess_function(batch, tokenizer, max_length),
        batched=True,
        remove_columns=val_dataset.column_names,
    )

    output_dir = Path(config["checkpoint"]["output_dir"]) / f"exp_{exp_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config["training"]["num_epochs"],
        per_device_train_batch_size=config["training"]["batch_size"],
        per_device_eval_batch_size=config["training"]["batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        warmup_ratio=config["training"]["warmup_ratio"],
        weight_decay=config["training"]["weight_decay"],
        max_grad_norm=config["training"]["max_grad_norm"],
        fp16=config["training"]["fp16"],
        bf16=config["training"]["bf16"],
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=config["checkpoint"]["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        disable_tqdm=False,
        gradient_checkpointing=config["training"].get("gradient_checkpointing", False),
    )

    trainer = TimeBudgetTrainer(
        time_budget=config["training"]["time_budget"],
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    print(
        f"[INFO] training starts (time budget: {config['training']['time_budget']}s)"
    )
    started_at = time.time()

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n[INFO] interrupted by user, saving resume state")
        save_resume_state(exp_id, config, output_dir)
        raise
    except Exception as error:
        print(f"[ERROR] training failed: {error}")
        if "out of memory" in str(error).lower():
            print("[INFO] OOM detected, suggest lowering batch size")
        raise

    eval_results = trainer.evaluate()
    ended_at = time.time()

    train_loss = 0.0
    for item in reversed(trainer.state.log_history):
        if "loss" in item:
            train_loss = item["loss"]
            break

    val_loss = eval_results.get("eval_loss", 0.0)
    perplexity = math.exp(val_loss) if val_loss > 0 else float("inf")
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    duration_sec = int(ended_at - started_at)

    checkpoint_path = str(output_dir)
    model.save_pretrained(checkpoint_path)
    tokenizer.save_pretrained(checkpoint_path)

    print("\n" + "=" * 60)
    print("Experiment Result")
    print("=" * 60)
    print(f"exp_id:           {exp_id}")
    print(f"base_model:       {config['base_model']}")
    print(
        f"load_in_4bit:     {config.get('quantization', {}).get('load_in_4bit', False)}"
    )
    print(f"strategy:         {config['training'].get('strategy', 'balanced')}")
    print(f"min_experiments:  {config['training'].get('min_experiments', 6)}")
    print(f"train_loss:       {train_loss:.6f}")
    print(f"val_loss:         {val_loss:.6f}")
    print(f"perplexity:       {perplexity:.2f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"duration_sec:     {duration_sec}")
    print(f"checkpoint_path:  {checkpoint_path}")
    print("=" * 60)

    metrics = {
        "train_loss": train_loss,
        "val_loss": val_loss,
        "perplexity": perplexity,
        "peak_vram_mb": peak_vram_mb,
        "duration_sec": duration_sec,
        "checkpoint_path": checkpoint_path,
    }
    return build_result_payload(config, exp_id, metrics)


def main():
    parser = argparse.ArgumentParser(description="LoRA / Q-LoRA fine-tuning")
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--exp-id", type=str, default="001")
    parser.add_argument("--load-in-4bit", action="store_true")

    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--time-budget", type=int, default=None)
    parser.add_argument("--min-experiments", type=int, default=None)
    parser.add_argument("--strategy", type=str, default=None)
    parser.add_argument("--train-file", type=str, default=None)
    parser.add_argument("--val-file", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--result-file", type=str, default=None)
    parser.add_argument("--append-results", type=str, default=None)
    parser.add_argument("--config-changes", type=str, default="")
    parser.add_argument("--status", type=str, default="completed")
    parser.add_argument("--decision-reason", type=str, default="")
    parser.add_argument("--prompt-eval-summary", type=str, default="")
    parser.add_argument("--notes", type=str, default="")

    args = parser.parse_args()

    if os.path.exists(args.config):
        config = load_config(args.config)
        print(f"[INFO] loaded config: {args.config}")
    else:
        config = get_default_config()
        print("[INFO] using default config")

    config = merge_missing_defaults(config)

    if args.load_in_4bit:
        config["quantization"]["load_in_4bit"] = True
        print("[INFO] CLI enabled Q-LoRA (4-bit)")
    if args.lora_r is not None:
        config["lora"]["r"] = args.lora_r
    if args.lora_alpha is not None:
        config["lora"]["alpha"] = args.lora_alpha
    if args.learning_rate is not None:
        config["training"]["learning_rate"] = args.learning_rate
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.time_budget is not None:
        config["training"]["time_budget"] = args.time_budget
    if args.min_experiments is not None:
        config["training"]["min_experiments"] = args.min_experiments
    if args.strategy is not None:
        config["training"]["strategy"] = args.strategy
    if args.train_file is not None:
        config["data"]["train_file"] = args.train_file
    if args.val_file is not None:
        config["data"]["val_file"] = args.val_file
    if args.output_dir is not None:
        config["checkpoint"]["output_dir"] = args.output_dir

    results = train(config, args.exp_id)
    if results:
        save_experiment_result(results, args.result_file)
        if args.append_results:
            append_results_tsv(
                results,
                args.append_results,
                config_changes=args.config_changes,
                status=args.status,
                decision_reason=args.decision_reason,
                prompt_eval_summary=args.prompt_eval_summary,
                notes=args.notes,
            )

    print("\n[DONE] training finished")


if __name__ == "__main__":
    main()
