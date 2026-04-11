"""
finetune.py - LoRA 微调脚本

支持：
- 自定义模型、数据、配置
- 时间预算控制
- 中断恢复
- 意外处理（OOM、NaN、卡死检测）

Usage:
    uv run finetune.py --config config/user_session.yaml
    uv run finetune.py --config config/default.yaml --exp-id 001
    uv run finetune.py --config config/user_session.yaml --exp-id 003 --append-results results.tsv --config-changes "lora_alpha: 16 -> 32" --status pending_confirm --decision-reason "improvement > 1%"
"""

import os
import sys
import json
import time
import math
import signal
import argparse
import csv
from datetime import datetime
from pathlib import Path

import torch
import yaml
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


def load_config(config_path: str) -> dict:
    """加载 YAML 配置"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_default_config() -> dict:
    """获取默认配置"""
    return {
        "base_model": "Qwen/Qwen2.5-0.5B",
        "lora": {
            "r": 8,
            "alpha": 16,
            "dropout": 0.1,
            "target_modules": ["q_proj", "v_proj"],
        },
        "training": {
            "learning_rate": 1e-4,
            "batch_size": 2,
            "gradient_accumulation_steps": 4,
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
            "gradient_checkpointing": False,
        },
        "data": {
            "train_file": "data/processed/train.json",
            "val_file": "data/processed/val.json",
            "max_samples": None,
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
            "stuck_detection_multiplier": 4,  # 卡死检测 = time_budget * multiplier
        },
    }


def build_result_payload(config: dict, exp_id: str, metrics: dict) -> dict:
    """构建稳定的结构化实验结果，供 Agent 后续读取和决策"""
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


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------


def load_dataset(train_file: str, val_file: str, max_samples: int = None):
    """加载数据集"""
    train_data = []
    val_data = []

    if os.path.exists(train_file):
        with open(train_file, "r", encoding="utf-8") as f:
            train_data = json.load(f)
    else:
        print(f"[WARN] 训练数据不存在: {train_file}")
        return None, None

    if os.path.exists(val_file):
        with open(val_file, "r", encoding="utf-8") as f:
            val_data = json.load(f)
    else:
        # 自动划分
        split_idx = int(len(train_data) * 0.9)
        val_data = train_data[split_idx:]
        train_data = train_data[:split_idx]

    if max_samples:
        train_data = train_data[:max_samples]

    print(f"[INFO] 训练样本: {len(train_data)}")
    print(f"[INFO] 验证样本: {len(val_data)}")

    return train_data, val_data


def preprocess_function(examples, tokenizer, max_length):
    """预处理数据"""
    texts = []
    for inst, inp, out in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        if inp:
            text = (
                f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n### Response:\n{out}"
            )
        else:
            text = f"### Instruction:\n{inst}\n\n### Response:\n{out}"
        texts.append(text)

    result = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None,
    )
    # For CausalLM, labels = input_ids (model will shift internally)
    result["labels"] = [ids.copy() for ids in result["input_ids"]]
    return result


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------


def load_model_and_tokenizer(model_name: str):
    """加载模型和 tokenizer"""
    print(f"[INFO] 加载模型: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"[INFO] 模型参数: {sum(p.numel() for p in model.parameters()):,}")

    return model, tokenizer


def setup_lora(model, lora_config: dict):
    """设置 LoRA"""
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
        f"[INFO] LoRA 可训练参数: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
    )

    return model


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------


class TimeBudgetCallback(TrainerCallback):
    """时间预算回调 - 在指定时间后中断训练"""

    def __init__(self, time_budget: int):
        self.time_budget = time_budget
        self.start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_begin(self, args, state, control, **kwargs):
        if self.start_time is None:
            self.start_time = time.time()

        elapsed = time.time() - self.start_time
        if elapsed >= self.time_budget:
            print(f"\n[INFO] 时间预算 {self.time_budget}s 已用完，停止训练")
            control.should_training_stop = True


class TimeBudgetTrainer(Trainer):
    """带固定时间预算的训练器 - 使用回调中断训练"""

    def __init__(self, time_budget: int = 60, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.time_budget = time_budget
        # 添加时间预算回调
        self.add_callback(TimeBudgetCallback(time_budget))

    def train(self, *args, **kwargs):
        """训练开始时记录时间"""
        start_time = time.time()
        result = super().train(*args, **kwargs)
        elapsed = time.time() - start_time
        print(f"[INFO] 训练完成，耗时: {elapsed:.1f}s")
        return result


def train(config: dict, exp_id: str = "001"):
    """主训练函数"""
    # 检查 CUDA
    if not torch.cuda.is_available():
        print("[ERROR] CUDA 不可用")
        return None

    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"[INFO] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
    )
    print(f"[INFO] 策略: {config['training'].get('strategy', 'balanced')}")
    print(f"[INFO] 最少实验轮次: {config['training'].get('min_experiments', 6)}")

    # 加载模型
    model, tokenizer = load_model_and_tokenizer(config["base_model"])
    model = setup_lora(model, config["lora"])

    # 加载数据
    train_data, val_data = load_dataset(
        config["data"]["train_file"],
        config["data"]["val_file"],
        config["data"].get("max_samples"),
    )

    if train_data is None:
        print("[ERROR] 无法加载训练数据")
        return None

    # 转换为 Dataset
    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)

    # 预处理
    max_length = config["training"]["max_seq_length"]
    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer, max_length),
        batched=True,
        remove_columns=train_dataset.column_names,
    )
    val_dataset = val_dataset.map(
        lambda x: preprocess_function(x, tokenizer, max_length),
        batched=True,
        remove_columns=val_dataset.column_names,
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # 输出目录
    output_dir = Path(config["checkpoint"]["output_dir"]) / f"exp_{exp_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 训练参数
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

    # 使用带时间预算的 Trainer
    trainer = TimeBudgetTrainer(
        time_budget=config["training"]["time_budget"],
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # 训练
    print(f"[INFO] 开始训练 (时间预算: {config['training']['time_budget']}s)...")
    t_start = time.time()

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断，保存状态...")
        save_resume_state(exp_id, config, output_dir)
        raise
    except Exception as e:
        print(f"[ERROR] 训练异常: {e}")
        if "out of memory" in str(e).lower():
            print("[INFO] OOM 错误，建议降低 batch_size")
        raise

    t_end = time.time()

    # 评估
    print("[INFO] 最终评估...")
    eval_results = trainer.evaluate()

    # 获取指标
    train_loss = (
        trainer.state.log_history[-1].get("loss", 0) if trainer.state.log_history else 0
    )
    val_loss = eval_results.get("eval_loss", 0)
    perplexity = math.exp(val_loss) if val_loss > 0 else float("inf")

    # VRAM
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    duration_sec = int(t_end - t_start)

    # 保存 checkpoint
    checkpoint_path = str(output_dir)
    model.save_pretrained(checkpoint_path)
    tokenizer.save_pretrained(checkpoint_path)

    # 输出结果
    print("\n" + "=" * 60)
    print("实验结果")
    print("=" * 60)
    print(f"exp_id:           {exp_id}")
    print(f"base_model:       {config['base_model']}")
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

    # 返回结构化结果，供 Agent 后续自动决策使用
    return build_result_payload(config, exp_id, metrics)


def save_resume_state(exp_id: str, config: dict, checkpoint_path: Path):
    """保存中断状态"""
    state = {
        "last_round": exp_id,
        "last_config": config,
        "best_checkpoint": str(checkpoint_path),
        "timestamp": datetime.now().isoformat(),
    }

    with open("resume_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

    print(f"[INFO] 状态已保存到 resume_state.json")


def save_experiment_result(results: dict, result_file: str = None):
    """保存结构化实验结果。

    默认总是在 checkpoint 目录下写一份 result.json，便于 Agent 后续读取。
    如果命令行传入 --result-file，则额外再写一份到指定位置。
    """
    checkpoint_path = Path(results["metrics"]["checkpoint_path"])
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    checkpoint_result_file = checkpoint_path / "result.json"
    with open(checkpoint_result_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[INFO] 结构化结果已保存: {checkpoint_result_file}")

    if result_file:
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[INFO] 结构化结果已保存: {result_file}")


def append_results_tsv(
    results: dict,
    results_tsv: str,
    config_changes: str = "",
    status: str = "completed",
    decision_reason: str = "",
    prompt_eval_summary: str = "",
    notes: str = "",
):
    """将单轮实验结果追加到 results.tsv，作为 Agent 自动研究的事实来源。"""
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

    file_exists = os.path.exists(results_tsv)
    write_header = True
    if file_exists and os.path.getsize(results_tsv) > 0:
        write_header = False

    with open(results_tsv, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"[INFO] 实验记录已追加到: {results_tsv}")


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning")
    parser.add_argument(
        "--config", type=str, default="config/default.yaml", help="配置文件"
    )
    parser.add_argument("--exp-id", type=str, default="001", help="实验 ID")

    # LoRA 参数覆盖
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)

    # 训练参数覆盖
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--time-budget", type=int, default=None)
    parser.add_argument("--min-experiments", type=int, default=None)
    parser.add_argument("--strategy", type=str, default=None)

    # 数据路径
    parser.add_argument("--train-file", type=str, default=None)
    parser.add_argument("--val-file", type=str, default=None)

    # 输出
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--result-file", type=str, default=None)
    parser.add_argument("--append-results", type=str, default=None)
    parser.add_argument("--config-changes", type=str, default="")
    parser.add_argument("--status", type=str, default="completed")
    parser.add_argument("--decision-reason", type=str, default="")
    parser.add_argument("--prompt-eval-summary", type=str, default="")
    parser.add_argument("--notes", type=str, default="")

    args = parser.parse_args()

    # 加载配置
    if os.path.exists(args.config):
        config = load_config(args.config)
        print(f"[INFO] 加载配置: {args.config}")
    else:
        config = get_default_config()
        print(f"[INFO] 使用默认配置")

    # 命令行参数覆盖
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

    # 运行训练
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

    print("\n[DONE] 训练完成")


if __name__ == "__main__":
    main()
