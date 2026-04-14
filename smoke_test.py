"""
smoke_test.py - Lightweight training viability check

The smoke test is stricter than a plain model-load check:

1. model must load without offloading via device_map="auto"
2. sample data must be readable
3. at least a couple of training steps must run successfully
4. VRAM usage must be classified as safe / warning / danger

Usage:
    uv run smoke_test.py --model Qwen/Qwen2.5-1.5B --data data/processed/train.json
    uv run smoke_test.py --model Qwen/Qwen2.5-7B --data data/processed/train.json --load-in-4bit
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def load_sample_data(data_path: str, num_samples: int = 10):
    print(f"[2/4] Loading sample data: {data_path}")

    try:
        if not os.path.exists(data_path):
            print("[WARN] Data file not found, using dummy samples for smoke test")
            data = [
                {
                    "instruction": f"Test instruction {index}",
                    "input": "",
                    "output": f"Test output {index}.",
                }
                for index in range(num_samples)
            ]
        else:
            with open(data_path, "r", encoding="utf-8") as file:
                data = json.load(file)

        data = data[:num_samples]
        for index, item in enumerate(data):
            if "instruction" not in item or "output" not in item:
                return {
                    "success": False,
                    "error": f"missing required fields in sample {index}",
                }

        formatted = []
        for item in data:
            if item.get("input"):
                text = (
                    f"### Instruction:\n{item['instruction']}\n\n"
                    f"### Input:\n{item['input']}\n\n"
                    f"### Response:\n{item['output']}"
                )
            else:
                text = (
                    f"### Instruction:\n{item['instruction']}\n\n"
                    f"### Response:\n{item['output']}"
                )
            formatted.append(text)

        print(f"      Loaded {len(formatted)} samples")
        print("      [OK] Data format looks valid")
        return {"success": True, "data": formatted}
    except Exception as error:
        print(f"      [FAIL] Failed to load data: {error}")
        return {"success": False, "error": str(error)}


def load_model(model_name: str, load_in_4bit: bool = False):
    print(f"[1/4] Loading model: {model_name}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            return {"success": False, "error": "CUDA is not available"}

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="cuda:0",
                trust_remote_code=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16,
                device_map="cuda:0",
                trust_remote_code=True,
            )

        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        usage_percent = (peak_gb / total_gb) * 100

        print("      Model load succeeded")
        print(f"      Peak VRAM after load: {peak_gb:.2f} GB ({usage_percent:.1f}% VRAM)")

        return {
            "success": True,
            "model": model,
            "tokenizer": tokenizer,
            "mem_peak_gb": peak_gb,
            "vram_usage_percent": usage_percent,
            "load_in_4bit": load_in_4bit,
        }
    except Exception as error:
        print(f"      [FAIL] Model load failed: {error}")
        return {"success": False, "error": str(error)}


def run_training_probe(model, tokenizer, texts, max_steps: int = 2):
    print(f"[3/4] Running {max_steps} training steps")

    try:
        import torch
        from datasets import Dataset
        from peft import (
            LoraConfig,
            TaskType,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
        from transformers import Trainer, TrainingArguments

        torch.cuda.reset_peak_memory_stats()

        is_quantized = getattr(model, "is_loaded_in_4bit", False)
        if is_quantized:
            model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        model = get_peft_model(model, lora_config)

        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=256,
            padding="max_length",
            return_tensors=None,
        )
        tokenized["labels"] = [ids.copy() for ids in tokenized["input_ids"]]
        dataset = Dataset.from_dict(tokenized)

        output_dir = Path("./tmp_smoke_test")
        if output_dir.exists():
            shutil.rmtree(output_dir)

        args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=1,
            max_steps=max_steps,
            per_device_train_batch_size=1,
            learning_rate=1e-4,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            disable_tqdm=True,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
        )

        trainer = Trainer(model=model, args=args, train_dataset=dataset)
        trainer.train()

        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        usage_percent = (peak_gb / total_gb) * 100

        print(
            f"      Training probe succeeded, peak VRAM: "
            f"{peak_gb:.2f} GB ({usage_percent:.1f}% VRAM)"
        )

        if output_dir.exists():
            shutil.rmtree(output_dir)

        return {
            "success": True,
            "mem_peak_gb": peak_gb,
            "vram_usage_percent": usage_percent,
        }
    except Exception as error:
        print(f"      [FAIL] Training probe failed: {error}")
        if Path("./tmp_smoke_test").exists():
            shutil.rmtree("./tmp_smoke_test")
        return {"success": False, "error": str(error)}


def classify_result(model_result: dict, data_result: dict, train_result: dict):
    print("[4/4] Generating smoke test conclusion\n")

    if not model_result.get("success"):
        return "danger", f"Model load failed: {model_result.get('error', 'unknown error')}"

    if not data_result.get("success"):
        return "danger", f"Data load failed: {data_result.get('error', 'unknown error')}"

    if not train_result.get("success"):
        error = train_result.get("error", "")
        lower_error = error.lower()
        if "out of memory" in lower_error or "oom" in lower_error:
            return "danger", "Training probe hit OOM. Reduce model size or batch size."
        if "meta" in lower_error and "cuda" in lower_error:
            return (
                "danger",
                "Training probe hit a device mismatch. This usually means the model "
                "was not kept on a real CUDA device during training.",
            )
        return "danger", f"Training probe failed: {error}"

    vram_percent = train_result.get("vram_usage_percent", 0.0)
    if vram_percent > 80:
        return (
            "danger",
            f"Peak VRAM {vram_percent:.1f}% is above the safe threshold. "
            "Use a smaller model or more conservative settings.",
        )
    if vram_percent > 60:
        return (
            "warning",
            f"Peak VRAM {vram_percent:.1f}% is trainable but risky. "
            "Keep gradient checkpointing on and watch batch size.",
        )
    return (
        "safe",
        f"Peak VRAM {vram_percent:.1f}% is within a comfortable range for a first run.",
    )


def main():
    parser = argparse.ArgumentParser(description="Smoke test for LoRA / Q-LoRA training")
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument(
        "--data", type=str, default="data/processed/train.json", help="Training data path"
    )
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("Smoke Test")
    print("=" * 50 + "\n")

    model_result = load_model(args.model, load_in_4bit=args.load_in_4bit)
    if not model_result.get("success"):
        print("\n[FAIL] Smoke test failed during model load")
        return 1

    data_result = load_sample_data(args.data, args.num_samples)
    if not data_result.get("success"):
        print("\n[FAIL] Smoke test failed during data validation")
        return 1

    train_result = run_training_probe(
        model_result["model"],
        model_result["tokenizer"],
        data_result["data"],
        args.max_steps,
    )

    status, message = classify_result(model_result, data_result, train_result)

    print()
    print("=" * 50)
    print("Smoke Test Result")
    print("=" * 50)
    print(f"status:  {status.upper()}")
    print(f"message: {message}")
    print("=" * 50)

    return 0 if status in {"safe", "warning"} else 1


if __name__ == "__main__":
    sys.exit(main())
