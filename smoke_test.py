"""
smoke_test.py - 冒烟测试脚本

在正式训练前，验证：
1. 模型能正常加载
2. 数据能正常处理
3. 显存不会爆
4. 基本训练能运行

Usage:
    uv run smoke_test.py --model Qwen/Qwen2.5-3B --data data/processed/train.json
"""

import os
import sys
import json
import argparse
from pathlib import Path


def check_model_load(model_name: str):
    """检查模型加载"""
    print(f"[1/4] 加载模型: {model_name}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # 记录加载前显存
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated() / 1024**3
        else:
            mem_before = 0

        # 加载 tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

        # 记录加载后显存
        if torch.cuda.is_available():
            mem_after = torch.cuda.memory_allocated() / 1024**3
            mem_peak = torch.cuda.max_memory_allocated() / 1024**3
        else:
            mem_after = 0
            mem_peak = 0

        # 获取总显存
        if torch.cuda.is_available():
            total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            vram_usage_percent = (mem_peak / total_vram) * 100
        else:
            total_vram = 0
            vram_usage_percent = 0

        print(f"      模型加载成功")
        print(f"      显存占用: {mem_peak:.2f} GB ({vram_usage_percent:.1f}% VRAM)")

        # 判断是否安全
        is_safe = vram_usage_percent < 60

        return {
            "success": True,
            "mem_peak_gb": mem_peak,
            "vram_usage_percent": vram_usage_percent,
            "is_safe": is_safe,
            "model": model,
            "tokenizer": tokenizer,
        }

    except Exception as e:
        print(f"      [FAIL] 模型加载失败: {e}")
        return {
            "success": False,
            "error": str(e),
        }


def check_data_load(data_path: str, tokenizer, num_samples: int = 10):
    """检查数据加载"""
    print(f"[2/4] 加载数据样本: {data_path}")

    try:
        if not os.path.exists(data_path):
            print(f"      [WARN] 数据文件不存在: {data_path}")
            # 创建 dummy 数据
            print(f"      创建 dummy 数据进行测试...")
            data = []
            for i in range(num_samples):
                data.append(
                    {
                        "instruction": f"Test instruction {i}",
                        "input": "",
                        "output": f"Test output {i}. This is a sample response for testing.",
                    }
                )
        else:
            with open(data_path, "r", encoding="utf-8") as f:
                data = json.load(f)

        # 取前 num_samples 条
        data = data[:num_samples]

        print(f"      数据加载成功，共 {len(data)} 条样本")

        # 验证格式
        for i, item in enumerate(data):
            if "instruction" not in item or "output" not in item:
                print(f"      [FAIL] 数据格式错误，第 {i} 条缺少必要字段")
                return {"success": False, "error": "数据格式错误"}

        # 处理数据
        processed = []
        for item in data:
            if item.get("input"):
                text = f"### Instruction:\n{item['instruction']}\n\n### Input:\n{item['input']}\n\n### Response:\n{item['output']}"
            else:
                text = f"### Instruction:\n{item['instruction']}\n\n### Response:\n{item['output']}"
            processed.append(text)

        print(f"      [OK] 数据格式验证通过")

        return {
            "success": True,
            "num_samples": len(data),
            "data": processed,
        }

    except Exception as e:
        print(f"      [FAIL] 数据加载失败: {e}")
        return {
            "success": False,
            "error": str(e),
        }


def check_training_step(model, tokenizer, data, max_steps: int = 2):
    """检查训练步骤"""
    print(f"[3/4] 运行 {max_steps} 步训练")

    try:
        import torch
        from transformers import TrainingArguments, Trainer
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, TaskType

        # 记录训练前显存
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # 设置 LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )

        model = get_peft_model(model, lora_config)

        # Tokenize 数据
        def tokenize_fn(texts):
            result = tokenizer(
                texts,
                truncation=True,
                max_length=256,
                padding="max_length",
                return_tensors=None,
            )
            # For CausalLM, labels = input_ids (model will shift internally)
            result["labels"] = result["input_ids"].copy()
            return result

        tokenized = tokenize_fn(data)
        dataset = Dataset.from_dict(tokenized)

        # 最小训练参数
        training_args = TrainingArguments(
            output_dir="./tmp_smoke_test",
            num_train_epochs=1,
            max_steps=max_steps,
            per_device_train_batch_size=1,
            learning_rate=1e-4,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
        )

        # 训练
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
        )

        trainer.train()

        # 记录训练后显存
        if torch.cuda.is_available():
            mem_peak = torch.cuda.max_memory_allocated() / 1024**3
            total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            vram_usage_percent = (mem_peak / total_vram) * 100
        else:
            mem_peak = 0
            vram_usage_percent = 0

        print(
            f"      训练完成，显存峰值: {mem_peak:.2f} GB ({vram_usage_percent:.1f}% VRAM)"
        )

        # 清理临时文件
        import shutil

        if os.path.exists("./tmp_smoke_test"):
            shutil.rmtree("./tmp_smoke_test")

        # 判断是否安全
        is_safe = vram_usage_percent < 80
        is_very_safe = vram_usage_percent < 60

        return {
            "success": True,
            "mem_peak_gb": mem_peak,
            "vram_usage_percent": vram_usage_percent,
            "is_safe": is_safe,
            "is_very_safe": is_very_safe,
        }

    except Exception as e:
        print(f"      [FAIL] 训练失败: {e}")
        return {
            "success": False,
            "error": str(e),
        }


def generate_conclusion(model_result, data_result, train_result):
    """生成结论"""
    print("[4/4] 生成 Smoke Test 结论")
    print()

    # 检查各项结果
    model_ok = model_result.get("success", False)
    data_ok = data_result.get("success", False)
    train_ok = train_result.get("success", False)

    if not model_ok:
        print("[FAIL] 危险：模型加载失败")
        print(f"   原因: {model_result.get('error', '未知')}")
        return "danger", "模型加载失败，请检查模型 ID 或网络连接"

    if not data_ok:
        print("[FAIL] 危险：数据加载失败")
        print(f"   原因: {data_result.get('error', '未知')}")
        return "danger", "数据加载失败，请检查数据格式"

    if not train_ok:
        print("[FAIL] 危险：训练失败")
        print(f"   原因: {train_result.get('error', '未知')}")

        # 判断是否 OOM
        error = train_result.get("error", "")
        if "out of memory" in error.lower() or "oom" in error.lower():
            return "danger", "OOM（显存不足），请降低 batch_size 或换更小模型"
        elif "nan" in error.lower():
            return "danger", "NaN Loss，请降低学习率"
        else:
            return "danger", f"训练失败: {error}"

    # 检查显存
    vram_percent = train_result.get("vram_usage_percent", 0)

    if vram_percent > 80:
        print(f"[WARN] 有风险：显存峰值 {vram_percent:.1f}% > 80%")
        print("   建议：降低 batch_size 或启用 gradient checkpointing")
        return "warning", f"显存峰值 {vram_percent:.1f}%，建议调整参数"

    elif vram_percent > 60:
        print(f"[WARN] 有风险：显存峰值 {vram_percent:.1f}%")
        print("   建议：可以考虑启用 gradient checkpointing 以增加安全边际")
        return "warning", f"显存峰值 {vram_percent:.1f}%，可以开始训练但建议关注显存"

    else:
        print(f"[OK] 安全：显存峰值 {vram_percent:.1f}%")
        print("   预估自动训练显存峰值: ~" + f"{vram_percent * 1.3:.0f}%")
        return "safe", "安全，可以开始自动训练"


def main():
    parser = argparse.ArgumentParser(description="Smoke Test for LoRA fine-tuning")
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument(
        "--data", type=str, default="data/processed/train.json", help="Data file path"
    )
    parser.add_argument(
        "--num-samples", type=int, default=10, help="Number of samples to test"
    )
    parser.add_argument(
        "--max-steps", type=int, default=2, help="Number of training steps"
    )

    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("Smoke Test 检测")
    print("=" * 50 + "\n")

    # 1. 检查模型加载
    model_result = check_model_load(args.model)
    if not model_result["success"]:
        print("\n[FAIL] Smoke Test 失败：模型加载失败")
        return 1

    # 2. 检查数据加载
    data_result = check_data_load(
        args.data, model_result["tokenizer"], args.num_samples
    )
    if not data_result["success"]:
        print("\n[FAIL] Smoke Test 失败：数据加载失败")
        return 1

    # 3. 检查训练步骤
    train_result = check_training_step(
        model_result["model"],
        model_result["tokenizer"],
        data_result["data"],
        args.max_steps,
    )

    # 4. 生成结论
    status, message = generate_conclusion(model_result, data_result, train_result)

    print()
    print("=" * 50)
    print("Smoke Test 结论")
    print("=" * 50)
    print(f"状态: {status.upper()}")
    print(f"信息: {message}")
    print("=" * 50)

    # 返回状态码
    if status == "safe":
        return 0
    elif status == "warning":
        return 0  # 警告也算通过，只是需要用户注意
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
