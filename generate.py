"""
generate.py - 定性评估脚本

使用训练后的模型进行定性评估。

Usage:
    uv run generate.py --checkpoint checkpoints/best
    uv run generate.py --checkpoint checkpoints/best --prompts all
    uv run generate.py --checkpoint checkpoints/best --prompts all --result-file checkpoints/best/generate_result.json
"""

import os
import sys
import json
import argparse
from pathlib import Path


# 固定评估 prompts
EVAL_PROMPTS = [
    ("sanity_continue", "Hello, my name is"),
    ("general_intro", "请简单介绍一下你自己。"),
    ("task_explain", "请解释一下什么是机器学习。"),
    (
        "code_comment",
        "给以下 Python 函数添加详细注释：\n\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
    ),
    (
        "api_doc",
        "Write a brief API documentation for a user authentication endpoint. Include: endpoint URL, HTTP method, request parameters, and response format.",
    ),
]


def build_generate_payload(
    checkpoint_path: str, prompt_mode: str, evaluations: list[dict]
) -> dict:
    """构建结构化定性评估结果，供 Agent 后续读取。"""
    return {
        "schema_version": "1.0",
        "checkpoint_path": checkpoint_path,
        "prompt_mode": prompt_mode,
        "evaluations": evaluations,
        "prompt_eval_summary": build_prompt_eval_summary(evaluations),
    }


def build_prompt_eval_summary(evaluations: list[dict]) -> str:
    """构建简短摘要，写入 results.tsv 时使用。"""
    parts = []
    for item in evaluations:
        response = item["response"].replace("\n", " ").strip()
        short_response = response[:60] + ("..." if len(response) > 60 else "")
        parts.append(f"{item['prompt_name']}: {short_response}")
    return " | ".join(parts)


def save_generate_result(payload: dict, result_file: str = None):
    """保存结构化生成结果。默认写入 checkpoint 目录。"""
    checkpoint_dir = Path(payload["checkpoint_path"])
    default_file = checkpoint_dir / "generate_result.json"

    with open(default_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[INFO] 结构化生成结果已保存: {default_file}")

    if result_file:
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[INFO] 结构化生成结果已保存: {result_file}")


def load_model(checkpoint_path: str):
    """加载模型"""
    print(f"正在加载模型: {checkpoint_path}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        # 加载 tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint_path, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # 检查是否是 LoRA checkpoint
        adapter_config = os.path.join(checkpoint_path, "adapter_config.json")

        if os.path.exists(adapter_config):
            # LoRA checkpoint - 需要加载 base model
            with open(adapter_config, "r") as f:
                config = json.load(f)

            base_model = config.get("base_model_name_or_path", "Qwen/Qwen2.5-0.5B")
            print(f"  检测到 LoRA checkpoint，base model: {base_model}")

            # 加载 base model
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )

            # 加载 LoRA adapter
            model = PeftModel.from_pretrained(model, checkpoint_path)
        else:
            # 完整模型
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint_path,
                torch_dtype=torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )

        model.eval()
        print("  [OK] 模型加载完成")

        return model, tokenizer

    except Exception as e:
        print(f"  [FAIL] 模型加载失败: {e}")
        return None, None


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 256):
    """生成响应"""
    try:
        import torch

        # 格式化 prompt
        formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"

        # Tokenize
        inputs = tokenizer(
            formatted_prompt, return_tensors="pt", truncation=True, max_length=512
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # 生成
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # 解码
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # 提取响应部分
        if "### Response:" in response:
            response = response.split("### Response:")[-1].strip()

        return response

    except Exception as e:
        return f"[生成失败: {e}]"


def evaluate_prompt(model, tokenizer, prompt_name: str, prompt: str):
    """评估单个 prompt"""
    print(f"\n--- Prompt: {prompt_name} ---")
    print(f"输入: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")
    print()

    response = generate_response(model, tokenizer, prompt)

    print(f"输出: {response}")
    print()

    return {
        "prompt_name": prompt_name,
        "prompt": prompt,
        "response": response,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate with fine-tuned model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    parser.add_argument(
        "--prompts", type=str, default="all", help="Prompts to use (all, sanity, task)"
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=256, help="Max new tokens"
    )
    parser.add_argument("--custom", type=str, help="Custom prompt to test")
    parser.add_argument(
        "--result-file", type=str, default=None, help="Optional JSON result file"
    )

    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("定性评估")
    print("=" * 50 + "\n")

    # 加载模型
    model, tokenizer = load_model(args.checkpoint)
    if model is None:
        return 1

    # 自定义 prompt
    if args.custom:
        evaluations = [evaluate_prompt(model, tokenizer, "custom", args.custom)]
        payload = build_generate_payload(args.checkpoint, "custom", evaluations)
        save_generate_result(payload, args.result_file)
        print(f"[INFO] prompt_eval_summary: {payload['prompt_eval_summary']}")
        return 0

    # 选择 prompts
    if args.prompts == "all":
        prompts_to_eval = EVAL_PROMPTS
    elif args.prompts == "sanity":
        prompts_to_eval = EVAL_PROMPTS[:1]
    elif args.prompts == "task":
        prompts_to_eval = EVAL_PROMPTS[2:]
    else:
        prompts_to_eval = EVAL_PROMPTS

    # 评估
    evaluations = []
    for prompt_name, prompt in prompts_to_eval:
        evaluations.append(evaluate_prompt(model, tokenizer, prompt_name, prompt))

    payload = build_generate_payload(args.checkpoint, args.prompts, evaluations)
    save_generate_result(payload, args.result_file)
    print(f"[INFO] prompt_eval_summary: {payload['prompt_eval_summary']}")

    print("=" * 50)
    print("评估完成")
    print("=" * 50)

    return 0


if __name__ == "__main__":
    sys.exit(main())
