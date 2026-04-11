"""
generate.py - 定性评估脚本

根据当前 session 的训练领域，使用匹配的 prompt 集对训练后的模型做定性评估。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml


PROMPT_SETS = {
    "general": [
        ("sanity_continue", "Hello, my name is"),
        ("general_intro", "请简单介绍一下你自己。"),
        ("task_explain", "请解释一下什么是机器学习。"),
        ("general_summary", "请总结一下高效学习一门新技能的三个关键步骤。"),
    ],
    "medical": [
        ("sanity_continue", "Hello, my name is"),
        ("med_symptom_basic", "问：最近总是头痛，特别是下午加重，请问可能是什么原因？"),
        ("med_chronic_disease", "问：高血压患者日常需要注意什么？饮食有什么禁忌？"),
        ("med_medication", "问：感冒发烧可以吃布洛芬吗？剂量应该怎么控制？"),
        ("med_emergency", "问：突然胸痛呼吸困难，应该怎么处理？需要立刻去医院吗？"),
        ("med_post_surgery", "问：手术后伤口红肿有分泌物，是不是感染了？需要复查吗？"),
    ],
    "tech": [
        ("sanity_continue", "Hello, my name is"),
        (
            "tech_api_doc",
            "Write API documentation for an authentication endpoint, including method, params, and response format.",
        ),
        (
            "tech_code_comment",
            "Add comments to this Python function:\n\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        ),
        ("tech_debug", "A REST API returns HTTP 500 after deployment. Give a short debugging checklist."),
        ("tech_architecture", "Explain monolithic architecture vs microservices in a concise way."),
    ],
}


def load_config(config_path: str | None) -> dict:
    if not config_path:
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def infer_domain(config: dict, explicit_domain: str) -> str:
    if explicit_domain != "auto":
        return explicit_domain

    session = config.get("session") or {}
    data = config.get("data") or {}
    haystack = " ".join(
        str(value)
        for value in (
            session.get("goal", ""),
            data.get("dataset_name", ""),
            data.get("source", ""),
            data.get("train_file", ""),
        )
    ).lower()

    if any(token in haystack for token in ("医疗", "医", "问诊", "症状", "用药", "huatuo")):
        return "medical"
    if any(
        token in haystack
        for token in ("代码", "编程", "技术", "tech", "api", "cyber", "安全", "stack-exchange")
    ):
        return "tech"
    return "general"


def select_prompts(domain: str, prompt_selector: str) -> list[tuple[str, str]]:
    prompt_set = PROMPT_SETS[domain]
    if prompt_selector == "all":
        return prompt_set
    if prompt_selector == "sanity":
        return prompt_set[:1]
    if prompt_selector == "task":
        return prompt_set[1:]

    wanted = [name.strip() for name in prompt_selector.split(",") if name.strip()]
    chosen = [item for item in prompt_set if item[0] in wanted]
    return chosen or prompt_set


def build_prompt_eval_summary(evaluations: list[dict]) -> str:
    parts = []
    for item in evaluations:
        response = item["response"].replace("\n", " ").strip()
        short_response = response[:60] + ("..." if len(response) > 60 else "")
        parts.append(f"{item['prompt_name']}: {short_response}")
    return " | ".join(parts)


def build_generate_payload(checkpoint_path: str, prompt_mode: str, domain: str, evaluations: list[dict]) -> dict:
    return {
        "schema_version": "1.1",
        "checkpoint_path": checkpoint_path,
        "prompt_mode": prompt_mode,
        "domain": domain,
        "evaluations": evaluations,
        "prompt_eval_summary": build_prompt_eval_summary(evaluations),
    }


def save_generate_result(payload: dict, result_file: str | None = None):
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
    print(f"正在加载模型: {checkpoint_path}")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        adapter_config = os.path.join(checkpoint_path, "adapter_config.json")
        if os.path.exists(adapter_config):
            with open(adapter_config, "r", encoding="utf-8") as f:
                adapter_meta = json.load(f)
            base_model = adapter_meta.get("base_model_name_or_path", "Qwen/Qwen2.5-0.5B")
            print(f"  检测到 LoRA checkpoint，base model: {base_model}")
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )
            model = PeftModel.from_pretrained(model, checkpoint_path)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint_path,
                torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )

        model.eval()
        print("  [OK] 模型加载完成")
        return model, tokenizer
    except Exception as exc:
        print(f"  [FAIL] 模型加载失败: {exc}")
        return None, None


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    try:
        import torch

        formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"
        inputs = tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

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

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "### Response:" in response:
            response = response.split("### Response:")[-1].strip()
        return response
    except Exception as exc:
        return f"[生成失败: {exc}]"


def evaluate_prompt(model, tokenizer, prompt_name: str, prompt: str, max_new_tokens: int) -> dict:
    print(f"\n--- Prompt: {prompt_name} ---")
    print(f"输入: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")
    print()

    response = generate_response(model, tokenizer, prompt, max_new_tokens=max_new_tokens)

    print(f"输出: {response}")
    print()

    return {"prompt_name": prompt_name, "prompt": prompt, "response": response}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate with fine-tuned model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--config", type=str, default=None, help="Optional session config path")
    parser.add_argument(
        "--domain",
        choices=["auto", "general", "medical", "tech"],
        default="auto",
        help="Prompt domain. Default is auto inference from config.",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default="all",
        help="Prompt selector: all, sanity, task, or comma-separated prompt names",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens")
    parser.add_argument("--custom", type=str, help="Custom prompt to test")
    parser.add_argument("--result-file", type=str, default=None, help="Optional JSON result file")
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("定性评估")
    print("=" * 50 + "\n")

    config = load_config(args.config)
    domain = infer_domain(config, args.domain)
    print(f"[INFO] 使用评估领域: {domain}")

    model, tokenizer = load_model(args.checkpoint)
    if model is None:
        return 1

    if args.custom:
        evaluations = [evaluate_prompt(model, tokenizer, "custom", args.custom, args.max_new_tokens)]
        payload = build_generate_payload(args.checkpoint, "custom", domain, evaluations)
        save_generate_result(payload, args.result_file)
        print(f"[INFO] prompt_eval_summary: {payload['prompt_eval_summary']}")
        return 0

    prompts_to_eval = select_prompts(domain, args.prompts)
    evaluations = [
        evaluate_prompt(model, tokenizer, prompt_name, prompt, args.max_new_tokens)
        for prompt_name, prompt in prompts_to_eval
    ]

    payload = build_generate_payload(args.checkpoint, args.prompts, domain, evaluations)
    save_generate_result(payload, args.result_file)
    print(f"[INFO] prompt_eval_summary: {payload['prompt_eval_summary']}")
    print("=" * 50)
    print("评估完成")
    print("=" * 50)
    return 0


if __name__ == "__main__":
    sys.exit(main())
