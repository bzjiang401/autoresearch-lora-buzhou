"""
preflight_check.py

Thin guardrails for the Agent-driven autoresearch loop.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

import yaml


RESOURCE_HEAVY_KEYS = {
    ("lora", "r"),
    ("lora", "target_modules"),
    ("training", "batch_size"),
    ("training", "max_seq_length"),
    ("training", "gradient_checkpointing"),
}

REQUIRED_DIRECTIONS = {"lora_alpha", "learning_rate", "lora_r", "target_modules", "dropout"}


def load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def read_results(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def file_exists(path: str | None) -> bool:
    return bool(path) and os.path.exists(path)


def get_nested(config: dict[str, Any], section: str, key: str) -> Any:
    return (config.get(section) or {}).get(key)


def infer_domain(config: dict[str, Any]) -> str:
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


def changed_keys(current: dict[str, Any], reference: dict[str, Any]) -> list[tuple[str, str]]:
    tracked = [
        ("lora", "r"),
        ("lora", "alpha"),
        ("lora", "dropout"),
        ("lora", "target_modules"),
        ("training", "learning_rate"),
        ("training", "batch_size"),
        ("training", "gradient_accumulation_steps"),
        ("training", "max_seq_length"),
        ("training", "gradient_checkpointing"),
        ("training", "time_budget"),
    ]
    changes: list[tuple[str, str]] = []
    for section, key in tracked:
        if get_nested(current, section, key) != get_nested(reference, section, key):
            changes.append((section, key))
    return changes


def has_confirmed_baseline(results: list[dict[str, str]]) -> bool:
    return any(
        "baseline" in (row.get("config_changes") or "").lower()
        and (row.get("status") or "").lower() == "confirmed"
        for row in results
    )


def has_pending_confirm(results: list[dict[str, str]]) -> bool:
    return any((row.get("status") or "").lower() == "pending_confirm" for row in reversed(results))


def classify_direction(text: str) -> str | None:
    lowered = text.lower()
    if "lora_alpha" in lowered or "alpha" in lowered:
        return "lora_alpha"
    if "learning_rate" in lowered or "lr=" in lowered or "lr " in lowered:
        return "learning_rate"
    if "lora_r" in lowered or "r=" in lowered:
        return "lora_r"
    if "target_modules" in lowered:
        return "target_modules"
    if "dropout" in lowered:
        return "dropout"
    return None


def explored_or_skipped_directions(results: list[dict[str, str]], best_config_text: str) -> set[str]:
    covered: set[str] = set()
    for row in results:
        for source in (
            row.get("config_changes") or "",
            row.get("decision_reason") or "",
            row.get("notes") or "",
        ):
            direction = classify_direction(source)
            if direction:
                covered.add(direction)

    lowered_best = best_config_text.lower()
    for direction in REQUIRED_DIRECTIONS:
        if direction in lowered_best:
            covered.add(direction)
    return covered


def has_prompt_eval(results: list[dict[str, str]]) -> bool:
    return any((row.get("prompt_eval_summary") or "").strip() for row in results)


def prompt_eval_matches_domain(results: list[dict[str, str]], domain: str) -> bool:
    summaries = " | ".join((row.get("prompt_eval_summary") or "") for row in results).lower()
    if not summaries.strip():
        return False
    if domain == "medical":
        return "med_" in summaries
    if domain == "tech":
        return "tech_" in summaries
    return any(token in summaries for token in ("general_", "sanity_", "custom"))


def best_config_has_next_steps(path: Path) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8", errors="ignore").lower()
    return any(marker in text for marker in ("下一步", "建议", "follow-up", "next step", "next steps"))


def read_best_config_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def find_existing_smoke_logs(config_path: str) -> list[Path]:
    config_dir = Path(config_path).resolve().parent
    project_root = config_dir.parent
    candidates = [project_root / "logs", Path.cwd() / "logs"]
    found: list[Path] = []
    for folder in candidates:
        if folder.exists():
            for pattern in ("smoke_test*.txt", "smoke_test*.md", "smoke_test*.json"):
                found.extend(folder.glob(pattern))
    return found


def check_session_startup(config: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    session = config.get("session") or {}
    if not session.get("goal"):
        issues.append("session.goal 为空，未记录用户训练目的")
    if not session.get("goal_confirmed"):
        issues.append("用户训练目的未确认")
    if not session.get("model_confirmed"):
        issues.append("基础模型未由用户确认")
    if not session.get("data_confirmed"):
        issues.append("数据来源或数据集未由用户确认")
    if not session.get("smoke_test_confirmed"):
        issues.append("Smoke Test 结论未由用户确认")
    if not session.get("startup_complete"):
        issues.append("Part 1-5 未标记完成，不能进入自动训练")
    return issues


def check_pretrain_stage(config: dict[str, Any], config_path: str) -> list[str]:
    issues = check_session_startup(config)

    model_name = config.get("base_model")
    train_file = (config.get("data") or {}).get("train_file")
    val_file = (config.get("data") or {}).get("val_file")
    dataset_name = (config.get("data") or {}).get("dataset_name")
    data_source = (config.get("data") or {}).get("source")

    if not model_name:
        issues.append("未指定 base_model")
    if not file_exists(train_file):
        issues.append(f"训练数据不存在: {train_file}")
    if val_file and not file_exists(val_file):
        issues.append(f"验证数据不存在: {val_file}")
    if not data_source:
        issues.append("data.source 为空，未记录数据来源")
    if data_source != "local" and not dataset_name:
        issues.append("未记录数据集名称或推荐数据集来源")

    smoke_logs = find_existing_smoke_logs(config_path)
    if not smoke_logs:
        issues.append("未找到 Smoke Test 记录")

    return issues


def check_round_stage(config: dict[str, Any], results_path: str) -> list[str]:
    issues: list[str] = []
    results = read_results(results_path)
    if not results:
        issues.append("results.tsv 不存在或为空，无法追踪实验状态")
        return issues

    if not has_confirmed_baseline(results):
        issues.append("尚无 confirmed baseline，不能进入探索阶段")

    if has_pending_confirm(results):
        issues.append("存在 pending_confirm 实验，应先执行 confirm run")

    best_config_path = Path("config/best.yaml")
    if best_config_path.exists():
        try:
            baseline = load_yaml(str(best_config_path))
            changed = changed_keys(config, baseline)
            if len(changed) > 1:
                rendered = ", ".join(f"{section}.{key}" for section, key in changed)
                issues.append(f"当前配置相对 best.yaml 同时改动多个参数: {rendered}")
            if any(item in RESOURCE_HEAVY_KEYS for item in changed):
                if not (config.get("training") or {}).get("require_mini_smoke_test"):
                    issues.append("本轮包含资源敏感参数改动，但 require_mini_smoke_test 未设为 true")
        except Exception as exc:  # pragma: no cover
            issues.append(f"读取 config/best.yaml 失败: {exc}")

    return issues


def check_closeout_stage(config: dict[str, Any], results_path: str) -> list[str]:
    issues: list[str] = []
    results = read_results(results_path)
    if not results:
        issues.append("results.tsv 不存在或为空，不能进入收尾")
        return issues

    min_experiments = int((config.get("training") or {}).get("min_experiments") or 0)
    if len(results) < min_experiments:
        issues.append(f"当前仅记录 {len(results)} 轮实验，少于 min_experiments={min_experiments}")

    if has_pending_confirm(results):
        issues.append("仍存在 pending_confirm，不能直接收尾")

    if not has_prompt_eval(results):
        issues.append("results.tsv 中缺少 prompt_eval_summary，说明定性评估未真正沉淀")

    domain = infer_domain(config)
    if not prompt_eval_matches_domain(results, domain):
        issues.append(f"定性评估与当前训练领域不匹配，当前领域应为: {domain}")

    best_config_path = Path(results_path).resolve().parent / "BEST_CONFIG.md"
    best_config_text = read_best_config_text(best_config_path)
    covered = explored_or_skipped_directions(results, best_config_text)
    missing = sorted(REQUIRED_DIRECTIONS - covered)
    if missing:
        issues.append(f"以下搜索方向既未探索，也未明确记录跳过原因: {', '.join(missing)}")

    if not best_config_path.exists():
        issues.append("缺少 BEST_CONFIG.md，无法沉淀当前 best 的研究结论")
    elif not best_config_has_next_steps(best_config_path):
        issues.append("BEST_CONFIG.md 缺少下一步建议，研究沉淀不完整")

    return issues


def print_result(stage: str, issues: list[str]) -> int:
    print("\n" + "=" * 60)
    print(f"PREFLIGHT CHECK - {stage}")
    print("=" * 60)
    if not issues:
        print("[OK] 检查通过，可以继续")
        print("=" * 60)
        return 0

    print("[FAIL] 检查未通过")
    for issue in issues:
        print(f" - {issue}")
    print("=" * 60)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight check for autoresearch loop")
    parser.add_argument("--config", default="config/user_session.yaml", help="配置文件路径")
    parser.add_argument(
        "--stage",
        choices=["pretrain", "round", "closeout"],
        required=True,
        help="pretrain=进入训练前, round=每轮探索前, closeout=准备结束本次 session 前",
    )
    parser.add_argument("--results", default="results.tsv", help="results.tsv 路径")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"[FAIL] 配置文件不存在: {args.config}")
        return 1

    config = load_yaml(args.config)
    if args.stage == "pretrain":
        issues = check_pretrain_stage(config, args.config)
    elif args.stage == "round":
        issues = check_round_stage(config, args.results)
    else:
        issues = check_closeout_stage(config, args.results)
    return print_result(args.stage, issues)


if __name__ == "__main__":
    sys.exit(main())
