"""
resume.py - 恢复训练脚本

从中断位置恢复训练。

Usage:
    uv run resume.py
"""

import os
import sys
import json
from pathlib import Path


def load_resume_state():
    """加载中断状态"""
    state_path = "resume_state.json"

    if not os.path.exists(state_path):
        print("[FAIL] 未找到中断状态文件 (resume_state.json)")
        print("   这可能是因为：")
        print("   1. 训练未中断过")
        print("   2. 状态文件已被删除")
        return None

    try:
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        return state
    except Exception as e:
        print(f"[FAIL] 读取状态文件失败: {e}")
        return None


def display_resume_state(state: dict):
    """显示中断状态"""
    print("\n" + "=" * 50)
    print("中断状态")
    print("=" * 50)
    print(f"最后轮次: Round {state.get('last_round', '?')}")
    print(f"最后配置: {state.get('last_config', '?')}")
    print(f"Best checkpoint: {state.get('best_checkpoint', '?')}")
    print(f"Best val_loss: {state.get('best_val_loss', '?')}")
    print(f"结果文件: {state.get('results_file', '?')}")
    print("=" * 50 + "\n")


def resume_training(state: dict):
    """恢复训练"""
    print("正在恢复训练...")
    print("-" * 50)

    # 检查必要文件
    last_config = state.get("last_config")
    best_checkpoint = state.get("best_checkpoint")
    results_file = state.get("results_file")

    if last_config and os.path.exists(last_config):
        print(f"[OK] 找到配置文件: {last_config}")
    else:
        print(f"[WARN] 配置文件不存在: {last_config}")
        print("   将使用默认配置")
        last_config = "config/default.yaml"

    if best_checkpoint and os.path.exists(best_checkpoint):
        print(f"[OK] 找到 best checkpoint: {best_checkpoint}")
    else:
        print(f"[WARN] Best checkpoint 不存在: {best_checkpoint}")

    if results_file and os.path.exists(results_file):
        print(f"[OK] 找到结果文件: {results_file}")
    else:
        print(f"[WARN] 结果文件不存在: {results_file}")

    print()
    print("准备继续训练...")
    print()

    # 执行训练
    cmd = f"uv run finetune.py --config {last_config} --resume"
    print(f"执行: {cmd}")
    print()

    # 这里可以实际调用 finetune.py
    # 为简化，只打印命令
    print("注意: 实际恢复需要 finetune.py 支持 --resume 参数")
    print("请手动运行上述命令或等待 finetune.py 实现恢复功能")


def main():
    print("\n" + "=" * 50)
    print("恢复训练")
    print("=" * 50 + "\n")

    # 加载状态
    state = load_resume_state()
    if state is None:
        return 1

    # 显示状态
    display_resume_state(state)

    # 确认恢复
    print("是否继续训练？")
    print("  - 输入 'y' 继续")
    print("  - 输入 'n' 取消")
    print()

    try:
        choice = input("请选择 (y/n): ").strip().lower()
        if choice == "y":
            resume_training(state)
        else:
            print("已取消")
    except KeyboardInterrupt:
        print("\n已取消")

    return 0


if __name__ == "__main__":
    sys.exit(main())
