"""
download_data.py - 数据下载脚本

从 HuggingFace 下载数据集或处理本地数据。

Usage:
    # HuggingFace 数据集
    uv run download_data.py --dataset HuggingFaceH4/no_robots

    # 本地数据
    uv run download_data.py --local /path/to/train.json --output data/processed/
"""

import os
import sys
import json
import argparse
import random
from pathlib import Path


def download_hf_dataset(dataset_name: str, output_dir: str, max_samples: int = None):
    """从 HuggingFace 下载数据集"""
    print(f"正在下载数据集: {dataset_name}")
    print("-" * 50)

    try:
        from datasets import load_dataset

        # 下载数据集
        print("[1/3] 下载数据集...")
        dataset = load_dataset(dataset_name, trust_remote_code=True)
        print(f"      [OK] 数据集下载完成")

        # 获取训练数据
        print("[2/3] 处理数据...")
        if "train" in dataset:
            train_data = dataset["train"]
        else:
            # 取第一个 split
            first_split = list(dataset.keys())[0]
            train_data = dataset[first_split]

        # 转换格式
        processed_data = []
        for item in train_data:
            # 尝试识别 instruction/input/output 字段
            instruction = (
                item.get("instruction")
                or item.get("prompt")
                or item.get("question")
                or item.get("input", "")
            )
            output = (
                item.get("output")
                or item.get("response")
                or item.get("answer")
                or item.get("target", "")
            )
            input_text = item.get("input", "")

            if instruction and output:
                processed_data.append(
                    {
                        "instruction": str(instruction),
                        "input": str(input_text) if input_text else "",
                        "output": str(output),
                    }
                )

        # 限制样本数
        if max_samples and len(processed_data) > max_samples:
            processed_data = random.sample(processed_data, max_samples)

        print(f"      处理后样本数: {len(processed_data)}")

        # 划分训练集和验证集
        print("[3/3] 保存数据...")
        split_idx = int(len(processed_data) * 0.9)
        train_data = processed_data[:split_idx]
        val_data = processed_data[split_idx:]

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 保存
        train_path = os.path.join(output_dir, "train.json")
        val_path = os.path.join(output_dir, "val.json")

        with open(train_path, "w", encoding="utf-8") as f:
            json.dump(train_data, f, ensure_ascii=False, indent=2)

        with open(val_path, "w", encoding="utf-8") as f:
            json.dump(val_data, f, ensure_ascii=False, indent=2)

        print(f"      [OK] 数据保存完成")
        print()
        print("=" * 50)
        print("数据下载成功")
        print("=" * 50)
        print(f"数据集: {dataset_name}")
        print(f"训练样本: {len(train_data)}")
        print(f"验证样本: {len(val_data)}")
        print(f"保存位置: {output_dir}")
        print("=" * 50)

        return True

    except Exception as e:
        print(f"[FAIL] 下载失败: {e}")
        print()
        print("可能的原因:")
        print("  1. 网络连接问题")
        print("  2. 数据集 ID 不正确")
        print("  3. 数据集格式不支持")
        print()
        print("解决方法:")
        print("  - 检查网络连接")
        print("  - 确认数据集 ID: https://huggingface.co/datasets")
        print("  - 使用镜像: export HF_ENDPOINT=https://hf-mirror.com")

        return False


def process_local_data(input_path: str, output_dir: str):
    """处理本地数据"""
    print(f"正在处理本地数据: {input_path}")
    print("-" * 50)

    try:
        # 读取数据
        print("[1/3] 读取数据...")

        if input_path.endswith(".json"):
            with open(input_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif input_path.endswith(".jsonl"):
            data = []
            with open(input_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
        else:
            raise ValueError(f"不支持的文件格式: {input_path}")

        print(f"      原始样本数: {len(data)}")

        # 验证格式
        print("[2/3] 验证数据格式...")
        processed_data = []

        for item in data:
            # 尝试识别字段
            instruction = (
                item.get("instruction")
                or item.get("prompt")
                or item.get("question")
                or item.get("input", "")
            )
            output = (
                item.get("output")
                or item.get("response")
                or item.get("answer")
                or item.get("target", "")
            )
            input_text = item.get("input", "")

            if instruction and output:
                processed_data.append(
                    {
                        "instruction": str(instruction),
                        "input": str(input_text) if input_text else "",
                        "output": str(output),
                    }
                )

        print(f"      有效样本数: {len(processed_data)}")

        if len(processed_data) == 0:
            raise ValueError("没有有效样本，请检查数据格式")

        # 划分和保存
        print("[3/3] 保存数据...")
        split_idx = int(len(processed_data) * 0.9)
        train_data = processed_data[:split_idx]
        val_data = processed_data[split_idx:]

        os.makedirs(output_dir, exist_ok=True)

        train_path = os.path.join(output_dir, "train.json")
        val_path = os.path.join(output_dir, "val.json")

        with open(train_path, "w", encoding="utf-8") as f:
            json.dump(train_data, f, ensure_ascii=False, indent=2)

        with open(val_path, "w", encoding="utf-8") as f:
            json.dump(val_data, f, ensure_ascii=False, indent=2)

        print(f"      [OK] 数据保存完成")
        print()
        print("=" * 50)
        print("数据处理成功")
        print("=" * 50)
        print(f"原始文件: {input_path}")
        print(f"训练样本: {len(train_data)}")
        print(f"验证样本: {len(val_data)}")
        print(f"保存位置: {output_dir}")
        print("=" * 50)

        return True

    except Exception as e:
        print(f"[FAIL] 处理失败: {e}")
        print()
        print("请检查:")
        print("  1. 文件路径是否正确")
        print("  2. 文件格式是否为 JSON 或 JSONL")
        print("  3. 数据是否包含 instruction 和 output 字段")

        return False


def main():
    parser = argparse.ArgumentParser(description="Download or process training data")
    parser.add_argument("--dataset", type=str, help="HuggingFace dataset name")
    parser.add_argument("--local", type=str, help="Local data file path")
    parser.add_argument(
        "--output", type=str, default="data/processed", help="Output directory"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None, help="Maximum samples to use"
    )

    args = parser.parse_args()

    if args.dataset:
        success = download_hf_dataset(args.dataset, args.output, args.max_samples)
    elif args.local:
        success = process_local_data(args.local, args.output)
    else:
        print("请指定 --dataset 或 --local 参数")
        print()
        print("示例:")
        print("  uv run download_data.py --dataset HuggingFaceH4/no_robots")
        print("  uv run download_data.py --local /path/to/train.json")
        return 1

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
