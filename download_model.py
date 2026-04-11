"""
download_model.py - 模型下载脚本

从 HuggingFace 下载模型到本地缓存。

Usage:
    uv run download_model.py --model Qwen/Qwen2.5-3B
    uv run download_model.py --model microsoft/Phi-3-mini-4k-instruct
"""

import os
import sys
import argparse


def download_model(model_name: str, cache_dir: str = None):
    """下载模型"""
    print(f"正在下载模型: {model_name}")
    print("-" * 50)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # 设置缓存目录
        if cache_dir:
            os.environ["HF_HOME"] = cache_dir

        # 下载 tokenizer
        print("[1/2] 下载 Tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        print(f"      [OK] Tokenizer 下载完成")

        # 下载模型
        print("[2/2] 下载模型权重...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        print(f"      [OK] 模型下载完成")

        # 获取模型信息
        num_params = sum(p.numel() for p in model.parameters())
        print()
        print("=" * 50)
        print("模型下载成功")
        print("=" * 50)
        print(f"模型名称: {model_name}")
        print(f"参数量: {num_params / 1e9:.2f}B")
        print(f"缓存位置: {cache_dir or '~/.cache/huggingface'}")
        print("=" * 50)

        return True

    except Exception as e:
        print(f"[FAIL] 下载失败: {e}")
        print()
        print("可能的原因:")
        print("  1. 网络连接问题")
        print("  2. 模型 ID 不正确")
        print("  3. 需要登录 HuggingFace (私有模型)")
        print()
        print("解决方法:")
        print("  - 检查网络连接")
        print("  - 确认模型 ID 正确: https://huggingface.co/models")
        print("  - 登录 HuggingFace: huggingface-cli login")
        print("  - 使用镜像: export HF_ENDPOINT=https://hf-mirror.com")

        return False


def main():
    parser = argparse.ArgumentParser(description="Download model from HuggingFace")
    parser.add_argument(
        "--model", type=str, required=True, help="Model name (e.g., Qwen/Qwen2.5-3B)"
    )
    parser.add_argument("--cache-dir", type=str, default=None, help="Cache directory")

    args = parser.parse_args()

    success = download_model(args.model, args.cache_dir)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
