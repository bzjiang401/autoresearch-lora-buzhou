"""
check_env.py - 环境检测脚本

检测用户本机环境是否满足训练要求：
- Python 版本
- 硬件 GPU 检测（独立于 PyTorch）
- PyTorch CUDA 可用性
- 显存大小
- RAM 大小
- 依赖完整性

Usage:
    uv run check_env.py
"""

import sys
import platform
import subprocess


def check_python_version():
    """检查 Python 版本"""
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"

    if version.major >= 3 and version.minor >= 10:
        return True, version_str, "[OK] Python version meets requirement (>= 3.10)"
    else:
        return False, version_str, "[FAIL] Python version too low, need >= 3.10"


def check_hardware_gpu():
    """
    检测硬件 GPU（独立于 PyTorch）
    使用 nvidia-smi 或 Windows WMI
    """
    # 方法1: 尝试 nvidia-smi
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            gpu_info = result.stdout.strip()
            return True, gpu_info, f"[OK] Hardware GPU detected: {gpu_info}"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # 方法2: Windows WMI
    if platform.system() == "Windows":
        try:
            result = subprocess.run(
                ["wmic", "path", "win32_VideoController", "get", "name"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                lines = [
                    l.strip()
                    for l in result.stdout.split("\n")
                    if l.strip() and l.strip() != "Name"
                ]
                nvidia_gpus = [l for l in lines if "NVIDIA" in l]
                if nvidia_gpus:
                    return (
                        True,
                        nvidia_gpus[0],
                        f"[OK] Hardware GPU detected: {nvidia_gpus[0]}",
                    )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    return False, "N/A", "[FAIL] No NVIDIA GPU detected in hardware"


def check_pytorch_cuda():
    """检查 PyTorch CUDA 可用性"""
    try:
        import torch

        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            return True, cuda_version, f"[OK] PyTorch CUDA {cuda_version} available"
        else:
            # 检查是否是 CPU 版本
            version = torch.__version__
            if "+cpu" in version:
                return (
                    False,
                    version,
                    f"[FAIL] PyTorch is CPU version ({version}), need CUDA version",
                )
            else:
                return (
                    False,
                    "N/A",
                    "[FAIL] PyTorch CUDA not available, check installation",
                )
    except ImportError:
        return False, "N/A", "[FAIL] PyTorch not installed"


def check_gpu_details():
    """检查 GPU 详细信息（需要 PyTorch CUDA）"""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_count = torch.cuda.device_count()
            return True, gpu_name, f"[OK] GPU: {gpu_name} (x{gpu_count})"
        else:
            return (
                False,
                "N/A",
                "[FAIL] Cannot get GPU details (PyTorch CUDA not available)",
            )
    except ImportError:
        return False, "N/A", "[FAIL] PyTorch not installed"


def check_vram():
    """检查显存大小"""
    try:
        import torch

        if torch.cuda.is_available():
            total_memory = torch.cuda.get_device_properties(0).total_memory
            vram_gb = total_memory / (1024**3)

            if vram_gb >= 8:
                status = "Recommended"
                msg = f"[OK] VRAM: {vram_gb:.1f} GB - {status} (suitable for 3B-7B models)"
            elif vram_gb >= 6:
                status = "Good"
                msg = f"[OK] VRAM: {vram_gb:.1f} GB - {status} (suitable for 1.5B-3B models)"
            elif vram_gb >= 4:
                status = "Minimum"
                msg = f"[WARN] VRAM: {vram_gb:.1f} GB - {status} (suitable for 0.5B-1.5B models only)"
            else:
                status = "Insufficient"
                msg = f"[FAIL] VRAM: {vram_gb:.1f} GB - {status} (too low for meaningful training)"

            return vram_gb >= 4, f"{vram_gb:.1f} GB", msg
        else:
            return (
                False,
                "N/A",
                "[FAIL] Cannot detect VRAM (PyTorch CUDA not available)",
            )
    except ImportError:
        return False, "N/A", "[FAIL] PyTorch not installed"


def check_ram():
    """检查内存大小"""
    try:
        import psutil

        total_ram = psutil.virtual_memory().total
        ram_gb = total_ram / (1024**3)

        if ram_gb >= 32:
            status = "Recommended"
            msg = f"[OK] RAM: {ram_gb:.1f} GB - {status}"
        elif ram_gb >= 16:
            status = "Sufficient"
            msg = f"[OK] RAM: {ram_gb:.1f} GB - {status} (minimum requirement)"
        else:
            status = "Low"
            msg = f"[WARN] RAM: {ram_gb:.1f} GB - {status} (recommend >= 16GB)"

        return ram_gb >= 16, f"{ram_gb:.1f} GB", msg
    except ImportError:
        return False, "N/A", "[FAIL] psutil not installed"


def check_pytorch_version():
    """检查 PyTorch 版本"""
    try:
        import torch

        version = torch.__version__
        return True, version, f"[OK] PyTorch {version}"
    except ImportError:
        return False, "N/A", "[FAIL] PyTorch not installed"


def check_transformers():
    """检查 Transformers 版本"""
    try:
        import transformers

        version = transformers.__version__
        return True, version, f"[OK] Transformers {version}"
    except ImportError:
        return False, "N/A", "[FAIL] Transformers not installed"


def check_dependencies():
    """检查核心依赖"""
    required = [
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
        ("peft", "PEFT"),
        ("accelerate", "Accelerate"),
        ("datasets", "Datasets"),
        ("yaml", "PyYAML"),
        ("tqdm", "TQDM"),
    ]

    results = []
    all_ok = True

    for module, name in required:
        try:
            __import__(module)
            results.append((True, name, f"[OK] {name} installed"))
        except ImportError:
            all_ok = False
            results.append((False, name, f"[FAIL] {name} not installed"))

    return all_ok, results


def get_vram_recommendation(vram_gb):
    """根据显存推荐模型"""
    if vram_gb >= 24:
        return "14B+ models (Qwen2.5-14B, etc.)"
    elif vram_gb >= 12:
        return "7B-8B models (Qwen2.5-7B, Llama-3.1-8B, etc.)"
    elif vram_gb >= 8:
        return "3B models (Qwen2.5-3B, Phi-3-mini, etc.)"
    elif vram_gb >= 6:
        return "1.5B-2B models (Qwen2.5-1.5B, etc.)"
    elif vram_gb >= 4:
        return "0.5B-1.5B models (Qwen2.5-0.5B, Phi-2, etc.)"
    else:
        return "Tiny models or CPU training"


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("Environment Check Result")
    print("=" * 60 + "\n")

    # 基础信息
    print(f"System: {platform.system()} {platform.release()}")
    print(f"Architecture: {platform.machine()}")
    print()

    # ============================================
    # Step 1: 硬件检测
    # ============================================
    print("-" * 60)
    print("Step 1: Hardware Check")
    print("-" * 60)

    hw_gpu_ok, hw_gpu_info, hw_gpu_msg = check_hardware_gpu()
    print(hw_gpu_msg)

    # ============================================
    # Step 2: PyTorch CUDA 检测
    # ============================================
    print()
    print("-" * 60)
    print("Step 2: PyTorch CUDA Check")
    print("-" * 60)

    pytorch_cuda_ok, pytorch_version, pytorch_msg = check_pytorch_cuda()
    print(pytorch_msg)

    # 如果硬件有 GPU 但 PyTorch CUDA 不可用
    if hw_gpu_ok and not pytorch_cuda_ok:
        print()
        print("[DIAGNOSIS] Hardware GPU detected but PyTorch CUDA not available!")
        print("[SOLUTION] You may have installed PyTorch CPU version.")
        print("           Install CUDA version with:")
        print(
            "           uv pip install torch --index-url https://download.pytorch.org/whl/cu121"
        )

    # ============================================
    # Step 3: GPU 详情
    # ============================================
    print()
    print("-" * 60)
    print("Step 3: GPU Details")
    print("-" * 60)

    gpu_ok, gpu_info, gpu_msg = check_gpu_details()
    print(gpu_msg)

    vram_ok, vram_info, vram_msg = check_vram()
    print(vram_msg)

    # ============================================
    # Step 4: 系统资源
    # ============================================
    print()
    print("-" * 60)
    print("Step 4: System Resources")
    print("-" * 60)

    ram_ok, ram_info, ram_msg = check_ram()
    print(ram_msg)

    pytorch_ver_ok, pytorch_ver, pytorch_ver_msg = check_pytorch_version()
    print(pytorch_ver_msg)

    tf_ok, tf_ver, tf_msg = check_transformers()
    print(tf_msg)

    # ============================================
    # Step 5: 依赖检查
    # ============================================
    print()
    print("-" * 60)
    print("Step 5: Dependencies")
    print("-" * 60)

    all_deps_ok, dep_results = check_dependencies()
    for ok, name, msg in dep_results:
        print(f"  {msg}")

    # ============================================
    # 总结和建议
    # ============================================
    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)

    # 计算整体状态
    critical_ok = hw_gpu_ok and pytorch_cuda_ok and vram_ok
    all_ok = critical_ok and all_deps_ok

    if all_ok:
        print("[OK] Environment check passed, ready to train!")
        print()
        # 显存推荐
        try:
            import torch

            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                recommendation = get_vram_recommendation(vram_gb)
                print(f"[INFO] Your VRAM: {vram_gb:.1f} GB")
                print(f"[INFO] Recommended models: {recommendation}")
        except:
            pass
    else:
        print("[FAIL] Environment has issues, please fix above!")
        print()

        # 诊断建议
        if not hw_gpu_ok:
            print("[ISSUE] No NVIDIA GPU detected in hardware")
            print("[INFO]  This project requires an NVIDIA GPU for training")

        if hw_gpu_ok and not pytorch_cuda_ok:
            print("[ISSUE] Hardware GPU found but PyTorch CUDA not available")
            print("[INFO]  Likely you installed PyTorch CPU version")
            print(
                "[INFO]  Fix: uv pip install torch --index-url https://download.pytorch.org/whl/cu121"
            )

        if not vram_ok:
            print("[ISSUE] Insufficient VRAM")
            print("[INFO]  Minimum 4GB VRAM required")

    print("=" * 60)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
