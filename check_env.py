"""
check_env.py - Environment checker for autoresearch-lora-buzhou

This script validates whether the local machine can run the project and
prints a conservative starter-model recommendation. The recommendation is
intentionally biased toward "can complete a real training run" rather than
"can probably load the weights once".

Usage:
    uv run check_env.py
"""

import platform
import subprocess
import sys


def check_python_version():
    """Check Python version."""
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"

    if version.major >= 3 and version.minor >= 10:
        return True, version_str, "[OK] Python version meets requirement (>= 3.10)"
    return False, version_str, "[FAIL] Python version too low, need >= 3.10"


def check_hardware_gpu():
    """Check NVIDIA GPU in hardware, independent of PyTorch."""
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
                    line.strip()
                    for line in result.stdout.splitlines()
                    if line.strip() and line.strip() != "Name"
                ]
                nvidia_gpus = [line for line in lines if "NVIDIA" in line]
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
    """Check whether PyTorch CUDA is available."""
    try:
        import torch

        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            return True, cuda_version, f"[OK] PyTorch CUDA {cuda_version} available"

        version = torch.__version__
        if "+cpu" in version:
            return (
                False,
                version,
                f"[FAIL] PyTorch is CPU version ({version}), need CUDA version",
            )
        return False, "N/A", "[FAIL] PyTorch CUDA not available, check installation"
    except ImportError:
        return False, "N/A", "[FAIL] PyTorch not installed"


def check_gpu_details():
    """Get GPU details from PyTorch."""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_count = torch.cuda.device_count()
            return True, gpu_name, f"[OK] GPU: {gpu_name} (x{gpu_count})"
        return False, "N/A", "[FAIL] Cannot get GPU details (PyTorch CUDA not available)"
    except ImportError:
        return False, "N/A", "[FAIL] PyTorch not installed"


def get_repo_safe_recommendation(vram_gb: float) -> dict:
    """
    Return a conservative starter recommendation for the current repo.

    Important: these recommendations target the repo's current default
    standard-LoRA workflow, not hypothetical future Q-LoRA support.
    """
    if vram_gb >= 24:
        return {
            "tier": "24GB+",
            "starter_model": "Qwen/Qwen2.5-7B",
            "starter_note": "safe starter for standard LoRA in this repo",
            "advanced_note": "14B-class models generally need Q-LoRA or more VRAM",
        }
    if vram_gb >= 16:
        return {
            "tier": "16GB",
            "starter_model": "Qwen/Qwen2.5-3B",
            "starter_note": "safe starter for standard LoRA in this repo",
            "advanced_note": "7B usually needs Q-LoRA; do not treat it as one-click safe here",
        }
    if vram_gb >= 12:
        return {
            "tier": "12GB",
            "starter_model": "Qwen/Qwen2.5-3B",
            "starter_note": "safe starter for standard LoRA in this repo",
            "advanced_note": "7B usually needs Q-LoRA and should not be the default recommendation",
        }
    if vram_gb >= 8:
        return {
            "tier": "8GB",
            "starter_model": "Qwen/Qwen2.5-1.5B",
            "starter_note": "recommended default for a reliable first run",
            "advanced_note": "3B can be attempted only with conservative settings and a successful smoke test",
        }
    if vram_gb >= 6:
        return {
            "tier": "6GB",
            "starter_model": "Qwen/Qwen2.5-1.5B",
            "starter_note": "safe starter for standard LoRA",
            "advanced_note": "keep batch size at 1 and keep gradient checkpointing enabled",
        }
    if vram_gb >= 4:
        return {
            "tier": "4GB",
            "starter_model": "Qwen/Qwen2.5-0.5B",
            "starter_note": "minimum viable starter for this repo",
            "advanced_note": "larger models are likely to fail training on this repo's default path",
        }
    return {
        "tier": "<4GB",
        "starter_model": "No GPU-safe starter model",
        "starter_note": "VRAM too low for meaningful local LoRA training",
        "advanced_note": "consider a smaller GPU workload or another machine",
    }


def check_vram():
    """Check VRAM and attach a conservative training recommendation."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "N/A", "[FAIL] Cannot detect VRAM (PyTorch CUDA not available)"

        total_memory = torch.cuda.get_device_properties(0).total_memory
        vram_gb = total_memory / (1024**3)
        recommendation = get_repo_safe_recommendation(vram_gb)

        if vram_gb >= 24:
            level = "Recommended"
            prefix = "[OK]"
        elif vram_gb >= 12:
            level = "Good"
            prefix = "[OK]"
        elif vram_gb >= 8:
            level = "Usable"
            prefix = "[WARN]"
        elif vram_gb >= 4:
            level = "Minimum"
            prefix = "[WARN]"
        else:
            level = "Insufficient"
            prefix = "[FAIL]"

        msg = (
            f"{prefix} VRAM: {vram_gb:.1f} GB - {level}. "
            f"Safe starter model for this repo: {recommendation['starter_model']} "
            f"({recommendation['starter_note']})."
        )
        return vram_gb >= 4, f"{vram_gb:.1f} GB", msg
    except ImportError:
        return False, "N/A", "[FAIL] PyTorch not installed"


def check_ram():
    """Check system RAM."""
    try:
        import psutil

        total_ram = psutil.virtual_memory().total
        ram_gb = total_ram / (1024**3)

        if ram_gb >= 32:
            msg = f"[OK] RAM: {ram_gb:.1f} GB - Recommended"
        elif ram_gb >= 16:
            msg = f"[OK] RAM: {ram_gb:.1f} GB - Sufficient (minimum requirement)"
        else:
            msg = f"[WARN] RAM: {ram_gb:.1f} GB - Low (recommend >= 16GB)"

        return ram_gb >= 16, f"{ram_gb:.1f} GB", msg
    except ImportError:
        return False, "N/A", "[FAIL] psutil not installed"


def check_pytorch_version():
    """Check PyTorch version."""
    try:
        import torch

        version = torch.__version__
        return True, version, f"[OK] PyTorch {version}"
    except ImportError:
        return False, "N/A", "[FAIL] PyTorch not installed"


def check_transformers():
    """Check Transformers version."""
    try:
        import transformers

        version = transformers.__version__
        return True, version, f"[OK] Transformers {version}"
    except ImportError:
        return False, "N/A", "[FAIL] Transformers not installed"


def check_dependencies():
    """Check core dependencies."""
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


def print_recommendation_details(vram_gb: float):
    """Print detailed recommendation notes for the current VRAM tier."""
    recommendation = get_repo_safe_recommendation(vram_gb)
    print(f"[INFO] VRAM tier: {recommendation['tier']}")
    print(f"[INFO] Safe starter model: {recommendation['starter_model']}")
    print(f"[INFO] Why this is recommended: {recommendation['starter_note']}")
    print(f"[INFO] Advanced note: {recommendation['advanced_note']}")

    if 12 <= vram_gb < 24:
        print(
            "[WARN] 12-16GB class GPUs should not default to 7B standard LoRA here; "
            "that usually needs Q-LoRA support first."
        )
    if 8 <= vram_gb < 12:
        print(
            "[WARN] 8GB can look capable of 3B on paper, but a safe first run in this "
            "repo is still 1.5B unless smoke test proves otherwise."
        )


def main():
    """Main entry."""
    print("\n" + "=" * 60)
    print("Environment Check Result")
    print("=" * 60 + "\n")

    print(f"System: {platform.system()} {platform.release()}")
    print(f"Architecture: {platform.machine()}")
    print()

    print("-" * 60)
    print("Step 1: Hardware Check")
    print("-" * 60)
    hw_gpu_ok, _, hw_gpu_msg = check_hardware_gpu()
    print(hw_gpu_msg)

    print()
    print("-" * 60)
    print("Step 2: PyTorch CUDA Check")
    print("-" * 60)
    pytorch_cuda_ok, _, pytorch_msg = check_pytorch_cuda()
    print(pytorch_msg)

    if hw_gpu_ok and not pytorch_cuda_ok:
        print()
        print("[DIAGNOSIS] Hardware GPU detected but PyTorch CUDA not available")
        print("[SOLUTION] You may have installed the CPU-only PyTorch build")
        print(
            "           Example fix: uv pip install torch --index-url "
            "https://download.pytorch.org/whl/cu121"
        )

    print()
    print("-" * 60)
    print("Step 3: GPU Details")
    print("-" * 60)
    gpu_ok, _, gpu_msg = check_gpu_details()
    print(gpu_msg)

    vram_ok, vram_info, vram_msg = check_vram()
    print(vram_msg)

    print()
    print("-" * 60)
    print("Step 4: System Resources")
    print("-" * 60)
    ram_ok, _, ram_msg = check_ram()
    print(ram_msg)

    _, _, pytorch_ver_msg = check_pytorch_version()
    print(pytorch_ver_msg)

    _, _, tf_msg = check_transformers()
    print(tf_msg)

    print()
    print("-" * 60)
    print("Step 5: Dependencies")
    print("-" * 60)
    all_deps_ok, dep_results = check_dependencies()
    for _, _, msg in dep_results:
        print(f"  {msg}")

    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)

    critical_ok = hw_gpu_ok and gpu_ok and pytorch_cuda_ok and vram_ok
    all_ok = critical_ok and all_deps_ok

    if all_ok:
        print("[OK] Environment check passed, ready for the guided setup flow")
        try:
            vram_gb = float(vram_info.replace(" GB", ""))
            print_recommendation_details(vram_gb)
        except ValueError:
            pass
    else:
        print("[FAIL] Environment has issues, please fix the items above first")

        if not hw_gpu_ok:
            print("[ISSUE] No NVIDIA GPU detected in hardware")
            print("[INFO]  This project requires an NVIDIA GPU for training")

        if hw_gpu_ok and not pytorch_cuda_ok:
            print("[ISSUE] Hardware GPU found but PyTorch CUDA is unavailable")
            print("[INFO]  Likely cause: CPU-only PyTorch build")

        if not vram_ok:
            print("[ISSUE] Insufficient VRAM")
            print("[INFO]  Minimum 4GB VRAM required for a meaningful local run")

    print("=" * 60)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
