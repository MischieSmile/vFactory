#!/usr/bin/env python3
"""Standalone preflight check script for VFactory.

Can be run independently of the installed package to verify basic environment
readiness before the full CLI is available.
"""

import shutil
import sys
from pathlib import Path


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    print("=" * 50)
    print(" VFactory Preflight Check")
    print("=" * 50)

    # Python version
    v = sys.version_info
    print(f"\n[Python] {v.major}.{v.minor}.{v.micro}")
    if (v.major, v.minor) < (3, 10):
        errors.append(f"Python 3.10+ required, found {v.major}.{v.minor}")

    # torch
    try:
        import torch
        print(f"[Torch]  {torch.__version__}")
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
            print(f"[CUDA]   Available — {gpu_name} ({vram:.1f} GB)")
        else:
            warnings.append("CUDA not available — generation will be very slow on CPU")
            print("[CUDA]   Not available")
    except ImportError:
        errors.append("torch is not installed")
        print("[Torch]  NOT INSTALLED")

    # diffusers
    try:
        import diffusers
        print(f"[Diffusers] {diffusers.__version__}")
    except ImportError:
        errors.append("diffusers is not installed")
        print("[Diffusers] NOT INSTALLED")

    # transformers
    try:
        import transformers
        print(f"[Transformers] {transformers.__version__}")
    except ImportError:
        errors.append("transformers is not installed")
        print("[Transformers] NOT INSTALLED")

    # Disk space
    project_root = Path(__file__).resolve().parent.parent
    usage = shutil.disk_usage(str(project_root))
    free_gb = usage.free / (1024 ** 3)
    print(f"\n[Disk]   {free_gb:.1f} GB free")
    if free_gb < 10:
        warnings.append(f"Low disk space: {free_gb:.1f} GB free")

    # Checkpoint directory
    ckpt_dir = project_root / "models" / "checkpoints"
    if ckpt_dir.is_dir():
        safetensors = list(ckpt_dir.glob("*.safetensors"))
        print(f"[Models] {len(safetensors)} .safetensors file(s) in {ckpt_dir}")
        if not safetensors:
            warnings.append("No checkpoint files found in models/checkpoints/")
    else:
        warnings.append(f"Checkpoint directory does not exist: {ckpt_dir}")
        print(f"[Models] Directory missing: {ckpt_dir}")

    # Summary
    print("\n" + "=" * 50)
    if errors:
        print(" PREFLIGHT FAILED")
        for e in errors:
            print(f"  ERROR: {e}")
    if warnings:
        for w in warnings:
            print(f"  WARNING: {w}")
    if not errors:
        print(" PREFLIGHT PASSED")
    print("=" * 50)

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
