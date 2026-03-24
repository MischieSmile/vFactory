#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=== Character Factory — Server Setup ==="
echo "Project root: $PROJECT_ROOT"

bash "$SCRIPT_DIR/verify_project_root.sh"

# 1. System packages
echo ""
echo "[1/10] System packages..."
if command -v apt-get &>/dev/null; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq python3 python3-pip python3-venv git git-lfs wget curl unzip libgl1 libglib2.0-0 build-essential
    git lfs install --skip-repo >/dev/null 2>&1 || true
elif command -v brew &>/dev/null; then
    echo "macOS detected — assuming Python 3.11+ is installed"
    brew install git-lfs >/dev/null 2>&1 || true
    git lfs install --skip-repo >/dev/null 2>&1 || true
else
    echo "Unknown package manager — install Python 3.11+, git, wget, curl manually"
fi

# 2. Python environment
echo ""
echo "[2/10] Python environment..."
bash "$SCRIPT_DIR/install_python.sh"

# 3. ONNX Runtime GPU
echo ""
echo "[3/10] Setting up ONNX Runtime GPU..."
bash "$SCRIPT_DIR/install_onnxruntime.sh"

# 4. StyleGAN3 discovery backend
echo ""
echo "[4/10] StyleGAN3 discovery backend..."
bash "$SCRIPT_DIR/install_stylegan3.sh"

# 5. ComfyUI + custom nodes
echo ""
echo "[5/10] ComfyUI + custom nodes..."
bash "$SCRIPT_DIR/install_comfyui.sh"

# 6. Models
echo ""
echo "[6/10] Models..."
bash "$SCRIPT_DIR/install_models.sh"

echo ""
echo "[7/10] Normalizing discovery backend config..."
PROJECT_ROOT="$PROJECT_ROOT" PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
import os
from pathlib import Path

import yaml

project_root = Path(os.environ["PROJECT_ROOT"]).resolve()
global_path = project_root / "configs" / "global.yaml"
generation_path = project_root / "configs" / "generation.yaml"

with global_path.open("r", encoding="utf-8") as handle:
    global_cfg = yaml.safe_load(handle) or {}
with generation_path.open("r", encoding="utf-8") as handle:
    generation_cfg = yaml.safe_load(handle) or {}

models_dir = project_root / str((global_cfg.get("paths") or {}).get("models_dir") or "models")
master_cfg = dict(generation_cfg.get("master_face_discovery") or {})
flux_source_cfg = dict((global_cfg.get("model_sources") or {}).get("flux") or {})
flux_checkpoint = str(master_cfg.get("flux_checkpoint") or flux_source_cfg.get("filename") or "").strip()
flux_exists = bool(flux_checkpoint and (models_dir / "checkpoints" / flux_checkpoint).exists())

updated = False
if flux_exists and str(master_cfg.get("flux_checkpoint") or "").strip() != flux_checkpoint:
    master_cfg["flux_checkpoint"] = flux_checkpoint
    updated = True
if not flux_exists:
    replacements = {
        "backend": "sdxl_discovery",
        "description_backend": "sdxl_discovery",
        "preview_backend": "sdxl_discovery",
    }
    for key, replacement in replacements.items():
        current = str(master_cfg.get(key) or "").strip().lower()
        if current == "flux_discovery":
            master_cfg[key] = replacement
            updated = True
    allocation = dict(master_cfg.get("hybrid_allocation") or {})
    if "flux_discovery" in allocation:
        flux_weight = float(allocation.pop("flux_discovery") or 0.0)
        allocation["sdxl_discovery"] = float(allocation.get("sdxl_discovery") or 0.0) + flux_weight
        master_cfg["hybrid_allocation"] = allocation
        updated = True
    status = "disabled"
else:
    status = "enabled"

generation_cfg["master_face_discovery"] = master_cfg
if updated:
    with generation_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(generation_cfg, handle, sort_keys=False)

print(f"Flux discovery status: {status}")
if flux_checkpoint:
    print(f"Configured flux checkpoint: {flux_checkpoint}")
else:
    print("Configured flux checkpoint: <unset>")
if not flux_exists:
    print("Discovery defaults normalized to SDXL-compatible backends for this installation.")
else:
    print("Discovery config already compatible with installed assets.")
PY

echo ""
echo "[8/10] Validating ComfyUI asset visibility..."
bash "$SCRIPT_DIR/verify_comfy_assets.sh"

echo ""
echo "[9/10] Validating scoring runtime..."
source "$SCRIPT_DIR/activate_cuda_runtime.sh"
PROJECT_ROOT="$PROJECT_ROOT" PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
python3 - <<'PY'
import importlib.util
import os
import sys
from pathlib import Path

project_root = Path(os.environ["PROJECT_ROOT"]).resolve()
candidates = [
    project_root / "automation" / "character_factory" / "runtime_validation.py",
    Path.cwd() / "automation" / "character_factory" / "runtime_validation.py",
]
module = None
for module_path in candidates:
    if not module_path.exists():
        continue
    spec = importlib.util.spec_from_file_location("character_factory_runtime_validation", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    break
if module is None:
    sys.path.insert(0, str(project_root))
    from automation.character_factory import runtime_validation as module

raise SystemExit(module.main(["--mode", "setup"]))
PY

echo ""
echo "[10/10] Finalizing setup..."

source "$SCRIPT_DIR/activate_cuda_runtime.sh"
PROJECT_ROOT="$PROJECT_ROOT" PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
import os
import sys
from pathlib import Path

def resolve_project_root() -> Path:
    candidates = [
        Path(os.environ.get("PROJECT_ROOT", "")),
        Path.cwd(),
        Path.cwd().parent,
        Path(__file__).resolve().parent.parent if "__file__" in globals() else Path(),
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        if not candidate:
            continue
        try:
            root = candidate.resolve()
        except FileNotFoundError:
            continue
        if root in seen:
            continue
        seen.add(root)
        if (root / "automation" / "character_factory" / "__init__.py").exists():
            return root
    raise SystemExit(
        "Character Factory project root not found. Expected "
        "`automation/character_factory/__init__.py` under one of: "
        + ", ".join(str(path) for path in seen)
    )

project_root = resolve_project_root()
sys.path.insert(0, str(project_root))

from automation.character_factory.config import checkpoint_inventory
from automation.character_factory.runtime_validation import (
    collect_discovery_backend_report,
    collect_scoring_runtime_report,
)

report = collect_scoring_runtime_report()
discovery = collect_discovery_backend_report()
policy = checkpoint_inventory()
status_file = Path(policy["recommended"]["path"].parent / ".realvisxl_install_status")
recommended_status = status_file.read_text().strip() if status_file.exists() else (
    "FOUND" if policy["recommended"]["exists"] else "MISSING"
)

def status(ok: bool) -> str:
    return "OK" if ok else "FAIL"

print("")
print("=== Setup Summary ===")
print(f"- ONNX Runtime GPU: {status(report['onnxruntime']['packages']['onnxruntime-gpu']['installed'])}")
print(f"- CUDAExecutionProvider: {status(report['onnxruntime']['cuda_provider_available'])}")
print(f"- CUDAExecutionProvider loadable: {status(report['onnxruntime']['cuda_provider_loadable'])}")
print(f"- FaceAnalysis: {status(report['face_analysis']['ready'])}")
print(f"- FaceAnalysis CUDA provider: {status(report['face_analysis']['gpu_ready'])}")
print(f"- StyleGAN3 backend ready: {status(discovery['stylegan']['ready'])}")
print(f"- StyleGAN3 weights present: {status(discovery['stylegan']['model_exists'])}")
print(f"- Discovery requested backend: {discovery['requested_backend']}")
print(f"- Discovery effective backend: {discovery['effective_backend'] or 'UNAVAILABLE'}")
print(f"- Discovery fallback used: {'yes' if discovery['fallback_used'] else 'no'}")
print(
    f"- Preview backend: {discovery['preview_backend']} "
    f"({discovery['preview_backend_report']['reason'] or ('ready' if discovery['preview_backend_report']['available'] else 'requires ComfyUI')})"
)
print(f"- Recommended checkpoint {policy['recommended']['name']}: {recommended_status}")
print(f"- Compatibility checkpoint {policy['compatibility']['name']}: {'FOUND' if policy['compatibility']['exists'] else 'MISSING'}")
print(f"- Effective default checkpoint: {policy['effective_default']['name']}")
print(f"- Mode: {policy['mode']}")
if policy.get("recommended_alias", {}).get("exists"):
    alias = policy["recommended_alias"]
    print(f"- Compatibility alias: {alias['name']} -> {alias['target']}")
if not policy['recommended']['exists']:
    print(f"- RealVisXL expected path: {policy['recommended']['path']}")
    print("Manual step required:")
    print(f"Place `{policy['recommended']['name']}` at: {policy['recommended']['path']}")
if not discovery['stylegan']['ready']:
    print(f"- StyleGAN install hint: bash install/install_stylegan3.sh")
PY

echo ""
echo "Configured checkpoints:"
awk -F'"' '/recommended_checkpoint:|compatibility_checkpoint:/ {print "  " $2}' "$PROJECT_ROOT/configs/global.yaml"
echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Start ComfyUI:  bash install/start.sh"
echo "  2. Check health:   bash install/healthcheck.sh"
echo "  3. Re-run doctor:  vfactory doctor"
echo "  4. Init character: vfactory init-character <name>"
