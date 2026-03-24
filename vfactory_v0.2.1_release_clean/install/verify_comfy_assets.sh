#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
COMFYUI_DIR="${COMFYUI_DIR:-/workspace/ComfyUI}"
HOST="${COMFYUI_HOST:-127.0.0.1}"
PORT="${COMFYUI_PORT:-8188}"
CHECK_HOST="127.0.0.1"
source "$SCRIPT_DIR/activate_cuda_runtime.sh"

bash "$SCRIPT_DIR/verify_project_root.sh"

STARTED_TEMP=0
COMFY_PID=""

cleanup() {
    if [ "$STARTED_TEMP" -eq 1 ] && [ -n "$COMFY_PID" ]; then
        kill "$COMFY_PID" 2>/dev/null || true
        wait "$COMFY_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if ! curl -s --max-time 5 "http://$CHECK_HOST:$PORT/system_stats" >/dev/null 2>&1; then
    if [ ! -d "$COMFYUI_DIR" ]; then
        echo "ERROR: ComfyUI not found at $COMFYUI_DIR"
        exit 1
    fi
    echo "Starting temporary ComfyUI for asset visibility validation..."
    (
        cd "$COMFYUI_DIR"
        python3 main.py --listen "$HOST" --port "$PORT" --cuda-malloc >/tmp/comfy_asset_verify.log 2>&1
    ) &
    COMFY_PID=$!
    STARTED_TEMP=1
    for _ in $(seq 1 90); do
        if curl -s --max-time 5 "http://$CHECK_HOST:$PORT/system_stats" >/dev/null 2>&1; then
            break
        fi
        sleep 2
    done
fi

if ! curl -s --max-time 5 "http://$CHECK_HOST:$PORT/system_stats" >/dev/null 2>&1; then
    echo "ERROR: ComfyUI did not become ready for asset visibility validation"
    if [ -f /tmp/comfy_asset_verify.log ]; then
        tail -n 40 /tmp/comfy_asset_verify.log || true
    fi
    exit 1
fi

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

from automation.character_factory.comfy import ComfyClient, collect_model_visibility_report, verify_runtime_requirements

client = ComfyClient.from_config()
issues = verify_runtime_requirements(client=client)
if issues:
    for issue in issues:
        print(f"ERROR: {issue}")
    raise SystemExit(1)

report = collect_model_visibility_report(client)
checks = [
    ("configured VAE file exists", report["vae_file_exists"], report["configured_vae"]),
    ("VAELoader enumerates configured VAE", report["vae_visible"], ", ".join(report["available_vaes"]) or "none"),
    ("configured InstantID adapter exists", report["instantid_adapter_exists"], report["configured_instantid_model"]),
    ("InstantIDModelLoader enumerates configured adapter", report["instantid_model_visible"], ", ".join(report["available_instantid_models"]) or "none"),
    ("InstantID ControlNet bundle exists", report["instantid_controlnet_exists"], report["configured_controlnet"]),
    ("ControlNetLoader enumerates configured controlnet", report["controlnet_visible"], ", ".join(report["available_controlnets"]) or "none"),
]
failed = False
for label, ok, detail in checks:
    prefix = "OK" if ok else "FAIL"
    print(f"{prefix}: {label} ({detail})")
    if not ok:
        failed = True
if failed:
    raise SystemExit(1)
PY

echo "ComfyUI asset visibility validation passed."
