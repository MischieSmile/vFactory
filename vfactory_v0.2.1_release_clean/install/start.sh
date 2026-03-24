#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
COMFYUI_DIR="${COMFYUI_DIR:-/workspace/ComfyUI}"
HOST="${COMFYUI_HOST:-0.0.0.0}"
PORT="${COMFYUI_PORT:-8188}"

source "$SCRIPT_DIR/activate_cuda_runtime.sh"

bash "$SCRIPT_DIR/verify_project_root.sh"

if [ ! -d "$COMFYUI_DIR" ]; then
    echo "ERROR: ComfyUI not found at $COMFYUI_DIR"
    echo "Run: bash install/install_comfyui.sh"
    exit 1
fi

echo "Starting ComfyUI on $HOST:$PORT..."
cd "$COMFYUI_DIR"
python3 main.py --listen "$HOST" --port "$PORT" --cuda-malloc &
COMFY_PID=$!
echo "$COMFY_PID" > /tmp/comfyui.pid
echo "ComfyUI started (PID: $COMFY_PID)"
echo "UI: http://$HOST:$PORT"

echo "Waiting for ComfyUI API..."
for _ in $(seq 1 60); do
    if curl -s --max-time 5 "http://127.0.0.1:${PORT}/system_stats" >/dev/null 2>&1; then
        break
    fi
    sleep 2
done

if ! curl -s --max-time 5 "http://127.0.0.1:${PORT}/system_stats" >/dev/null 2>&1; then
    echo "ERROR: ComfyUI did not become ready in time"
    kill "$COMFY_PID" 2>/dev/null || true
    exit 1
fi

echo "Verifying pinned custom nodes and required node classes..."
if ! PROJECT_ROOT="$PROJECT_ROOT" PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
PORT="$PORT" python3 - <<'PY'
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

from automation.character_factory.comfy import ComfyClient, verify_runtime_requirements

client = ComfyClient(host="127.0.0.1", port=int(os.environ["PORT"]))
issues = verify_runtime_requirements(client=client)
for issue in issues:
    print(f"ERROR: {issue}")
raise SystemExit(1 if issues else 0)
PY
then
    kill "$COMFY_PID" 2>/dev/null || true
    exit 1
fi

echo "Verifying ComfyUI model visibility..."
if ! COMFYUI_HOST="$HOST" COMFYUI_PORT="$PORT" bash "$SCRIPT_DIR/verify_comfy_assets.sh"; then
    kill "$COMFY_PID" 2>/dev/null || true
    exit 1
fi

echo "Checking discovery backend readiness..."
if ! PROJECT_ROOT="$PROJECT_ROOT" PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
python3 - <<'PY'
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

from automation.character_factory.runtime_validation import collect_discovery_backend_report

report = collect_discovery_backend_report()
print(f"requested discovery backend: {report['requested_backend']}")
print(f"effective discovery backend: {report['effective_backend'] or 'UNAVAILABLE'}")
print(f"fallback used: {'yes' if report['fallback_used'] else 'no'}")
print(f"preview backend ready: {report['preview_backend_report']['available']}")

if not report["requested_backend_report"]["available"] and not report["fallback_backend_report"]["available"]:
    raise SystemExit(report["requested_backend_report"]["reason"] or "No discovery backend is ready")
PY
then
    kill "$COMFY_PID" 2>/dev/null || true
    exit 1
fi

echo "Startup verification passed."
