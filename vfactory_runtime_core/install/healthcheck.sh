#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/activate_cuda_runtime.sh"

bash "$SCRIPT_DIR/verify_project_root.sh"

HOST="${COMFYUI_HOST:-127.0.0.1}"
PORT="${COMFYUI_PORT:-8188}"
URL="http://$HOST:$PORT/system_stats"

echo "Checking vfactory CLI import..."
if PROJECT_ROOT="$PROJECT_ROOT" PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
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
        "vFactory project root not found. Expected "
        "`automation/character_factory/__init__.py` under one of: "
        + ", ".join(str(path) for path in seen)
    )

project_root = resolve_project_root()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from vfactory.cli import app

print("vfactory import OK")
PY
then
    :
else
    echo "vfactory import failed."
    echo "Run: bash install/install_python.sh"
    exit 1
fi

echo "Checking installed vfactory entrypoint..."
if vfactory --help >/dev/null 2>&1; then
    echo "vfactory entrypoint OK."
else
    echo "Installed vfactory entrypoint is broken."
    echo "Run: bash install/install_python.sh"
    exit 1
fi

echo "Checking ComfyUI at $URL..."
if curl -s --max-time 5 "$URL" >/dev/null 2>&1; then
    echo "ComfyUI is running."
    curl -s "$URL" | python3 -m json.tool 2>/dev/null || true
else
    echo "ComfyUI is NOT responding."
    exit 1
fi

echo "Checking ComfyUI model visibility..."
bash "$SCRIPT_DIR/verify_comfy_assets.sh"

echo "Checking scoring runtime GPU readiness..."
PROJECT_ROOT="$PROJECT_ROOT" PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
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

raise SystemExit(module.main(["--mode", "doctor", "--check", "full"]))
PY

echo "Checking discovery backend readiness..."
PROJECT_ROOT="$PROJECT_ROOT" PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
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
stylegan = report["stylegan"]
print(f"discovery requested backend: {report['requested_backend']}")
print(f"discovery effective backend: {report['effective_backend'] or 'UNAVAILABLE'}")
print(f"discovery fallback used: {'yes' if report['fallback_used'] else 'no'}")
print(f"stylegan ready: {stylegan['ready']}")
print(f"stylegan weights present: {stylegan['model_exists']}")
print(f"preview backend: {report['preview_backend']}")
print(f"preview backend ready: {report['preview_backend_report']['available']}")

requested_ready = report["requested_backend_report"]["available"]
fallback_ready = report["fallback_backend_report"]["available"]
if not requested_ready and not fallback_ready:
    raise SystemExit(
        "Discovery backend unavailable: "
        + (report["requested_backend_report"]["reason"] or "no configured backend is ready")
    )
if report["preview_enabled"] and not report["preview_backend_report"]["available"]:
    print("WARN: preview backend unavailable; previews will be skipped")
PY
