#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
MANIFEST_PATH="$SCRIPT_DIR/environment.manifest.yaml"
RUNTIME_REQUIREMENTS="$PROJECT_ROOT/requirements_runtime.txt"

echo "Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || [ "$PYTHON_MINOR" -lt 11 ]; then
    echo "ERROR: Python 3.11+ required. Found: $PYTHON_VERSION"
    exit 1
fi
echo "Python $PYTHON_VERSION — OK"

repair_entrypoint() {
    echo "Editable pip install failed; repairing local entrypoint..."
    PROJECT_ROOT="$PROJECT_ROOT" python3 - <<'PY'
import os
import site
import stat
import sys
from pathlib import Path

project_root = Path(os.environ["PROJECT_ROOT"]).resolve()
site_packages = next(Path(path) for path in site.getsitepackages() if Path(path).is_dir())
pth_path = site_packages / "_vfactory.pth"
# Include both project_root (for automation.character_factory.*) and
# project_root/src (for vfactory.*)
pth_path.write_text(f"{project_root}\n{project_root / 'src'}\n", encoding="utf-8")

script_path = Path(sys.executable).resolve().parent / "vfactory"
script_path.write_text(
    "\n".join(
        [
            f"#!{sys.executable}",
            "import sys",
            "from vfactory.cli import app",
            "if __name__ == '__main__':",
            "    if sys.argv[0].endswith('.exe'):",
            "        sys.argv[0] = sys.argv[0][:-4]",
            "    sys.exit(app())",
            "",
        ]
    ),
    encoding="utf-8",
)
script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
print(f"Updated {pth_path}")
print(f"Updated {script_path}")
PY
}

install_runtime_overlay() {
    if [ -f "$RUNTIME_REQUIREMENTS" ]; then
        pip install --no-cache-dir -r "$RUNTIME_REQUIREMENTS"
        return
    fi

    echo "WARN: Missing runtime lock file: $RUNTIME_REQUIREMENTS"
    echo "Falling back to manifest-pinned runtime packages."

    if [ -n "${ORT_VERSION:-}" ]; then
        pip install --no-cache-dir --upgrade "onnxruntime-gpu==$ORT_VERSION"
    else
        echo "WARN: Could not read pinned onnxruntime-gpu version from $MANIFEST_PATH"
        echo "Step 3 (install_onnxruntime.sh) must succeed before scoring runtime validation."
    fi
}

INSIGHTFACE_VERSION=$(awk -F'"' '/insightface:/ {print $2; exit}' "$MANIFEST_PATH")
if [ -z "$INSIGHTFACE_VERSION" ]; then
    echo "ERROR: Could not read pinned insightface version from $MANIFEST_PATH"
    exit 1
fi
ORT_VERSION=$(awk -F'"' '/onnxruntime-gpu:/ {print $2; exit}' "$MANIFEST_PATH")

# Install project in editable mode when possible, then repair the launcher path.
cd "$PROJECT_ROOT"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/.tmp}"
mkdir -p "$TMPDIR"
if ! pip install --no-build-isolation -e ".[scoring]" 2>/dev/null; then
    pip install --no-build-isolation -e . 2>/dev/null || repair_entrypoint
fi
pip install --no-cache-dir --upgrade "insightface==$INSIGHTFACE_VERSION"
install_runtime_overlay
echo "Python dependencies installed."
