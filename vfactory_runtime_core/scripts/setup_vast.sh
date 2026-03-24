#!/usr/bin/env bash
# VFactory Face Discovery Pipeline — Vast.ai server setup script
# Run this on a fresh Vast.ai instance to prepare the environment.
#
# Usage:
#   chmod +x scripts/setup_vast.sh
#   ./scripts/setup_vast.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "========================================"
echo " VFactory — Vast.ai Setup"
echo "========================================"
echo " Project root: $PROJECT_ROOT"
echo ""

# ── System dependencies ───────────────────────────────────────────────
echo "[1/6] Installing system dependencies..."
apt-get update -qq && apt-get install -y -qq \
    git \
    wget \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    2>/dev/null || echo "Warning: Some system packages may not have installed (non-root or already present)."

echo ""

# ── Python version check ─────────────────────────────────────────────
echo "[2/6] Checking Python..."
python3 --version
PYTHON_MAJOR=$(python3 -c "import sys; print(sys.version_info.major)")
PYTHON_MINOR=$(python3 -c "import sys; print(sys.version_info.minor)")
if [ "$PYTHON_MAJOR" -lt 3 ] || { [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 10 ]; }; then
    echo "ERROR: Python 3.10+ required. Found $PYTHON_MAJOR.$PYTHON_MINOR"
    exit 1
fi
echo "  Python version OK."
echo ""

# ── Install Python dependencies ───────────────────────────────────────
echo "[3/6] Installing Python dependencies..."
pip install --upgrade pip -q
pip install -r "$PROJECT_ROOT/requirements.txt" -q
pip install -e "$PROJECT_ROOT" -q
echo "  Python dependencies installed."
echo ""

# ── Create required directories ───────────────────────────────────────
echo "[4/6] Creating required directories..."
mkdir -p "$PROJECT_ROOT/models/checkpoints"
mkdir -p "$PROJECT_ROOT/models/cache"
mkdir -p "$PROJECT_ROOT/characters"
mkdir -p "$PROJECT_ROOT/logs"
echo "  Directories created."
echo ""

# ── Run preflight check ──────────────────────────────────────────────
echo "[5/6] Running preflight check..."
python3 "$PROJECT_ROOT/scripts/preflight_check.py"
echo ""

# ── Run vfactory setup ───────────────────────────────────────────────
echo "[6/6] Running vfactory setup command..."
cd "$PROJECT_ROOT" && python3 -m vfactory.cli setup
echo ""

echo "========================================"
echo " VFactory setup complete."
echo "========================================"
echo ""
echo "Next steps:"
echo "  1. Place checkpoint files in models/checkpoints/"
echo "  2. Run: vfactory start"
echo "  3. Run: vfactory character create <name>"
echo "  4. Run: vfactory generate <name>"
