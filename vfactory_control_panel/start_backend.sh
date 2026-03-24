#!/bin/bash
set -e
PANEL_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$PANEL_DIR/backend"

echo "==> vFactory Control Panel — Backend"
echo "    Dir: $BACKEND_DIR"

cd "$BACKEND_DIR"

# Create venv if missing
if [ ! -d ".venv" ]; then
  echo "==> Creating virtualenv..."
  python3 -m venv .venv
fi

source .venv/bin/activate

echo "==> Installing backend deps..."
pip install -q -r requirements.txt

echo "==> Starting FastAPI on http://0.0.0.0:7860"
echo "    API docs: http://localhost:7860/docs"
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload
