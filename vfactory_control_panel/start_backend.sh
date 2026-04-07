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

# Resolve bind host from settings (reads PANEL_BIND_HOST from .env,
# default 127.0.0.1). Falls back to 127.0.0.1 if the Python import
# fails for any reason.
HOST=$(python -c "from app.config import settings; print(settings.panel_bind_host)" 2>/dev/null || echo "127.0.0.1")

echo "==> Starting FastAPI on http://$HOST:7860"
echo "    API docs: http://localhost:7860/docs"
uvicorn app.main:app --host "$HOST" --port 7860 --reload
