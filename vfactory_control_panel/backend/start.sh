#!/bin/bash
set -e
cd "$(dirname "$0")"

# Activate venv if present
if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

echo "Starting vFactory Control Panel backend on http://0.0.0.0:7860"
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload
