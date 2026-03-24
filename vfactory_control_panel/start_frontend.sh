#!/bin/bash
set -e
PANEL_DIR="$(cd "$(dirname "$0")" && pwd)"
FRONTEND_DIR="$PANEL_DIR/frontend"

echo "==> vFactory Control Panel — Frontend"
echo "    Dir: $FRONTEND_DIR"

cd "$FRONTEND_DIR"

if [ ! -d "node_modules" ]; then
  echo "==> Installing npm deps..."
  npm install
fi

echo "==> Starting Next.js on http://localhost:3000"
npm run dev
