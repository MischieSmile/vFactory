#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(dirname "$SCRIPT_DIR")}"

if [ -f "$PROJECT_ROOT/automation/character_factory/__init__.py" ] \
    && [ -f "$PROJECT_ROOT/configs/global.yaml" ]; then
    exit 0
fi

echo "ERROR: Character Factory project files are incomplete under: $PROJECT_ROOT"
echo "Expected at least:"
echo "  - $PROJECT_ROOT/automation/character_factory/__init__.py"
echo "  - $PROJECT_ROOT/configs/global.yaml"
echo ""
echo "This usually means the server checkout is incomplete or setup is running from the wrong directory."
echo "Sync the full repository to the server and rerun setup from the repo root."
exit 1
