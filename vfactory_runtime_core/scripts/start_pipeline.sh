#!/usr/bin/env bash
# VFactory Face Discovery Pipeline — Quick start script
# Runs the vfactory start command to verify runtime readiness.
#
# Usage:
#   chmod +x scripts/start_pipeline.sh
#   ./scripts/start_pipeline.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "========================================"
echo " VFactory — Start Check"
echo "========================================"

cd "$PROJECT_ROOT" && python3 -m vfactory.cli start
