#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

COMFYUI_DIR="${COMFYUI_DIR:-/workspace/ComfyUI}"

if [ -d "$COMFYUI_DIR" ]; then
    echo "ComfyUI found at $COMFYUI_DIR — pulling latest"
    cd "$COMFYUI_DIR" && git pull --quiet
else
    echo "Installing ComfyUI to $COMFYUI_DIR..."
    git clone https://github.com/comfyanonymous/ComfyUI.git "$COMFYUI_DIR"
    cd "$COMFYUI_DIR"
    pip install -r requirements.txt
fi

echo "ComfyUI/custom-node requirements may install CPU onnxruntime; the pinned GPU wheel will be reapplied before this step finishes."

CUSTOM_NODES="$COMFYUI_DIR/custom_nodes"
mkdir -p "$CUSTOM_NODES"

# Clone a repo and pin it to a known-good commit.
# Usage: install_node <repo_url> <dir_name> <commit_hash>
# Pass "HEAD" for <commit_hash> to track latest.
install_node() {
    local repo_url="$1"
    local dir_name="$2"
    local pin_commit="$3"

    if [ -d "$CUSTOM_NODES/$dir_name" ]; then
        echo "  $dir_name — updating"
        cd "$CUSTOM_NODES/$dir_name"
        git fetch --quiet origin
    else
        echo "  $dir_name — cloning..."
        git clone "$repo_url" "$CUSTOM_NODES/$dir_name"
        cd "$CUSTOM_NODES/$dir_name"
    fi

    if [ "$pin_commit" != "HEAD" ]; then
        git checkout --quiet "$pin_commit"
        echo "  $dir_name — pinned to $pin_commit"
    fi

    if [ -f "requirements.txt" ]; then
        pip install -q -r requirements.txt
    fi
    cd "$SCRIPT_DIR"
}

echo "Installing custom nodes (pinned)..."

# IPAdapter Plus — verified node classes: IPAdapterUnifiedLoaderFaceID, IPAdapterFaceID
install_node \
    "https://github.com/cubiq/ComfyUI_IPAdapter_plus.git" \
    "ComfyUI_IPAdapter_plus" \
    "a0f451a"

# InstantID (optional — not used in default pipeline, but may be enabled later)
install_node \
    "https://github.com/cubiq/ComfyUI_InstantID.git" \
    "ComfyUI_InstantID" \
    "72495e8"

# ControlNet preprocessors
install_node \
    "https://github.com/Fannovel16/comfyui_controlnet_aux.git" \
    "comfyui_controlnet_aux" \
    "95a13e2"

bash "$SCRIPT_DIR/install_onnxruntime.sh"

echo "ComfyUI setup complete."
echo ""
echo "Installed node commits:"
for node_dir in ComfyUI_IPAdapter_plus ComfyUI_InstantID comfyui_controlnet_aux; do
    if [ -d "$CUSTOM_NODES/$node_dir" ]; then
        commit=$(cd "$CUSTOM_NODES/$node_dir" && git rev-parse --short HEAD 2>/dev/null || echo "?")
        echo "  $node_dir @ $commit"
    fi
done
