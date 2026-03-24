#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/activate_cuda_runtime.sh"

STYLEGAN_REPO_URL="${STYLEGAN3_REPO_URL:-https://github.com/NVlabs/stylegan3.git}"
STYLEGAN_COMMIT="${STYLEGAN3_COMMIT:-c233a919a6faee6e36a316ddd4eddababad1adf9}"
STYLEGAN_REPO_DIR="${STYLEGAN3_REPO_DIR:-external/stylegan3}"
STYLEGAN_MODEL_URL="${STYLEGAN3_MODEL_URL:-https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-r-ffhq-1024x1024.pkl}"
STYLEGAN_MODEL_PATH="${STYLEGAN3_MODEL_PATH:-models/stylegan3/stylegan3-r-ffhq-1024x1024.pkl}"
STYLEGAN_MODEL_FILENAME="${STYLEGAN3_MODEL_FILENAME:-stylegan3-r-ffhq-1024x1024.pkl}"

case "$STYLEGAN_REPO_DIR" in
    /*) ;;
    *) STYLEGAN_REPO_DIR="$PROJECT_ROOT/$STYLEGAN_REPO_DIR" ;;
esac

case "$STYLEGAN_MODEL_PATH" in
    /*) ;;
    *) STYLEGAN_MODEL_PATH="$PROJECT_ROOT/$STYLEGAN_MODEL_PATH" ;;
esac

download_to_path() {
    local url="$1"
    local path="$2"
    local part_path="${path}.part"
    mkdir -p "$(dirname "$path")"
    rm -f "$part_path"
    if command -v curl >/dev/null 2>&1; then
        curl -L --retry 3 --retry-delay 2 --fail --output "$part_path" "$url"
    else
        wget --tries=3 --waitretry=2 -O "$part_path" "$url"
    fi
    if [ ! -s "$part_path" ]; then
        rm -f "$part_path"
        return 1
    fi
    mv "$part_path" "$path"
}

require_nonempty() {
    local path="$1"
    if [ ! -s "$path" ]; then
        echo "ERROR: required file missing or empty: $path" >&2
        exit 1
    fi
}

patch_stylegan_custom_ops() {
    local custom_ops_path="$STYLEGAN_REPO_DIR/torch_utils/custom_ops.py"
    if [ ! -f "$custom_ops_path" ]; then
        echo "ERROR: StyleGAN3 custom_ops.py missing at $custom_ops_path" >&2
        exit 1
    fi
    CUSTOM_OPS_PATH="$custom_ops_path" python3 - <<'PY'
import os
import re
from pathlib import Path

path = Path(os.environ["CUSTOM_OPS_PATH"])
text = path.read_text(encoding="utf-8")
updated = text

updated, count_cached = re.subn(
    r"(?P<indent>\s*)torch\.utils\.cpp_extension\.load\(\s*name=module_name,\s*build_directory=cached_build_dir,\s*"
    r"verbose=verbose_build,\s*sources=cached_sources,\s*\*\*build_kwargs\)",
    r"\g<indent>module = torch.utils.cpp_extension.load(name=module_name, build_directory=cached_build_dir, "
    r"verbose=verbose_build, sources=cached_sources, **build_kwargs)",
    updated,
    count=1,
)
updated, count_direct = re.subn(
    r"(?P<indent>\s*)torch\.utils\.cpp_extension\.load\(\s*name=module_name,\s*verbose=verbose_build,\s*"
    r"sources=sources,\s*\*\*build_kwargs\)",
    r"\g<indent>module = torch.utils.cpp_extension.load(name=module_name, verbose=verbose_build, "
    r"sources=sources, **build_kwargs)",
    updated,
    count=1,
)
updated, count_import = re.subn(
    r"(?m)^(?P<indent>\s*)module = importlib\.import_module\(module_name\)\s*$",
    r"\g<indent>assert module is not None",
    updated,
    count=1,
)

if count_cached == 0 or count_direct == 0 or count_import == 0:
    raise SystemExit(
        f"Failed to patch StyleGAN3 custom_ops.py cleanly at {path} "
        f"(cached={count_cached}, direct={count_direct}, import={count_import})"
    )

if updated != text:
    path.write_text(updated, encoding="utf-8")
PY
}

verify_stylegan_runtime() {
    STYLEGAN_REPO_DIR="$STYLEGAN_REPO_DIR" python3 - <<'PY'
import os
import sys
from pathlib import Path

repo_dir = Path(os.environ["STYLEGAN_REPO_DIR"]).resolve()
sys.path.insert(0, str(repo_dir))

from torch_utils.ops import bias_act, filtered_lrelu, upfirdn2d

for module in (bias_act, upfirdn2d, filtered_lrelu):
    init = getattr(module, "_init", None)
    if callable(init):
        init()

print("StyleGAN3 custom CUDA ops verified.")
PY
}

echo "=== StyleGAN3 FFHQ Setup ==="
echo "Repo:  $STYLEGAN_REPO_URL"
echo "Pin:   $STYLEGAN_COMMIT"
echo "Dir:   $STYLEGAN_REPO_DIR"
echo "Model: $STYLEGAN_MODEL_PATH"

if [ -d "$STYLEGAN_REPO_DIR/.git" ]; then
    echo "Updating existing StyleGAN3 checkout..."
    git -C "$STYLEGAN_REPO_DIR" fetch --quiet origin
else
    echo "Cloning StyleGAN3..."
    rm -rf "$STYLEGAN_REPO_DIR"
    mkdir -p "$(dirname "$STYLEGAN_REPO_DIR")"
    git clone "$STYLEGAN_REPO_URL" "$STYLEGAN_REPO_DIR"
fi
git -C "$STYLEGAN_REPO_DIR" checkout --quiet "$STYLEGAN_COMMIT"

echo "Applying StyleGAN3 custom-op compatibility patch..."
patch_stylegan_custom_ops

echo "Installing StyleGAN3 inference dependencies..."
python3 -m pip install --no-cache-dir --upgrade click requests tqdm pyspng ninja imageio imageio-ffmpeg

if [ -f "$STYLEGAN_REPO_DIR/requirements.txt" ]; then
    python3 -m pip install --no-cache-dir -r "$STYLEGAN_REPO_DIR/requirements.txt"
fi

if [ -f "$STYLEGAN_MODEL_PATH" ] && [ -s "$STYLEGAN_MODEL_PATH" ]; then
    echo "StyleGAN3 FFHQ weights already present."
else
    echo "Downloading StyleGAN3 FFHQ weights..."
    rm -f "$STYLEGAN_MODEL_PATH"
    download_to_path "$STYLEGAN_MODEL_URL" "$STYLEGAN_MODEL_PATH"
fi

require_nonempty "$STYLEGAN_REPO_DIR/gen_images.py"
require_nonempty "$STYLEGAN_MODEL_PATH"

echo "Verifying StyleGAN3 custom CUDA ops..."
verify_stylegan_runtime

echo "StyleGAN3 FFHQ setup complete."
