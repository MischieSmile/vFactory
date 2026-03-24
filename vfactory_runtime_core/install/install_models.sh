#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
MODELS_DIR="${MODELS_DIR:-$PROJECT_ROOT/models}"

COMFYUI_DIR="${COMFYUI_DIR:-/workspace/ComfyUI}"
COMFY_MODELS="$COMFYUI_DIR/models"
GLOBAL_CONFIG="$PROJECT_ROOT/configs/global.yaml"
GENERATION_CONFIG="$PROJECT_ROOT/configs/generation.yaml"
REALVISXL_SOURCE="${REALVISXL_SOURCE:-}"
REALVISXL_STATUS_FILE="$MODELS_DIR/checkpoints/.realvisxl_install_status"
RECOMMENDED_CHECKPOINT="${RECOMMENDED_CHECKPOINT:-RealVisXL_V5.0_fp16.safetensors}"
COMPATIBILITY_CHECKPOINT="${COMPATIBILITY_CHECKPOINT:-sd_xl_base_1.0.safetensors}"
OPTIONAL_REFINER_CHECKPOINT="${OPTIONAL_REFINER_CHECKPOINT:-sd_xl_refiner_1.0.safetensors}"
REALVISXL_FILENAME="${REALVISXL_FILENAME:-$RECOMMENDED_CHECKPOINT}"
REALVISXL_URL="${REALVISXL_URL:-https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/main/RealVisXL_V5.0_fp16.safetensors}"
REALVISXL_REPO="${REALVISXL_REPO:-SG161222/RealVisXL_V5.0}"
REALVISXL_SHA256="${REALVISXL_SHA256:-}"
ALLOW_CHECKPOINT_FALLBACK="${ALLOW_CHECKPOINT_FALLBACK:-true}"
REALVISXL_LEGACY_ALIAS="realvisxl_v50.safetensors"
FLUX_CHECKPOINT="${FLUX_CHECKPOINT:-}"
FLUX_CHECKPOINT_SOURCE="${FLUX_CHECKPOINT_SOURCE:-}"
FLUX_CHECKPOINT_URL="${FLUX_CHECKPOINT_URL:-}"
FLUX_CHECKPOINT_REPO="${FLUX_CHECKPOINT_REPO:-}"
FLUX_STATUS="UNCONFIGURED"
EPICREALISM_CHECKPOINT="${EPICREALISM_CHECKPOINT:-}"
EPICREALISM_CHECKPOINT_SOURCE="${EPICREALISM_CHECKPOINT_SOURCE:-}"
EPICREALISM_CHECKPOINT_URL="${EPICREALISM_CHECKPOINT_URL:-}"
EPICREALISM_CHECKPOINT_REPO="${EPICREALISM_CHECKPOINT_REPO:-}"
EPICREALISM_STATUS="UNCONFIGURED"

if [ -f "$GLOBAL_CONFIG" ] || [ -f "$GENERATION_CONFIG" ]; then
    eval "$(
        GLOBAL_CONFIG="$GLOBAL_CONFIG" GENERATION_CONFIG="$GENERATION_CONFIG" python3 - <<'PY'
import os
import shlex
from pathlib import Path

try:
    import yaml
except Exception:
    yaml = None

def load_yaml(path_str: str) -> dict:
    path = Path(path_str)
    if yaml is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data if isinstance(data, dict) else {}

global_cfg = load_yaml(os.environ.get("GLOBAL_CONFIG", ""))
generation_cfg = load_yaml(os.environ.get("GENERATION_CONFIG", ""))
flux_source_cfg = dict((global_cfg.get("model_sources") or {}).get("flux") or {})
master_cfg = dict(generation_cfg.get("master_face_discovery") or {})

epicrealism_source_cfg = dict((global_cfg.get("model_sources") or {}).get("epicrealism_xl") or {})
epicrealism_checkpoint_name = str(
    (global_cfg.get("checkpoints") or {}).get("epicrealism_checkpoint")
    or epicrealism_source_cfg.get("filename")
    or ""
).strip()

values = {
    "FLUX_FILENAME_CONFIG": str(flux_source_cfg.get("filename") or master_cfg.get("flux_checkpoint") or "").strip(),
    "FLUX_SOURCE_CONFIG": str(flux_source_cfg.get("source") or "").strip(),
    "FLUX_URL_CONFIG": str(flux_source_cfg.get("url") or "").strip(),
    "FLUX_REPO_CONFIG": str(flux_source_cfg.get("repo") or "").strip(),
    "EPICREALISM_FILENAME_CONFIG": epicrealism_checkpoint_name,
    "EPICREALISM_URL_CONFIG": str(epicrealism_source_cfg.get("url") or "").strip(),
    "EPICREALISM_REPO_CONFIG": str(epicrealism_source_cfg.get("repo") or "").strip(),
}

for key, value in values.items():
    print(f"{key}={shlex.quote(value)}")
PY
    )"
fi

FLUX_CHECKPOINT="${FLUX_CHECKPOINT:-${FLUX_FILENAME_CONFIG:-}}"
FLUX_CHECKPOINT_SOURCE="${FLUX_CHECKPOINT_SOURCE:-${FLUX_SOURCE_CONFIG:-}}"
FLUX_CHECKPOINT_URL="${FLUX_CHECKPOINT_URL:-${FLUX_URL_CONFIG:-}}"
FLUX_CHECKPOINT_REPO="${FLUX_CHECKPOINT_REPO:-${FLUX_REPO_CONFIG:-}}"

EPICREALISM_CHECKPOINT="${EPICREALISM_CHECKPOINT:-${EPICREALISM_FILENAME_CONFIG:-}}"
EPICREALISM_CHECKPOINT_URL="${EPICREALISM_CHECKPOINT_URL:-${EPICREALISM_URL_CONFIG:-}}"
EPICREALISM_CHECKPOINT_REPO="${EPICREALISM_CHECKPOINT_REPO:-${EPICREALISM_REPO_CONFIG:-}}"

echo "Models directory: $MODELS_DIR"
echo "ComfyUI models:   $COMFY_MODELS"

mkdir -p \
    "$MODELS_DIR/checkpoints" \
    "$MODELS_DIR/vae" \
    "$MODELS_DIR/loras" \
    "$MODELS_DIR/controlnet" \
    "$MODELS_DIR/instantid" \
    "$MODELS_DIR/instantid/ControlNetModel" \
    "$MODELS_DIR/insightface" \
    "$MODELS_DIR/insightface/models/antelopev2" \
    "$MODELS_DIR/clip_vision"

RECOMMENDED_PATH="$MODELS_DIR/checkpoints/$RECOMMENDED_CHECKPOINT"
COMPATIBILITY_PATH="$MODELS_DIR/checkpoints/$COMPATIBILITY_CHECKPOINT"
REALVISXL_ALIAS_PATH="$MODELS_DIR/checkpoints/$REALVISXL_LEGACY_ALIAS"
REALVIS_READY=0
REALVIS_STATUS="MISSING"
FLUX_PATH="$MODELS_DIR/checkpoints/$FLUX_CHECKPOINT"

print_file_status() {
    local status="$1"
    local label="$2"
    local path="$3"
    local size
    size=$(stat -c%s "$path" 2>/dev/null || stat -f%z "$path")
    echo "  $label: $status"
    echo "    path: $path"
    echo "    size: $size bytes"
}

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

download_if_missing() {
    local url="$1"
    local dest="$2"
    if [ -f "$dest" ] && [ -s "$dest" ]; then
        print_file_status "FOUND" "$(basename "$dest")" "$dest"
    else
        rm -f "$dest"
        echo "  Downloading $(basename "$dest")..."
        if ! download_to_path "$url" "$dest"; then
            echo "ERROR: download failed for $url" >&2
            exit 1
        fi
        print_file_status "DOWNLOADED" "$(basename "$dest")" "$dest"
    fi
}

warn_missing_checkpoint() {
    local name="$1"
    local path="$2"
    echo "  $name: MISSING"
    echo "Expected path: $path"
}

link_model() {
    local src="$1"
    local dest_dir="$2"
    mkdir -p "$dest_dir"
    ln -sfn "$src" "$dest_dir/$(basename "$src")"
}

ensure_alias() {
    local src="$1"
    local dest="$2"
    mkdir -p "$(dirname "$dest")"
    if [ ! -e "$src" ]; then
        echo "ERROR: alias source missing: $src" >&2
        exit 1
    fi
    rm -f "$dest"
    ln -sfn "$src" "$dest"
}

verify_sha256_if_configured() {
    local path="$1"
    if [ -z "$REALVISXL_SHA256" ]; then
        return 0
    fi
    local actual
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum "$path" | awk '{print $1}')
    else
        actual=$(shasum -a 256 "$path" | awk '{print $1}')
    fi
    if [ "$actual" != "$REALVISXL_SHA256" ]; then
        echo "ERROR: SHA256 mismatch for $path" >&2
        echo "Expected: $REALVISXL_SHA256" >&2
        echo "Actual:   $actual" >&2
        exit 1
    fi
    echo "  SHA256 verified for $(basename "$path")"
}

manual_realvis_message() {
    echo "Manual step required:"
    echo "Place \`$REALVISXL_FILENAME\` at:"
    echo "$RECOMMENDED_PATH"
    echo "The environment will continue only in compatibility mode unless the checkpoint is added."
}

create_realvisxl_alias() {
    if [ "$REALVISXL_LEGACY_ALIAS" = "$RECOMMENDED_CHECKPOINT" ]; then
        return 0
    fi
    if [ ! -s "$RECOMMENDED_PATH" ]; then
        return 1
    fi
    ln -sfn "$RECOMMENDED_CHECKPOINT" "$REALVISXL_ALIAS_PATH"
    echo "  Compatibility alias: $REALVISXL_LEGACY_ALIAS -> $RECOMMENDED_CHECKPOINT"
}

install_realvisxl() {
    if [ -f "$RECOMMENDED_PATH" ] && [ -s "$RECOMMENDED_PATH" ]; then
        REALVIS_STATUS="FOUND"
        print_file_status "$REALVIS_STATUS" "$RECOMMENDED_CHECKPOINT" "$RECOMMENDED_PATH"
        verify_sha256_if_configured "$RECOMMENDED_PATH"
        create_realvisxl_alias
        return 0
    fi

    if [ -n "$REALVISXL_SOURCE" ]; then
        echo "  Copying $RECOMMENDED_CHECKPOINT from REALVISXL_SOURCE..."
        cp "$REALVISXL_SOURCE" "$RECOMMENDED_PATH"
        require_nonempty "$RECOMMENDED_PATH"
        REALVIS_STATUS="DOWNLOADED"
        print_file_status "$REALVIS_STATUS" "$RECOMMENDED_CHECKPOINT" "$RECOMMENDED_PATH"
        verify_sha256_if_configured "$RECOMMENDED_PATH"
        create_realvisxl_alias
        return 0
    fi

    if [ -n "$REALVISXL_URL" ]; then
        if [ -f "$RECOMMENDED_PATH" ]; then
            REALVIS_STATUS="FOUND"
            print_file_status "$REALVIS_STATUS" "$RECOMMENDED_CHECKPOINT" "$RECOMMENDED_PATH"
        else
            echo "  Downloading $RECOMMENDED_CHECKPOINT from $REALVISXL_URL..."
            if ! download_to_path "$REALVISXL_URL" "$RECOMMENDED_PATH"; then
                rm -f "$RECOMMENDED_PATH"
                echo "WARNING: automatic download failed for $REALVISXL_URL"
                warn_missing_checkpoint "$RECOMMENDED_CHECKPOINT" "$RECOMMENDED_PATH"
                manual_realvis_message
                return 1
            fi
            REALVIS_STATUS="DOWNLOADED"
            print_file_status "$REALVIS_STATUS" "$RECOMMENDED_CHECKPOINT" "$RECOMMENDED_PATH"
        fi
        require_nonempty "$RECOMMENDED_PATH"
        verify_sha256_if_configured "$RECOMMENDED_PATH"
        create_realvisxl_alias
        return 0
    fi

    warn_missing_checkpoint "$RECOMMENDED_CHECKPOINT" "$RECOMMENDED_PATH"
    if [ -n "$REALVISXL_REPO" ]; then
        echo "Configured source repo: $REALVISXL_REPO"
    fi
    manual_realvis_message
    return 1
}

install_flux_checkpoint() {
    if [ -z "$FLUX_CHECKPOINT" ]; then
        FLUX_STATUS="UNCONFIGURED"
        echo "  Flux checkpoint: not configured"
        return 1
    fi

    if [ -f "$FLUX_PATH" ] && [ -s "$FLUX_PATH" ]; then
        FLUX_STATUS="FOUND"
        print_file_status "$FLUX_STATUS" "$FLUX_CHECKPOINT" "$FLUX_PATH"
        return 0
    fi

    if [ -n "$FLUX_CHECKPOINT_SOURCE" ]; then
        echo "  Copying $FLUX_CHECKPOINT from FLUX_CHECKPOINT_SOURCE..."
        cp "$FLUX_CHECKPOINT_SOURCE" "$FLUX_PATH"
        require_nonempty "$FLUX_PATH"
        FLUX_STATUS="DOWNLOADED"
        print_file_status "$FLUX_STATUS" "$FLUX_CHECKPOINT" "$FLUX_PATH"
        return 0
    fi

    if [ -n "$FLUX_CHECKPOINT_URL" ]; then
        echo "  Downloading $FLUX_CHECKPOINT from $FLUX_CHECKPOINT_URL..."
        if ! download_to_path "$FLUX_CHECKPOINT_URL" "$FLUX_PATH"; then
            rm -f "$FLUX_PATH"
            FLUX_STATUS="MISSING"
            echo "WARNING: automatic download failed for $FLUX_CHECKPOINT_URL"
            warn_missing_checkpoint "$FLUX_CHECKPOINT" "$FLUX_PATH"
            if [ -n "$FLUX_CHECKPOINT_REPO" ]; then
                echo "Configured source repo: $FLUX_CHECKPOINT_REPO"
            fi
            return 1
        fi
        require_nonempty "$FLUX_PATH"
        FLUX_STATUS="DOWNLOADED"
        print_file_status "$FLUX_STATUS" "$FLUX_CHECKPOINT" "$FLUX_PATH"
        return 0
    fi

    FLUX_STATUS="MISSING"
    warn_missing_checkpoint "$FLUX_CHECKPOINT" "$FLUX_PATH"
    if [ -n "$FLUX_CHECKPOINT_REPO" ]; then
        echo "Configured source repo: $FLUX_CHECKPOINT_REPO"
    fi
    return 1
}

install_epicrealism_checkpoint() {
    if [ -z "$EPICREALISM_CHECKPOINT" ]; then
        EPICREALISM_STATUS="UNCONFIGURED"
        echo "  EpicRealism XL checkpoint: not configured (optional)"
        return 1
    fi

    local EPICREALISM_PATH="$MODELS_DIR/checkpoints/$EPICREALISM_CHECKPOINT"

    if [ -f "$EPICREALISM_PATH" ] && [ -s "$EPICREALISM_PATH" ]; then
        EPICREALISM_STATUS="FOUND"
        print_file_status "$EPICREALISM_STATUS" "$EPICREALISM_CHECKPOINT" "$EPICREALISM_PATH"
        return 0
    fi

    if [ -n "$EPICREALISM_CHECKPOINT_SOURCE" ]; then
        echo "  Copying $EPICREALISM_CHECKPOINT from EPICREALISM_CHECKPOINT_SOURCE..."
        cp "$EPICREALISM_CHECKPOINT_SOURCE" "$EPICREALISM_PATH"
        require_nonempty "$EPICREALISM_PATH"
        EPICREALISM_STATUS="DOWNLOADED"
        print_file_status "$EPICREALISM_STATUS" "$EPICREALISM_CHECKPOINT" "$EPICREALISM_PATH"
        return 0
    fi

    if [ -n "$EPICREALISM_CHECKPOINT_URL" ]; then
        echo "  Downloading $EPICREALISM_CHECKPOINT from $EPICREALISM_CHECKPOINT_URL..."
        if ! download_to_path "$EPICREALISM_CHECKPOINT_URL" "$EPICREALISM_PATH"; then
            rm -f "$EPICREALISM_PATH"
            EPICREALISM_STATUS="MISSING"
            echo "WARNING: automatic download failed for $EPICREALISM_CHECKPOINT_URL"
            warn_missing_checkpoint "$EPICREALISM_CHECKPOINT" "$EPICREALISM_PATH"
            if [ -n "$EPICREALISM_CHECKPOINT_REPO" ]; then
                echo "Configured source repo: $EPICREALISM_CHECKPOINT_REPO"
            fi
            return 1
        fi
        require_nonempty "$EPICREALISM_PATH"
        EPICREALISM_STATUS="DOWNLOADED"
        print_file_status "$EPICREALISM_STATUS" "$EPICREALISM_CHECKPOINT" "$EPICREALISM_PATH"
        return 0
    fi

    EPICREALISM_STATUS="MISSING"
    echo "ERROR: $EPICREALISM_CHECKPOINT is configured but no source is available." >&2
    echo "  Set EPICREALISM_CHECKPOINT_URL or EPICREALISM_CHECKPOINT_SOURCE to provide a source." >&2
    if [ -n "$EPICREALISM_CHECKPOINT_REPO" ]; then
        echo "  Source repo: $EPICREALISM_CHECKPOINT_REPO" >&2
    fi
    echo "  Expected path: $EPICREALISM_PATH" >&2
    return 1
}

echo ""
echo "=== Checkpoints ==="
if install_realvisxl; then
    REALVIS_READY=1
fi
printf '%s\n' "$REALVIS_STATUS" >"$REALVISXL_STATUS_FILE"

# sd_xl_base_1.0 is a compatibility fallback only — only download when RealVisXL is unavailable.
# If RealVisXL is present (the recommended path), skip this download to save ~6.5 GB.
if [ ! -s "$RECOMMENDED_PATH" ]; then
    echo "  RealVisXL not found — downloading sd_xl_base compatibility fallback..."
    download_if_missing \
        "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors" \
        "$COMPATIBILITY_PATH"
else
    echo "  Skipping sd_xl_base_1.0 (RealVisXL present — no fallback needed)"
fi

install_flux_checkpoint || true
install_epicrealism_checkpoint || {
    if [ "$EPICREALISM_STATUS" != "UNCONFIGURED" ]; then
        echo "ERROR: EpicRealism XL installation failed (status: $EPICREALISM_STATUS). Stage 1 discovery cannot use the two-checkpoint hybrid." >&2
        exit 1
    fi
}

if [ -f "$MODELS_DIR/checkpoints/$OPTIONAL_REFINER_CHECKPOINT" ]; then
    echo "  $OPTIONAL_REFINER_CHECKPOINT — exists"
else
    echo "  $OPTIONAL_REFINER_CHECKPOINT — optional, not installed"
fi

echo ""
echo "=== SDXL VAE ==="
download_if_missing \
    "https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl.vae.safetensors" \
    "$MODELS_DIR/vae/sdxl.vae.safetensors"
ensure_alias "$MODELS_DIR/vae/sdxl.vae.safetensors" "$MODELS_DIR/vae/sdxl_vae.safetensors"

echo "=== InstantID Models ==="
download_if_missing \
    "https://huggingface.co/InstantX/InstantID/resolve/main/ip-adapter.bin" \
    "$MODELS_DIR/instantid/ip-adapter.bin"
ensure_alias "$MODELS_DIR/instantid/ip-adapter.bin" "$MODELS_DIR/instantid/ip-adapter_instant_id.bin"
ensure_alias "$MODELS_DIR/instantid/ip-adapter.bin" "$MODELS_DIR/insightface/ip-adapter_instant_id.bin"

download_if_missing \
    "https://huggingface.co/InstantX/InstantID/resolve/main/ControlNetModel/config.json" \
    "$MODELS_DIR/instantid/ControlNetModel/config.json"

download_if_missing \
    "https://huggingface.co/InstantX/InstantID/resolve/main/ControlNetModel/diffusion_pytorch_model.safetensors" \
    "$MODELS_DIR/instantid/ControlNetModel/diffusion_pytorch_model.safetensors"
ensure_alias \
    "$MODELS_DIR/instantid/ControlNetModel/diffusion_pytorch_model.safetensors" \
    "$MODELS_DIR/controlnet/instant_id_controlnet.safetensors"

echo ""
echo "=== IP-Adapter FaceID ==="
download_if_missing \
    "https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sdxl.bin" \
    "$MODELS_DIR/insightface/ip-adapter-faceid-plusv2_sdxl.bin"

download_if_missing \
    "https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sdxl_lora.safetensors" \
    "$MODELS_DIR/loras/ip-adapter-faceid-plusv2_sdxl_lora.safetensors"

download_if_missing \
    "https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors" \
    "$MODELS_DIR/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"

echo ""
echo "=== Antelopev2 (InsightFace analysis model) ==="
ANTE_DIR="$MODELS_DIR/insightface/models/antelopev2"
if [ -f "$ANTE_DIR/1k3d68.onnx" ] && [ -f "$ANTE_DIR/2d106det.onnx" ] && [ -f "$ANTE_DIR/genderage.onnx" ] && [ -f "$ANTE_DIR/glintr100.onnx" ] && [ -f "$ANTE_DIR/scrfd_10g_bnkps.onnx" ]; then
    echo "  antelopev2 — exists"
else
    ZIP_PATH="$MODELS_DIR/insightface/models/antelopev2.zip"
    download_if_missing \
        "https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip" \
        "$ZIP_PATH"
    rm -rf "$ANTE_DIR"
    mkdir -p "$ANTE_DIR"
    unzip -oq "$ZIP_PATH" -d "$ANTE_DIR"
    if [ -d "$ANTE_DIR/antelopev2" ]; then
        mv "$ANTE_DIR/antelopev2"/* "$ANTE_DIR/"
        rmdir "$ANTE_DIR/antelopev2"
    fi
fi

echo ""
echo "=== Symlinks to ComfyUI ==="
if [ -d "$COMFY_MODELS" ]; then
    if [ -f "$RECOMMENDED_PATH" ]; then
        link_model "$RECOMMENDED_PATH" "$COMFY_MODELS/checkpoints"
    fi
    if [ -s "$COMPATIBILITY_PATH" ]; then
        link_model "$COMPATIBILITY_PATH" "$COMFY_MODELS/checkpoints"
    fi
    if [ -f "$FLUX_PATH" ] && [ -s "$FLUX_PATH" ]; then
        link_model "$FLUX_PATH" "$COMFY_MODELS/checkpoints"
    fi
    if [ -n "$EPICREALISM_CHECKPOINT" ] && [ -f "$MODELS_DIR/checkpoints/$EPICREALISM_CHECKPOINT" ] && [ -s "$MODELS_DIR/checkpoints/$EPICREALISM_CHECKPOINT" ]; then
        link_model "$MODELS_DIR/checkpoints/$EPICREALISM_CHECKPOINT" "$COMFY_MODELS/checkpoints"
    fi
    link_model "$MODELS_DIR/vae/sdxl.vae.safetensors" "$COMFY_MODELS/vae"
    link_model "$MODELS_DIR/controlnet/instant_id_controlnet.safetensors" "$COMFY_MODELS/controlnet"
    link_model "$MODELS_DIR/instantid/ip-adapter.bin" "$COMFY_MODELS/instantid"
    link_model "$MODELS_DIR/instantid/ip-adapter_instant_id.bin" "$COMFY_MODELS/instantid"
    link_model "$MODELS_DIR/insightface/ip-adapter-faceid-plusv2_sdxl.bin" "$COMFY_MODELS/ipadapter"
    link_model "$MODELS_DIR/loras/ip-adapter-faceid-plusv2_sdxl_lora.safetensors" "$COMFY_MODELS/loras"
    link_model "$MODELS_DIR/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors" "$COMFY_MODELS/clip_vision"
    ln -sfn "$MODELS_DIR/insightface" "$COMFY_MODELS/insightface"
    echo "Symlinks created."
else
    echo "ComfyUI not found at $COMFYUI_DIR — skipping symlinks"
fi

echo ""
echo "=== Verification ==="
# Compatibility checkpoint is optional when RealVisXL is present
if [ ! -s "$RECOMMENDED_PATH" ]; then
    require_nonempty "$COMPATIBILITY_PATH"
fi
require_nonempty "$MODELS_DIR/vae/sdxl.vae.safetensors"
require_nonempty "$MODELS_DIR/controlnet/instant_id_controlnet.safetensors"
require_nonempty "$MODELS_DIR/instantid/ip-adapter.bin"
require_nonempty "$MODELS_DIR/instantid/ControlNetModel/config.json"
require_nonempty "$MODELS_DIR/instantid/ControlNetModel/diffusion_pytorch_model.safetensors"
require_nonempty "$MODELS_DIR/insightface/ip-adapter-faceid-plusv2_sdxl.bin"
require_nonempty "$MODELS_DIR/loras/ip-adapter-faceid-plusv2_sdxl_lora.safetensors"
require_nonempty "$MODELS_DIR/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
for onnx in 1k3d68.onnx 2d106det.onnx genderage.onnx glintr100.onnx scrfd_10g_bnkps.onnx; do
    require_nonempty "$ANTE_DIR/$onnx"
done

echo ""
echo "=== Checkpoint Summary ==="
if [ "$REALVIS_READY" -eq 1 ]; then
    echo "  Recommended checkpoint $RECOMMENDED_CHECKPOINT: $REALVIS_STATUS"
    echo "  Effective default checkpoint: $RECOMMENDED_CHECKPOINT"
else
    echo "  Recommended checkpoint $RECOMMENDED_CHECKPOINT: MISSING"
    echo "  Expected path: $RECOMMENDED_PATH"
    if [ "$ALLOW_CHECKPOINT_FALLBACK" = "true" ]; then
        echo "  Mode: compatibility-fallback"
        echo "  Falling back to compatibility checkpoint: $COMPATIBILITY_CHECKPOINT"
    else
        echo "  Compatibility fallback is disabled."
        manual_realvis_message
        exit 1
    fi
    echo "  Effective default checkpoint: $COMPATIBILITY_CHECKPOINT"
fi
if [ -f "$COMPATIBILITY_PATH" ] && [ -s "$COMPATIBILITY_PATH" ]; then
    echo "  Compatibility checkpoint $COMPATIBILITY_CHECKPOINT: FOUND"
else
    echo "  Compatibility checkpoint $COMPATIBILITY_CHECKPOINT: MISSING"
fi
if [ -n "$FLUX_CHECKPOINT" ]; then
    if [ -f "$FLUX_PATH" ] && [ -s "$FLUX_PATH" ]; then
        echo "  Flux checkpoint $FLUX_CHECKPOINT: $FLUX_STATUS"
    else
        echo "  Flux checkpoint $FLUX_CHECKPOINT: $FLUX_STATUS"
        echo "  Expected path: $FLUX_PATH"
    fi
else
    echo "  Flux checkpoint: UNCONFIGURED"
fi
if [ -n "$EPICREALISM_CHECKPOINT" ]; then
    echo "  EpicRealism XL checkpoint $EPICREALISM_CHECKPOINT: $EPICREALISM_STATUS"
    if [ "$EPICREALISM_STATUS" = "MISSING" ]; then
        echo "  Expected path: $MODELS_DIR/checkpoints/$EPICREALISM_CHECKPOINT"
    fi
else
    echo "  EpicRealism XL checkpoint: UNCONFIGURED"
fi

echo ""
echo "Models setup complete."
