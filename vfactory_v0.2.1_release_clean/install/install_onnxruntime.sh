#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
MANIFEST_PATH="$SCRIPT_DIR/environment.manifest.yaml"

ORT_VERSION="$(awk -F'"' '/onnxruntime-gpu:/ {print $2; exit}' "$MANIFEST_PATH")"
if [ -z "$ORT_VERSION" ]; then
    echo "ERROR: Could not read pinned onnxruntime-gpu version from $MANIFEST_PATH"
    exit 1
fi

manifest_pin() {
    local package="$1"
    awk -F'"' -v package="$package" '$1 ~ ("  " package ": ") {print $2; exit}' "$MANIFEST_PATH"
}

resolve_torch_cuda_pin() {
    local package="$1"
    python3 - "$package" <<'PY'
import importlib.metadata as metadata
import re
import sys

package = sys.argv[1].lower()
try:
    dist = metadata.distribution("torch")
except metadata.PackageNotFoundError:
    raise SystemExit(0)

for requirement in dist.requires or []:
    normalized = requirement.lower()
    if not normalized.startswith(package):
        continue
    match = re.search(r"==([0-9A-Za-z.+_-]+)", requirement)
    if match:
        print(match.group(1))
        raise SystemExit(0)
PY
}

CUDA_CUBLAS_VERSION="$(resolve_torch_cuda_pin "nvidia-cublas-cu12")"
CUDA_NVRTC_VERSION="$(resolve_torch_cuda_pin "nvidia-cuda-nvrtc-cu12")"
CUDA_RUNTIME_VERSION="$(resolve_torch_cuda_pin "nvidia-cuda-runtime-cu12")"
CUDA_CUDNN_VERSION="$(resolve_torch_cuda_pin "nvidia-cudnn-cu12")"
CUDA_CUFFT_VERSION="$(resolve_torch_cuda_pin "nvidia-cufft-cu12")"
CUDA_NVJITLINK_VERSION="$(resolve_torch_cuda_pin "nvidia-nvjitlink-cu12")"

CUDA_CUBLAS_VERSION="${CUDA_CUBLAS_VERSION:-$(manifest_pin "nvidia-cublas-cu12")}"
CUDA_NVRTC_VERSION="${CUDA_NVRTC_VERSION:-$(manifest_pin "nvidia-cuda-nvrtc-cu12")}"
CUDA_RUNTIME_VERSION="${CUDA_RUNTIME_VERSION:-$(manifest_pin "nvidia-cuda-runtime-cu12")}"
CUDA_CUDNN_VERSION="${CUDA_CUDNN_VERSION:-$(manifest_pin "nvidia-cudnn-cu12")}"
CUDA_CUFFT_VERSION="${CUDA_CUFFT_VERSION:-$(manifest_pin "nvidia-cufft-cu12")}"
CUDA_NVJITLINK_VERSION="${CUDA_NVJITLINK_VERSION:-$(manifest_pin "nvidia-nvjitlink-cu12")}"

for entry in \
    "$CUDA_CUBLAS_VERSION" \
    "$CUDA_NVRTC_VERSION" \
    "$CUDA_RUNTIME_VERSION" \
    "$CUDA_CUDNN_VERSION" \
    "$CUDA_CUFFT_VERSION" \
    "$CUDA_NVJITLINK_VERSION"
do
    if [ -z "$entry" ]; then
        echo "ERROR: Could not resolve all CUDA runtime wheel pins from torch metadata or $MANIFEST_PATH"
        exit 1
    fi
done

echo "Resetting ONNX Runtime packages..."
python3 -m pip uninstall -y onnxruntime >/dev/null 2>&1 || true
python3 -m pip uninstall -y onnxruntime-gpu >/dev/null 2>&1 || true
python3 -m pip uninstall -y \
  nvidia-cublas-cu12 \
  nvidia-cuda-runtime-cu12 \
  nvidia-cuda-nvrtc-cu12 \
  nvidia-cufft-cu12 \
  nvidia-cudnn-cu12 \
  nvidia-nvjitlink-cu12 >/dev/null 2>&1 || true

echo "Purging pip cache..."
python3 -m pip cache purge >/dev/null 2>&1 || true

echo "Installing onnxruntime-gpu==$ORT_VERSION..."
python3 -m pip install --no-cache-dir --force-reinstall "onnxruntime-gpu==$ORT_VERSION"

echo "Installing CUDA runtime wheels compatible with the current torch build..."
python3 -m pip install --no-cache-dir --force-reinstall \
  "nvidia-cublas-cu12==$CUDA_CUBLAS_VERSION" \
  "nvidia-cuda-runtime-cu12==$CUDA_RUNTIME_VERSION" \
  "nvidia-cuda-nvrtc-cu12==$CUDA_NVRTC_VERSION" \
  "nvidia-cufft-cu12==$CUDA_CUFFT_VERSION" \
  "nvidia-cudnn-cu12==$CUDA_CUDNN_VERSION" \
  "nvidia-nvjitlink-cu12==$CUDA_NVJITLINK_VERSION"

echo "Validating CUDAExecutionProvider..."
source "$SCRIPT_DIR/activate_cuda_runtime.sh"
PROJECT_ROOT="$PROJECT_ROOT" PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
python3 - <<'PY'
import ctypes
import sys

try:
    import onnxruntime as ort
except Exception as exc:
    print(f"[setup] ONNX Runtime GPU provider INVALID")
    print(f"[setup] fail: onnxruntime import failed ({exc})")
    raise SystemExit(1)

providers = list(ort.get_available_providers())
print("[setup] ONNX Runtime diagnostics")
print(f"[setup] onnxruntime version: {getattr(ort, '__version__', 'unknown')}")
print(f"[setup] onnxruntime providers: {', '.join(providers) if providers else 'none'}")
if "CUDAExecutionProvider" not in providers:
    print(f"[setup] ONNX Runtime GPU provider INVALID")
    print("[setup] fail: CUDAExecutionProvider missing from onnxruntime providers")
    raise SystemExit(1)

try:
    ort.preload_dlls()
except Exception:
    pass

try:
    ctypes.CDLL("libonnxruntime_providers_cuda.so")
except OSError:
    pass

print("[setup] ONNX Runtime GPU provider ready")
PY

echo "ONNX Runtime GPU validation passed."
