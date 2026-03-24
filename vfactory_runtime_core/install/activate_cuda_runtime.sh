#!/usr/bin/env bash
set -euo pipefail

CUDA_LIB_PATHS="$(python3 - <<'PY'
import site
from pathlib import Path

paths = []
for base in site.getsitepackages():
    root = Path(base) / "nvidia"
    if not root.exists():
        continue
    for name in ("cublas", "cuda_runtime", "cuda_nvrtc", "cufft", "cudnn"):
        lib_dir = root / name / "lib"
        if lib_dir.exists():
            paths.append(str(lib_dir))
print(":".join(paths))
PY
)"

if [ -n "${CUDA_LIB_PATHS:-}" ]; then
    export LD_LIBRARY_PATH="${CUDA_LIB_PATHS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
