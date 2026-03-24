# Vast.ai Operator Checklist

Use this on a fresh Vast.ai instance before the first production run.

## 1. Base machine

- Start a Linux instance with an NVIDIA GPU and at least 12 GB VRAM.
- Mount the project at `/workspace/vfactory`.
- Keep enough disk for ComfyUI, models, outputs, and temporary retries.

## 2. Bootstrap

- `cd /workspace/vfactory`
- `bash install/setup_server.sh`
- `setup_server.sh` now hard-fails if `onnxruntime-gpu` does not expose `CUDAExecutionProvider`
- For production-ready setup, make `RealVisXL_V5.0_fp16.safetensors` available at `models/checkpoints/RealVisXL_V5.0_fp16.safetensors`
- If the installer cannot fetch RealVisXL directly, set `REALVISXL_URL` or `REALVISXL_SOURCE` before running setup
- If you want setup to stop instead of falling back, export `ALLOW_CHECKPOINT_FALLBACK=false`
- Confirm the required model files from [environment.manifest.yaml](../install/environment.manifest.yaml)

## 3. Model readiness

- Verify `models/insightface/ip-adapter-faceid-plusv2_sdxl.bin`
- Verify `models/controlnet/instant_id_controlnet.safetensors`
- Verify all five `antelopev2` `.onnx` files under `models/insightface/models/antelopev2`
- If ComfyUI lives somewhere else, export `COMFYUI_DIR` before starting

## 4. Start and verify

- `bash install/start.sh`
- The start script now fails fast if pinned custom node repos, pinned commits, or required node classes do not match
- `vfactory doctor`
- Do not start a run until doctor shows `0 fail`
- If doctor reports an ONNX Runtime package conflict or missing `CUDAExecutionProvider`, run `bash install/install_onnxruntime.sh`
- If doctor reports compatibility fallback mode, install RealVisXL at `models/checkpoints/RealVisXL_V5.0_fp16.safetensors` and rerun doctor

## 5. Character prep

- Create a character: `vfactory init-character <char_id> --description "..."`
- Copy the user's 17 Blender face-angle renders into one local directory
- Ingest them: `vfactory ingest-blender-refs <char_id> /path/to/17-angle-refs`
- Confirm they landed under `characters/<char_id>/refs/blender_angles`

## 6. Run discipline

- Keep `_progress.json` files in generated folders; they are the rerun checkpoint state
- If a generation step partially fails, rerun the same command; completed image slots are skipped
- Only delete generated files intentionally, because missing files force those slots to regenerate
- Re-run `vfactory doctor` after changing ComfyUI, models, CUDA, or Python packages
