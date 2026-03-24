# Production Validation

End-to-end GPU validation completed 2026-03-15 on a Vast.ai RTX 4090 instance.

## Environment

| Item | Value |
|------|-------|
| GPU | NVIDIA RTX 4090, 24 GB VRAM |
| Python runtime | `/venv/main/bin/python3` — Python 3.12.12 |
| PyTorch | 2.10.0+cu126 |
| onnxruntime-gpu | 1.22.0 (CUDAExecutionProvider confirmed) |
| insightface | 0.7.3 |
| ComfyUI | `/workspace/ComfyUI`, port 8188 |
| CLI binary | `/venv/main/bin/vfactory` |

## Doctor Result

**54 OK, 2 warn, 0 fail**

The 2 warnings are optional Flux checkpoint (not configured — expected on non-Flux installs).

## Stage Results

### Stage 1 — Master Face Discovery

- Mode: `hybrid` (epicrealism_discovery + sdxl_discovery)
- Sample count: 4 candidates generated, 2 shortlisted
- Outputs: contact sheet + discovery manifest created
- Status: **PASS**

### Stage 2 — Identity Pack

- Backend: InstantID + ComfyUI (workflow `02_identity.json`)
- Views attempted: 10
- Views accepted: 10/10 (9 on first pass, 1 on retry)
- Retry behavior: `right_profile` failed quality gate (face_area_ratio out of range) on first attempt, passed on second run — retry logic confirmed correct
- Status: **PASS**

### Stage 3 — Dataset Expansion

- Backend: RealVisXL_V5.0_fp16.safetensors + ComfyUI IP-Adapter (workflow `03_expansion.json`)
- Run mode: `--mini --preset baseline_clean --max-samples 8`
- Images generated: 7/8
- 1 rejection: `low_light_evening_0000` — broken_crop quality gate after 3 retry attempts (expected — quality gate working correctly)
- Output dimensions: 1024×1024 PNG, 1.1–1.3 MB each (genuine GPU renders confirmed)
- Status: **PASS**

## Integration Boundary

All three integration modules confirmed working under real execution:

- `automation/character_factory/comfy.py` — `verify_runtime_requirements()` passed (all 5 required node classes present: `IPAdapterFaceID`, `IPAdapterUnifiedLoader`, `InstantIDModelLoader`, `ApplyInstantID`, `ControlNetApplyAdvanced`)
- `automation/character_factory/model_assets.py` — `sdxl_vae_paths()`, `instantid_paths()`, `models_dir()` all returned existing paths
- `automation/character_factory/runner.py` — `fill_params`, `inject_backend_prompt_encoding` importable; used correctly during Stage 2 and Stage 3

## Known Provisioning Notes

- `install_python.sh` may exit code 2 on the onnxruntime-gpu download step (283 MB wheel, default pip timeout). Fix: `pip install --timeout=300 onnxruntime-gpu==1.22.0` in `/venv/main`.
- Use `/venv/main/bin/python3` for all vfactory operations. The virtual environment must be active before running any `vfactory` commands.
- ComfyUI's `requirements.txt` installs an additional copy of torch into system Python. This is redundant but harmless.
- `score` command looks in `generated/dataset_expansion/`, not `generated/dataset_expansion_mini/`. Run expansion without `--mini` before scoring.
