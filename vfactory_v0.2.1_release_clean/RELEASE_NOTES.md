# Release Notes

## v0.2.1 — 2026-03-16

### Stage 1 — Backend and checkpoint policy

- Replaced `stylegan_ffhq` + `sd_xl_base_1.0` hybrid with a two-checkpoint SDXL hybrid:
  - Primary branch: `epicrealism_discovery` using EpicRealism XL (`epicrealism_xl.safetensors`) — 50%
  - Description branch: `sdxl_discovery` using RealVisXL V5.0 (`RealVisXL_V5.0_fp16.safetensors`) — 50%
- `install/install_models.sh` now downloads EpicRealism XL automatically. Install fails clearly if the download fails (EpicRealism is required for Stage 1).
- Added `EpicRealismDiscoveryBackend` subclass in `automation/character_factory/discovery_backends/sdxl_discovery.py`. Reads `epicrealism_checkpoint` from `global_config()["checkpoints"]` with fallback to the parent SDXL path.

### Stage 2 — Pose-control fix

- Extended the CV2-only bypass (which skips face-visibility scoring) from strong profile angles (yaw ≥ 75°) to `NONFRONTAL_POSE_ANGLES`: `left_three_quarter`, `right_three_quarter`, `chin_up`, `chin_down`.
- Added angle-specific face-visibility thresholds: three-quarter = 0.06, chin = 0.08.
- Fixes identity-pack images being too frontal: Blender refs for three-quarter and chin angles were being rejected by the face-visibility gate, forcing master-face fallback.

### Stage 2→3 — Identity-pack contract fix

- Stage 3 (`run-dataset-expansion`) now reads identity-pack references from `refs/identity_pack/` (flat, no recursion) instead of `generated/identity_pack/` (recursive). Stage 2 already writes canonical `.png` files there via `_sync_identity_pack_ref`.
- Fixes `Excluded reference front: non_image_file` errors caused by `collect_image_files` pruning angle-named subdirectories during recursive walk.

---

## v0.2.0 — 2026-03-15

### Package rename: `vfactory`

The CLI command and package name are now `vfactory`. Any scripts using the old `character-factory` command must be updated.

```bash
# Old
character-factory doctor
character-factory init-character ...

# New
vfactory doctor
vfactory init-character ...
```

### Phase 1 — CLI extraction

Extracted all 22 CLI subcommands from the monolithic automation script into a thin dispatch layer at `src/vfactory/cli.py`. Stage logic now lives in dedicated core modules:

- `src/vfactory/core/stage1_discovery.py` — master face discovery
- `src/vfactory/core/stage2_identity.py` — identity pack
- `src/vfactory/core/stage3_expansion.py` — dataset expansion
- `src/vfactory/core/doctor.py` — health check
- `src/vfactory/core/character_ops.py` — character init, ingest, select, review, export, validate

### Phase 2 — Consolidation

Removed orphaned code paths and archived legacy directories:

- `src/vfactory/_legacy/` — archived; was a Diffusers-backed pipeline that is no longer used
- `automation/character_factory/_v2_legacy/` — archived v2 experiment
- `automation/character_factory/v2/` — archived duplicate

Production modules in `automation/character_factory/` (`comfy.py`, `runner.py`, `scoring.py`, `discovery_backends/`, etc.) remain authoritative until the next migration phase moves them into `src/vfactory/` subpackages.

### Discovery improvements

- Default discovery mode is `hybrid`: `epicrealism_discovery` (EpicRealism XL) proposes photorealistic face candidates, `sdxl_discovery` (RealVisXL) proposes description-aligned candidates via ComfyUI, and the merged shortlist ranks concept match first, diversity second, then face quality and realism.
- Apparent-age gate added to Stage 1 shortlist scoring (default `18–30`, soft preference).

### Dataset expansion

- Expansion config moved to `configs/dataset_expansion.yaml`.
- Default preset is `baseline_clean` (full denoising, `EmptyLatentImage` txt2img).
- Available presets: `baseline_clean`, `robustness_aug`, `lower_adapter`, `alternate_checkpoint`.
- Hard-blocks when required identity-pack views are missing.
- Excludes hidden/artifact refs from identity pools.
- Records prompt blocks, policy notes, backend/VAE settings, and risk flags per sample.

### Validation

End-to-end GPU validation completed on Vast.ai RTX 4090 (see `PRODUCTION_VALIDATION.md`):

- `vfactory doctor`: 54 OK, 0 fail
- Stage 1 (hybrid discovery): PASS
- Stage 2 (identity pack, InstantID): PASS — retry logic confirmed
- Stage 3 (dataset expansion, RealVisXL): PASS — quality gate rejection confirmed

### Install hardening

- `install/start.sh` verifies pinned custom node repos, commits, and required node class names before declaring startup healthy.
- `install/install_onnxruntime.sh` removes both ORT packages, purges pip cache, reinstalls pinned GPU wheel, and fails unless `CUDAExecutionProvider` is available.
- `setup_server.sh` hard-fails if `CUDAExecutionProvider` is not available after install.
