# vFactory CLI Commands

This file is a quick reference for the main `vfactory` commands, their flags, and what each flag does.

## Setup And Health

bash install/setup_server.sh
bash install/start.sh
bash install/healthcheck.sh

### `vfactory setup`
- Description: Run the server/bootstrap setup script for ComfyUI, models, and Python dependencies.
- Flags: none

### `vfactory doctor`
- Description: Run the full environment health check for ComfyUI, checkpoint availability (EpicRealism XL + RealVisXL), custom nodes, InsightFace scoring runtime, and CUDAExecutionProvider.
- Flags: none

### `vfactory test`
- Description: Run the test suite.
- Flags:
- `--smoke`: Run the fast smoke-test subset instead of full discovery.

## Character Setup

### `vfactory init-character <id>`
- Description: Create a new character folder and config.
- Flags:
- `--description`, `-d`: Character description text.
- `--trigger`, `-t`: Trigger token to use for captions and training.

### `vfactory ingest-blender-refs <id> <refs_path>`
- Description: Copy Blender reference images into the character's `refs/blender_angles` folder.
- Flags: none

### `vfactory status <id>`
- Description: Show current pipeline status, identity-pack completion, synced refs, and whether expansion is blocked.
- Flags: none

### `vfactory list-characters`
- Description: List available characters.
- Flags: none

## Discovery And Master Selection

### `vfactory run-master-discovery <id>`
- Description: Run Stage 1 identity discovery. Defaults to `hybrid` mode, which merges `epicrealism_discovery` (EpicRealism XL) photorealistic proposals with `sdxl_discovery` (RealVisXL) description-first proposals. Keeps Stage 1 separate from identity-preserving modules. Can optionally render Stage 1B previews.
- Flags:
- `--sample-count`, `--count`, `-n`: Number of discovery candidates. `0` uses the config default.
- `--shortlist-count`: Number of candidates to keep after diversity clustering and ranking.
- `--mini`: Run a small Stage 1 discovery batch in `generated/master_face_candidates_mini/`.
- `--mode`: Discovery mode. Supported values: `diversity_first`, `description_first`, `hybrid`.
- `--backend`: Discovery backend. Supported values: `epicrealism_discovery`, `sdxl_discovery`, `flux_discovery`, `stylegan_ffhq` (legacy).
- `--with-preview`: Render optional Stage 1B previews for shortlisted identities. Preview generation is separate from core shortlist logic.
- `--checkpoint`: Override checkpoint for `epicrealism_discovery`, `sdxl_discovery`, or `flux_discovery` runs.
- `--seed`: Base seed for reproducible discovery runs.

Discovery scoring notes:
- Hybrid ranking prioritizes concept adherence before diversity, then face quality and realism.
- Discovery includes a configurable apparent-age gate, which defaults to `18-30` in `configs/generation.yaml` and is soft-scored by default unless `age_gate_hard_reject` is enabled.

Useful Stage 1 config knobs in `configs/generation.yaml`:
- `face_crop_fallback_enabled`: Auto-crop around a detected face before quality scoring when the subject is too small or off-center.
- `min_face_area_ratio`: Minimum face-area ratio that triggers the crop fallback.
- `negative_prompts`: Extra Stage 1 negative prompt clauses layered on top of the character negative prompt.

### `vfactory compare-discovery-checkpoints <id>`
- Description: Run the same Stage 1 discovery schedule across multiple checkpoints for A/B comparison on text-image discovery backends. Useful for `epicrealism_discovery`/`sdxl_discovery` checkpoint comparisons.
- Flags:
- `--checkpoints`: Comma-separated checkpoint filenames.
- `--sample-count`, `--count`, `-n`: Candidates per checkpoint. `0` uses the config default.
- `--mini`: Run the comparison in the mini A/B directory with the discovery mini count unless overridden.
- `--seed`: Shared base seed for all checkpoint runs.

### `vfactory select-master <id>`
- Description: Select the master face from shortlisted discovery candidates.
- Flags:
- `--file`, `-f`: Select a specific candidate filename instead of interactive choice.

## Identity Pack

### `vfactory build-identity-pack <id>`
- Description: Generate the required multi-angle identity-pack views.
- Flags: none

## Checkpoint Control

### `vfactory set-checkpoint <id> <checkpoint>`
- Description: Set the active checkpoint for a character.
- Flags: none

### `vfactory use-compat-checkpoint <id>`
- Description: Switch the character to the configured compatibility checkpoint.
- Flags: none

## Dataset Expansion

### `vfactory run-dataset-expansion <id>`
- Description: Generate the structured training-image expansion set.
- Flags:
- `--mini`: Run a small debug batch and write to `generated/dataset_expansion_mini/`.
- `--max-samples`: Limit planned/generated samples.
- `--profiles`: Comma-separated profile names to include.
- `--seed-set`: Named seed set, such as `smoke`, for reproducible mini runs.
- `--preset`: Expansion recipe preset. Common values: `baseline_clean`, `robustness_aug`, `lower_adapter`, `alternate_checkpoint`.
- `--checkpoint`: Override checkpoint for preset or recipe comparison runs.

## Scoring, Review, Export

### `vfactory score <id>`
- Description: Score generated images for quality, identity, and curation.
- Flags: none

### `vfactory review <id>`
- Description: Review scored images and save pass/reject decisions.
- Flags:
- `--auto`: Auto-approve all non-rejected images.

### `vfactory export-dataset <id>`
- Description: Export the final train/val dataset plus manifests and captions.
- Flags: none

### `vfactory assess-export <id>`
- Description: Generate export-readiness scoring and a readiness report.
- Flags: none

### `vfactory compare-exports <left> <right>`
- Description: Compare two exported datasets and write a comparison report.
- Flags:
- `--output-dir`: Optional destination for the comparison output.

## A/B LoRA Evaluation

### `vfactory init-ab-eval <id>`
- Description: Create the prompt grid, rubric, and result template for A/B LoRA evaluation.
- Flags:
- `--seeds`: Comma-separated seed list for the evaluation grid.
- `--output-dir`: Optional destination for the scaffold files.

### `vfactory recommend-calibration <id> <results_path>`
- Description: Generate calibration recommendations from A/B evaluation results.
- Flags:
- `--comparison`: Optional export-comparison JSON to include in the recommendation pass.

## Validation And Automation

### `vfactory validate <id>`
- Description: Run the fixed validation prompt set for a character.
- Flags: none

### `vfactory autopipeline <id>`
- Description: Run the pipeline automatically until it reaches human checkpoints.
- Flags: none
