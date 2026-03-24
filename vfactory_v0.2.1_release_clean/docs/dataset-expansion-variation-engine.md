# Dataset Expansion Variation Engine

The dataset expansion stage is now a production-oriented curriculum builder for subject LoRA training, not a folder-of-prompts loop.

## Goals

- Keep facial identity stable across the full dataset.
- Intentionally cover orthogonal scene variation before spending budget on stochastic expansion.
- Preserve structured metadata from planning through export.
- Make validator behavior calibratable instead of opaque.
- Export captions and splits that improve downstream SDXL LoRA usefulness.

## System Design

### Planner

File: `automation/character_factory/dataset_expansion.py`

Responsibilities:

- Load `configs/dataset_expansion.yaml`.
- Build a coverage-first plan from:
  - enabled profiles
  - axis option matrices
  - regime targets
  - cross-axis quotas
  - controlled imperfections
- Reuse existing manifest state so reruns backfill scarcity instead of restarting from zero.
- Persist a manifest-first contract before and during generation.

Important planner behavior:

- Every planned sample is traceable through:
  - `sample_id`
  - `plan_index`
  - `axes`
  - `flags`
  - `quota_matches`
  - `planning_scores`
  - `prompt_blocks`
  - `generation_params`
  - `caption_blueprint`
- Coverage pressure is applied before random variation:
  - per-profile deficits
  - per-axis minimum deficits
  - regime target deficits
  - cross-axis quota deficits
- Scarcity-aware backfill uses existing generated records from `expansion_manifest.json`.

### Generation

Current backend: `ComfyWorkflowBackend`

- Uses the existing ComfyUI workflow `03_dataset_expansion.json`.
- Writes structured job metadata into generation runs.
- Preserves resumability by merging new generation output into the existing manifest.

Backend extension point:

- Future backends only need to satisfy the `GenerationBackend` protocol.
- SDXL is the current target; backend assumptions stay isolated from the planner and curator.

### Curator

File: `automation/character_factory/dataset_curation.py`

Responsibilities:

- Build identity anchors from:
  - master face refs
  - approved photoreal identity-pack refs
- Score every generated sample.
- Separate:
  - hard-gate validation failures
  - review flags
  - soft penalties
  - balancing exclusions
- Produce calibration-friendly diagnostics.

Validator structure:

- Hard gates:
  - identity drift
  - face visibility failure
  - photographic failure
  - blur failure
  - severe contrast failure
  - severe plastic skin
  - severe glasses drift
  - severe facial geometry failure
  - AI-look only when corroborated by other low-naturalness signals
- Soft penalties:
  - configurable per metric
  - duplicate/background/pose similarity soft hits
  - AI-look soft penalty when the heuristic is not corroborated strongly enough for a hard gate
- Selection is separate from validation:
  - `decision` is validator output
  - `selection_status` is balance output
  - `selected_for_dataset` is final curation output

Calibration outputs:

- `accepted`
- `borderline_accepted`
- `borderline_rejected`
- `hard_rejected`
- `false_reject_review`

### Exporter

File: `automation/character_factory/exporter.py`

Responsibilities:

- Prefer curated `selected_for_dataset` items.
- Re-run balancing over the approved pool for export-size control.
- Build train/val with split-aware regime stratification.
- Write sidecar captions and dataset manifest metadata.

## Planner, Curator, Exporter Interaction

```mermaid
flowchart TD
  A["dataset_expansion.yaml"] --> B["VariationPlanner"]
  B --> C["expansion_manifest.json"]
  C --> D["Generator Backend"]
  D --> E["generated samples + manifest metadata"]
  E --> F["Curator / validators"]
  F --> G["curation_manifest.json"]
  G --> H["Exporter"]
  H --> I["dataset/train + dataset/val + captions + manifest"]
```

The contract between stages is intentionally metadata-first:

- Planner defines what should vary.
- Generation records what was attempted.
- Curator records what passed, what is borderline, and why.
- Exporter only consumes curated metadata plus final split rules.

## Config Guide

Primary config:

- `configs/dataset_expansion.yaml`

Main sections:

- `render_defaults`
  - backend generation defaults
- `planning`
  - coverage-first knobs
  - regime targets
  - cross-axis quotas
  - combo repetition limits
- `identity`
  - identity lock phrases
  - caption identity tags
  - anchor weighting for master refs vs identity-pack refs
- `prompt_blocks`
  - realism texture block
  - artifact suppression block
- `profiles`
  - high-level regime priors and per-profile overrides
- `axes`
  - orthogonal variation options
- `imperfections`
  - controlled real-world variance
- `validation`
  - hard thresholds
  - review thresholds
  - soft penalties
  - similarity thresholds
  - calibration settings
- `balancing`
  - cluster caps
  - per-profile minima
  - per-axis minima/caps
  - special regime minima/caps
  - split stratification axes
- `captions`
  - trigger handling
  - core identity tags
  - variable axis list

Recommended operator knobs to tune first:

- `planning.regime_targets`
- `validation.hard_reject`
- `validation.review_minimum`
- `validation.soft_penalties`
- `balancing.axis_value_caps`
- `balancing.special_mins`
- `balancing.special_caps`

## Validator Explanation Guide

Identity anchoring:

- The curator builds a reference embedding from master refs plus only the identity-pack refs that clear minimum identity/photographic/visibility checks.
- This prevents synthetic or poor identity-pack angles from dominating the anchor.

Similarity logic:

- Exact or near-exact duplicates hard reject.
- Background or pose similarity only hard reject when multiple axes line up strongly.
- Partial similarity becomes a soft penalty so useful regime variation is preserved.

AI-look logic:

- AI-look is intentionally not trusted as a hard gate on its own.
- It hard rejects only when paired with stronger corroborating failures such as plastic-skin or facial-geometry collapse.

## Calibration Workflow

1. Run expansion and curation.
2. Open `generated/dataset_expansion/diagnostics/report.md`.
3. Review:
   - rejection histogram
   - selection histogram
   - calibration bucket counts
   - missing regime report
   - prompt block usage
4. Inspect contact sheets:
   - accepted
   - borderline accepted
   - borderline rejected
   - hard rejected
   - false reject review
5. If validators are overfiring:
   - relax `review_minimum` first
   - reduce `validation.soft_penalties`
   - only then relax hard thresholds
6. If the dataset is narrow:
   - increase `planning.regime_targets`
   - raise `balancing.special_mins`
   - widen profile axis allowances
7. Re-run expansion to fill scarcity, then curate again.

Threshold tuning guidance:

- Start by inspecting `threshold_sensitivity` and `heuristic_effects`.
- If many rejected samples are near the hard threshold:
  - relax review thresholds first
  - then reduce soft penalty weights
  - only then move hard thresholds
- If many valuable low-light or phone-like samples are being pushed out:
  - adjust `validation.heuristics.low_light_*_relaxation`
  - adjust `validation.heuristics.phone_*_relaxation`
- If visible-hand samples are being over-penalized:
  - reduce `validation.heuristics.hand_quality_soft_penalty_weight`
  - do not convert it into a hard gate without empirical evidence

Balance exclusion interpretation:

- `balance_excluded` means the sample was valid, but not needed in the final mix.
- `cluster_overflow` means the sample was too similar to already selected cluster members.
- `balance_cap:*` means the sample was valid but a regime cap was already saturated.
- These are curation/selection signals, not validation failures.

Scarcity warning interpretation:

- Missing regime warnings mean the selected set is below configured minima.
- Adapted planner minima mean the requested target was impossible for the current planned size.
- Unfillable quota warnings mean no realistic schedule can satisfy the requested quota under the active matrix/config.

## Operator Workflow

1. Plan / generate:
   - `vfactory run-dataset-expansion <char_id>`
2. Curate:
   - `vfactory score <char_id>`
3. Inspect diagnostics:
   - `characters/<char_id>/generated/dataset_expansion/diagnostics/report.md`
4. Tune config thresholds or regime targets.
5. Re-run expansion for scarcity backfill.
6. Re-run curation.
7. Export:
   - `vfactory export-dataset <char_id>`
8. Train and compare:
   - compare promptability
   - compare identity stability
   - compare regime recall
   - compare overfit symptoms

Suggested first-pass calibration for a new subject:

1. Generate with the default production config.
2. Review accepted, borderline accepted, borderline rejected, and false-reject contact sheets.
3. Adjust only review thresholds and soft penalties on the first pass.
4. Re-run generation if scarcity warnings or accepted-yield shortfall remain.
5. Only move hard reject thresholds after one review pass confirms systematic over-rejection.

Small vs medium dataset guidance:

- Small build: 32-48 accepted images
  - prioritize identity strength and regime breadth over neat ratio matching
  - accept more valid-but-imperfect phone/low-light samples
  - expect unmet split constraints and watch `yield_summary`
- Medium build: 72-96 accepted images
  - enforce more of the configured minima/caps
  - use scarcity warnings to fill missing regimes before export
  - compare train/val split drift more strictly

## Execution Safety

Expansion preflight now blocks early when required identity-pack views are missing. By default it uses the configured identity-pack angle list and treats directories that only contain `_progress.json` as incomplete, not good-enough.

Reference discovery now excludes hidden directories, notebook checkpoint folders, temp files, and non-image artifacts before any identity pool is built. Excluded paths are reported in CLI output and preflight diagnostics so operators can see exactly what was ignored and why.

Prompt assembly is intentionally simpler:

- identity block appears once and strips camera/style phrases from `positive_prompt_base`
- framing, camera, lighting, environment, wardrobe, quality, and imperfections are separate prompt blocks
- each sample gets one quality mode: `clean_train`, `candid_train`, `phone_train`, or `low_light_train`
- clean portrait and extreme close-up profiles add composition-safe hints rather than piling on more identity clauses
- backend settings, prompt blocks, and policy notes are written into the expansion manifest for debugging

Backend safety:

- expansion records checkpoint, backend name, decode mode, and effective VAE choice in the planning report
- if an fp16 SDXL checkpoint is used without an explicit VAE override, the run emits a warning instead of silently hiding the decode risk
- `decode_mode: require_explicit_vae` can be used to fail fast when you want a fully explicit SDXL decode path

Smoke-test workflow:

- `vfactory test --smoke`
- `FAST_TESTS=1 vfactory test`

## Diagnostics Reference

Primary outputs:

- `generated/dataset_expansion/expansion_manifest.json`
- `review/scorecards/*.json`
- `review/curation_manifest.json`
- `generated/dataset_expansion/diagnostics/report.json`
- `generated/dataset_expansion/diagnostics/report.md`
- `generated/dataset_expansion/diagnostics/calibration/*.json`
- contact sheets in `generated/dataset_expansion/diagnostics/`

Key questions the diagnostics should answer:

- What regimes are overrepresented?
- What regimes are missing?
- Which validators are firing most often?
- Are rejected samples mostly hard failures or borderline cases?
- Are captions unique and complete enough?
- Are train and val close in regime distribution?

Dataset readiness checklist for SDXL subject LoRA:

- Identity anchor stats look healthy and identity similarity is not narrowly concentrated on borderline values.
- Caption uniqueness is high enough that captions are not collapsing to a few repeated strings.
- The selected set is not dominated by close portraits or plain-wall clean DSLR frames.
- Low-light, phone-like, and at least some broader framing regimes are present.
- `training_risk_notes` is short and understandable rather than dominated by one regime warning.
- Export split report does not show large unmet constraints for the main conditioning axes.

## Extension Points

- Add a new backend by implementing `GenerationBackend`.
- Add new axes in config without changing planner code.
- Swap heuristics for learned validators while preserving the same decision fields.
- Add model-specific exporter logic later without changing planning or curation contracts.
