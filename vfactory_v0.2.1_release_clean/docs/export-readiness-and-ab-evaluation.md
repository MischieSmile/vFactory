# Export Readiness And A/B Evaluation

This guide covers the last-mile evaluation loop for SDXL subject LoRA datasets:

1. export a dataset
2. assess export readiness
3. compare an old export and a new export
4. run a controlled A/B LoRA evaluation
5. turn outcomes into threshold and planning changes

## Readiness Before Training

Use the readiness report after `export-dataset`.

Outputs:

- `characters/<id>/dataset/readiness.json`
- `characters/<id>/dataset/readiness.md`

The readiness score is an operator aid, not a ground-truth quality metric.

It summarizes:

- exported count
- selected/accepted yield
- regime coverage
- scarcity patterns
- overrepresentation warnings
- caption uniqueness
- caption field coverage
- split quality
- identity-anchor quality
- heuristic impact frequency
- training-risk notes

### How To Interpret It

- `ready`
  - good sign, but still verify manually and with A/B evaluation
- `review_recommended`
  - training can still be useful, but inspect warnings first
- `not_ready`
  - usually means either weak yield, strong regime concentration, or split/caption issues

### What Matters Most

- identity-anchor quality should be stable
- training-risk notes should be understandable and not dominated by one regime
- captions should not collapse into a few repeated strings
- split quality should be acceptable for the dataset size

## Compare Two Exports Before Training

Use export comparison when you have an older export and a newer export for the same subject.

Outputs:

- `export_comparison.json`
- `export_comparison.md`

The comparison focuses on:

- counts
- readiness score delta
- regime coverage deltas
- caption uniqueness delta
- split quality deltas
- training-risk note changes

Use it to decide whether the newer dataset is worth an A/B training run.

## Standard A/B LoRA Evaluation

The pipeline now writes an evaluation scaffold:

- `prompt_grid.json`
- `results_template.json`
- `rubric.md`
- `workflow.md`

The prompt grid covers:

- close portrait
- selfie
- low-light
- phone-like
- indoor candid
- environmental portrait
- full body
- side angle / pose variance

The same seeds should be used for LoRA A and LoRA B.

### Fair A/B Rules

- same base checkpoint
- same sampler
- same steps
- same CFG
- same resolution
- same negative prompt
- same seeds
- same LoRA weight policy

### Review Criteria

- identity retention
- glasses stability
- promptability across regimes
- low-light robustness
- full-body fidelity
- environment recall
- image diversity
- overfit symptoms

## Calibration Feedback Loop

After filling `results_template.json`, run calibration recommendations.

The recommendation layer is directional, not authoritative.

It maps signals like:

- weak low-light recall
- full-body regression
- selfie drift
- overfit toward clean close portraits
- poor caption variety

to likely knobs to inspect:

- `planning.regime_targets`
- `planning.cross_axis_quotas`
- `balancing.special_mins`
- `balancing.special_caps`
- `validation.review_minimum`
- `validation.soft_penalties`
- `validation.heuristics`
- caption field coverage

## Small Dataset Guidance

Small builds are usually 32-48 accepted/exported images.

For small builds:

- do not chase perfect regime symmetry
- preserve identity and regime breadth first
- allow some unmet split constraints
- consider a smaller or simpler validation split
- inspect quota adaptation and scarcity warnings closely

Priority order for tiny builds:

1. stable identity
2. captions with enough variation signal
3. at least some selfie / phone-like / low-light / wider-framing coverage
4. avoid one-regime domination
5. only then worry about neat ratio matching

## Recommended Workflow

1. `vfactory run-dataset-expansion <id>`
2. `vfactory score <id>`
3. inspect curation diagnostics
4. `vfactory export-dataset <id>`
5. `vfactory assess-export <id>`
6. if comparing versions: `vfactory compare-exports <old_dataset_path> <new_dataset_path>`
7. `vfactory init-ab-eval <id>`
8. train LoRA A and LoRA B with the same recipe
9. fill the A/B results template
10. `vfactory recommend-calibration <id> <results_template.json>`

## Human Judgment Still Required

The pipeline can now surface better evidence, but it still cannot decide:

- whether a borderline sample is artistically or semantically useful
- whether a training tradeoff is acceptable for your prompt goals
- whether a heuristic warning is tolerable for a specific subject
- whether a readiness delta will translate into a better LoRA in practice
