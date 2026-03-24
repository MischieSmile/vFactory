# First Character Runbook

This is the shortest safe path for a first character using the user's 17-angle Blender refs.

## 1. Create the character

- `cd /workspace/vfactory`
- Run `vfactory doctor` first and confirm it reports EpicRealism and RealVisXL checkpoints available, InsightFace on CUDA, and no fail-level errors
- `vfactory init-character ivy --description "adult woman, editorial beauty lighting, realistic skin texture"`

Replace `ivy` and the description as needed.

## 2. Ingest the 17 Blender refs

- Put all 17 angle renders in one folder
- `vfactory ingest-blender-refs ivy /path/to/blender-17-angles`
- Check `characters/ivy/refs/blender_angles`

The scoring pipeline now uses InsightFace embeddings from the selected master face plus any Blender refs present there.

## 3. Generate master candidates

- `vfactory run-master-discovery ivy --mode hybrid --sample-count 32 --shortlist-count 8`
- Quick check: `vfactory run-master-discovery ivy --mini --mode hybrid --sample-count 8 --shortlist-count 4`
- Optional previews: `vfactory run-master-discovery ivy --mini --mode hybrid --sample-count 8 --shortlist-count 4 --with-preview`

Stage 1 discovery is an identity-discovery backend, not an early identity-lock render pass. It defaults to `hybrid` mode: `epicrealism_discovery` proposes photorealistic face candidates using EpicRealism XL, `sdxl_discovery` proposes description-aligned candidates using RealVisXL, and the merged shortlist ranks concept match before diversity, then face quality and realism. Stage 1 does not use Blender refs, InstantID, PhotoMaker, or FaceID conditioning, and only rejects catastrophic failures. Optional preview renders stay separate from shortlist selection. Discovery also applies a configurable apparent-age gate, defaulting to `18-30` as a soft preference so shortlist diversity is not destroyed by age-estimation noise.

## 4. Human checkpoint: pick the master face

- Review `characters/ivy/generated/master_face_candidates`
- Select one: `vfactory select-master ivy --file <chosen-file>.png`

Do not skip this. A weak master face makes the rest of the run worse.

## 5. Build the identity pack

- `vfactory build-identity-pack ivy`

This creates the internal identity references used by later generation stages.

## 6. Expand the dataset

- `vfactory run-dataset-expansion ivy`

If a bucket fails halfway through, rerun the same command. Completed output slots are tracked per image and skipped automatically.

## 7. Score and review

- `vfactory score ivy`
- Review the JSON scorecards in `characters/ivy/review/scorecards`
- Approve non-rejected outputs: `vfactory review ivy --auto`

`identity_score` is now driven by real InsightFace face embeddings when doctor reports scoring readiness.

## 8. Export and validate

- `vfactory export-dataset ivy`
- `vfactory validate ivy`

The final export manifest will be under `characters/ivy/dataset/manifest.json`.

## 9. If something breaks

- Run `vfactory doctor`
- Re-run the exact failed generation command first; retries are built in and completed images are preserved
- Only wipe a generated directory if you want that whole step regenerated from scratch
