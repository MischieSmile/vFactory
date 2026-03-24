# vFactory

Face-centric synthetic identity pipeline. Generates identity-consistent character datasets using a Stage 1 identity-discovery backend (EpicRealism XL + RealVisXL hybrid) plus Stage 2/3 identity-preserving generation via ComfyUI and InstantID.

## Quick Start

```bash
# Upload this folder to the server and cd into it.
# This repo is self-contained: code, configs, workflows, and install scripts live here.

# On a fresh server (Vast.ai, etc.)
cd /workspace/vfactory
bash install/setup_server.sh

# Start ComfyUI
bash install/start.sh

# Verify CLI, models, ComfyUI, CUDAExecutionProvider, and InsightFace scoring
vfactory doctor
```

If editable `pip install` is flaky on the target machine, `install/install_python.sh` repairs the
`vfactory` launcher to point at the current checkout so the repo still runs standalone.
If ONNX Runtime drifts into a bad state, `bash install/install_onnxruntime.sh` removes both ORT
packages, purges the pip cache, reinstalls the pinned GPU wheel, and fails unless
`CUDAExecutionProvider` is available.
For the recommended photoreal checkpoint, provide `REALVISXL_URL` or `REALVISXL_SOURCE` during
setup if `models/checkpoints/RealVisXL_V5.0_fp16.safetensors` is not already present. Optional controls:
`REALVISXL_FILENAME`, `REALVISXL_URL`, `REALVISXL_SHA256`, and `ALLOW_CHECKPOINT_FALLBACK=false`.
The default source is the official Hugging Face resolve URL for
[SG161222/RealVisXL_V5.0](https://huggingface.co/SG161222/RealVisXL_V5.0).
Stage 1 discovery uses EpicRealism XL as the primary backend; `install/install_models.sh` (called by `setup_server.sh`) downloads it automatically from HuggingFace. If the download fails, setup exits with an error — EpicRealism is required for Stage 1.

Operator docs:

- [Pinned environment manifest](install/environment.manifest.yaml)
- [Vast.ai operator checklist](docs/vastai-operator-checklist.md)
- [First-character runbook](docs/first-character-runbook.md)
- [Dataset expansion variation engine](docs/dataset-expansion-variation-engine.md)
- [Export readiness and A/B evaluation](docs/export-readiness-and-ab-evaluation.md)
- [Production validation status](PRODUCTION_VALIDATION.md)

## Pipeline

```
Blender angle refs → master face discovery → select master face
→ identity pack → dataset expansion → scoring → review → export → validate
```

Stage 1 defaults to `hybrid` discovery mode: `epicrealism_discovery` proposes photorealistic face candidates using EpicRealism XL, `sdxl_discovery` proposes description-aligned candidates using RealVisXL, and the merged shortlist is ranked by concept match first, diversity second, then face quality and realism. Optional Stage 1B previews remain separate from shortlist logic, and discovery includes a configurable apparent-age gate that defaults to `18–30` as a soft scoring preference.

Stage checkpoints are intentionally split: Stage 1 uses EpicRealism XL (`epicrealism_xl.safetensors`) for the primary discovery branch and RealVisXL V5.0 for the description branch. Identity-pack and dataset expansion use RealVisXL V5.0 (`RealVisXL_V5.0_fp16.safetensors`) for identity consistency and photorealism.

Dataset expansion is configured in [`configs/dataset_expansion.yaml`](configs/dataset_expansion.yaml) and writes a structured expansion manifest plus curation diagnostics.
Expansion hard-blocks when required identity-pack views are missing, excludes hidden/artifact refs from identity pools, and records prompt blocks, policy notes, backend/VAE settings, and risk flags per sample for easier debugging.

The default expansion recipe preset is `baseline_clean`, which forces full denoising for `EmptyLatentImage` txt2img. Available presets: `baseline_clean` (default LoRA training), `robustness_aug` (deliberate augmentation), `lower_adapter` (prompt-control trials), `alternate_checkpoint` (checkpoint comparisons with `--checkpoint`).

## CLI Commands

```bash
vfactory --help

# Setup
vfactory setup
vfactory doctor

# Character workflow
vfactory init-character <id> --description "..."
vfactory ingest-blender-refs <id> /path/to/refs
vfactory run-master-discovery <id> --mode hybrid --sample-count 32 --shortlist-count 8
vfactory run-master-discovery <id> --mini --mode hybrid --sample-count 8 --shortlist-count 4
vfactory run-master-discovery <id> --backend epicrealism_discovery
vfactory compare-discovery-checkpoints <id> --checkpoints epicrealism_xl.safetensors,RealVisXL_V5.0_fp16.safetensors
vfactory select-master <id> --file <chosen-file>.png
vfactory build-identity-pack <id>
vfactory run-dataset-expansion <id>
vfactory run-dataset-expansion <id> --mini --preset baseline_clean --max-samples 10 --seed-set smoke
vfactory run-dataset-expansion <id> --mini --preset robustness_aug --max-samples 10 --seed-set smoke
vfactory score <id>
vfactory review <id>
vfactory export-dataset <id>
vfactory assess-export <id>
vfactory compare-exports /path/to/old/dataset /path/to/new/dataset
vfactory init-ab-eval <id>
vfactory recommend-calibration <id> /path/to/results_template.json
vfactory validate <id>

# Full auto (stops at human checkpoints)
vfactory autopipeline <id>
```

## Folder Structure

```
characters/<id>/
├── character.yaml          # Character config
├── refs/
│   ├── blender_angles/     # Blender face-angle refs (input)
│   ├── master_face/        # Selected master face
│   ├── identity_pack/      # Identity angle references
│   └── poses/              # Pose references
├── generated/
│   ├── master_face_candidates/
│   ├── identity_pack/
│   ├── dataset_expansion/
│   └── validation/
├── review/
│   ├── scorecards/
│   └── decisions.json
├── dataset/
│   ├── train/
│   ├── val/
│   └── manifest.json
├── logs/
└── manifests/
```

## Requirements

- Python 3.11+
- ComfyUI with IPAdapter and InstantID custom nodes
- EpicRealism XL (`epicrealism_xl.safetensors`) for the primary Stage 1 discovery branch; installed automatically by `install/install_models.sh`
- RealVisXL V5.0 (`RealVisXL_V5.0_fp16.safetensors`) for the Stage 1 description branch and all Stage 2/3 generation
- CLIP model weights for concept scoring and an InsightFace `genderage` model for apparent-age gating
- GPU with 12 GB+ VRAM (24 GB recommended)

## Hardening Notes

- `bash install/start.sh` verifies pinned custom node repos, pinned commits, and required node class names before declaring startup healthy.
- Generation progress is tracked per output image in `_progress.json`, so reruns skip completed outputs.
- Dataset scoring uses InsightFace embeddings when scoring dependencies and models are ready.
- `vfactory doctor` reaches `0 fail` on a fully provisioned server. Optional Flux checkpoint warnings are expected on non-Flux installs.





  vfactory Modernization Roadmap

  ---
  1. Executive Summary

  vfactory's generative backbone is 2023-era SDXL fine-tune territory. The face quality ceiling of every SDXL model — RealVisXL, EpicRealism XL, and their kin — is fundamentally
  limited by the SDXL architecture. No amount of prompt tuning closes the gap.

  The modern generative landscape has moved. FLUX.1-dev produces skin rendering, facial texture, and face diversity that no SDXL fine-tune can match. The Stage 2 identity layer
  (InstantID) is SDXL-bound and therefore inherits the same ceiling. Stage 3 is in the same position.

  The right new direction:

  - Stage 1: Activate FLUX.1-dev as primary discovery generator. The backend class already exists in the codebase — it is wired but un-configured. This is the highest-leverage
  change in the entire roadmap.
  - Stage 2: Migrate identity preservation to PuLID-FLUX (or InfiniteYou). Demote InstantID + RealVisXL to SDXL compatibility fallback.
  - Stage 3: Migrate to FLUX.1 Kontext-dev for context-aware identity-consistent dataset expansion. The Kontext architecture is purpose-built for exactly what Stage 3 does.
  - Scoring/analysis: Keep. ArcFace and CLIP remain fit for purpose.

  The SDXL path should not be deleted — it becomes the validated fallback and a control branch for A/B comparison. Modernization happens in phases with the old path always
  available as rollback.

  ---
  2. Current Stack Classification

  Stage 1 Discovery

  ┌─────────────────────────────────────────┬─────────────────────┬──────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │                Component                │       Status        │                                                  Reason                                                  │
  ├─────────────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ RealVisXL V5.0 (primary, 70%)           │ Aging               │ Released 2023. SDXL fine-tune. Skin quality ceiling hit. Waxy/plastic bias inherent to architecture. No  │
  │                                         │                     │ path forward within SDXL.                                                                                │
  ├─────────────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ EpicRealism XL (30%)                    │ Aging               │ Same generation as RealVisXL. Stronger beauty bias. Good for identity variety within SDXL space but      │
  │                                         │                     │ contributes editorial polish problem.                                                                    │
  ├─────────────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ StyleGAN3-FFHQ (inactive)               │ Legacy              │ 2021-era GAN. No text-prompt control. Face-only, no compositing. Wired in codebase but essentially       │
  │                                         │                     │ unused.                                                                                                  │
  ├─────────────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ FluxDiscoveryBackend (present but       │ Modern — not        │ Backend class exists, prompt routing exists, FLUX template exists. Blocked only by empty                 │
  │ unconfigured)                           │ activated           │ flux_checkpoint. Ready to activate.                                                                      │
  ├─────────────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ CLIP ViT-L/14 (concept scoring)         │ Keep-for-now        │ Still widely used, adequate for concept matching. Not the tightest available but functional and          │
  │                                         │                     │ validated.                                                                                               │
  ├─────────────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ ArcFace / InsightFace (diversity        │ Modern-enough       │ Still gold standard for face identity embeddings. No meaningful replacement on the horizon. Keep.        │
  │ clustering)                             │                     │                                                                                                          │
  └─────────────────────────────────────────┴─────────────────────┴──────────────────────────────────────────────────────────────────────────────────────────────────────────┘

  Stage 2 Identity Pack

  ┌────────────────────────────────────┬──────────────────────┬───────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │             Component              │        Status        │                                                    Reason                                                     │
  ├────────────────────────────────────┼──────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ RealVisXL V5.0 (generator)         │ Aging                │ Same issue as Stage 1. SDXL ceiling. Identity conditioning helps but can't compensate for base model quality. │
  ├────────────────────────────────────┼──────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ InstantID (face ControlNet +       │ Aging-but-functional │ Released Jan 2024 for SDXL. Still works well for SDXL-based identity preservation. But it is SDXL-only —      │
  │ IPAdapter)                         │                      │ cannot migrate to FLUX without replacement.                                                                   │
  ├────────────────────────────────────┼──────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ ComfyUI_IPAdapter_plus (unified    │ Keep                 │ Best-maintained IPAdapter integration for ComfyUI. Supports FaceID. Needed for SDXL fallback path.            │
  │ loader)                            │                      │                                                                                                               │
  ├────────────────────────────────────┼──────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Blender pose reference pipeline    │ Keep                 │ Custom asset, not model-dependent. Angle-locked pose references are a structural pipeline feature that        │
  │                                    │                      │ survives the model upgrade.                                                                                   │
  └────────────────────────────────────┴──────────────────────┴───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

  Stage 3 Dataset Expansion

  ┌────────────────────────────┬────────┬────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │         Component          │ Status │                                                           Reason                                                           │
  ├────────────────────────────┼────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ RealVisXL V5.0 + IPAdapter │ Aging  │ Same limitations. SDXL-class outputs with IPAdapter face injection. Identity drift across the bucket run is a known issue. │
  ├────────────────────────────┼────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ comfy_sdxl_realvis backend │ Aging  │ Entirely SDXL-bound. No FLUX support yet.                                                                                  │
  └────────────────────────────┴────────┴────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

  Control / Pose Layer

  ┌────────────────────────┬───────────────┬───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │       Component        │    Status     │                                                      Reason                                                       │
  ├────────────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ InstantID ControlNet   │ Fallback-only │ Works for SDXL identity conditioning. Will not carry forward to FLUX. Demote to SDXL path only.                   │
  ├────────────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ comfyui_controlnet_aux │ Keep          │ Still the dominant ControlNet pre-processing library for ComfyUI. Model-agnostic. Works with FLUX ControlNet too. │
  └────────────────────────┴───────────────┴───────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

  Face Analysis / Scoring

  ┌─────────────────────────┬──────────────────────┬────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │        Component        │        Status        │                                                 Reason                                                 │
  ├─────────────────────────┼──────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ ArcFace (InsightFace)   │ Modern-enough — keep │ Best practical face embedding for identity similarity and diversity clustering. No serious challenger. │
  ├─────────────────────────┼──────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ CLIP ViT-L/14           │ Keep-for-now         │ Adequate. Consider SigLIP2 upgrade in Phase 3 if concept scoring accuracy matters.                     │
  ├─────────────────────────┼──────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ OpenCV Haar / Laplacian │ Keep                 │ Fast, reliable, no GPU dependency. Correct tool for face detection in scoring pipeline.                │
  └─────────────────────────┴──────────────────────┴────────────────────────────────────────────────────────────────────────────────────────────────────────┘

  ---
  3. Recommended Future Stack

  Layer A — Stage 1 Discovery

  Primary (Phase 1 target): FLUX.1-dev
  - The most significant skin-rendering improvement available today. Transformer-based flow matching architecture produces face texture that SDXL cannot approach. Natural
  pore-level detail, realistic asymmetry, and diverse face manifold emerge naturally without aggressive negative prompting.
  - FluxDiscoveryBackend already exists in discovery_backends/flux_discovery.py. The T5XXL + CLIP-L dual encoder prompt path is already wired in build_discovery_prompt_intent().
  Activation requires only a configured checkpoint.
  - Recommended checkpoint: flux1-dev.safetensors (Black Forest Labs official) or a portrait-tuned FLUX.1-dev fine-tune such as flux-dev-portrait-realism if available locally.
  - Settings: guidance 3.0–3.5, 28–35 steps, DPM++ or Euler flow matching sampler. No negative prompts (FLUX.1-dev does not use classifier-free guidance in the same way —
  guidance scale replaces CFG).

  Compare branch: Stable Diffusion 3.5 Large
  - Better than SDXL for skin quality, closer to FLUX.1 in photorealism. Strong alternative for comparison. MMDiT architecture. Actively maintained. Worth A/B testing against
  FLUX.1-dev for face quality and diversity before committing allocation.
  - Needs new backend class (minor, follows same pattern as FluxDiscoveryBackend).

  Fallback: RealVisXL V5.0 (current)
  - Keeps the validated pipeline intact. Demoted to fallback at 20–30% allocation while FLUX matures.

  Retire: EpicRealism XL, StyleGAN3-FFHQ
  - EpicRealism XL is a strict downgrade relative to FLUX.1-dev with higher editorial bias. No longer justified as a primary slot. Retire from hybrid allocation; keep checkpoint
  on disk for reference.
  - StyleGAN3-FFHQ: Deactivate. No practical role when FLUX.1-dev is primary.

  Layer B — Stage 2 Identity Pack

  Primary (Phase 2 target): PuLID-FLUX
  - PuLID (Pure Identity Loss) for FLUX.1 is the strongest identity preservation technique available for FLUX-family models as of 2025. It injects reference face identity into
  FLUX.1 generation with very high fidelity — significantly outperforming IPAdapter-style methods for portrait consistency across angles. ComfyUI integration exists via
  ComfyUI-PuLID-Flux.
  - Replaces InstantID + RealVisXL for Stage 2. The identity weight, adapter strength, and angle-specific tuning logic from the current identity_pack config can be adapted to
  PuLID parameters.
  - Blender pose reference pipeline remains untouched — PuLID still accepts reference images; the angle family structure stays valid.

  Compare branch: InfiniteYou (ByteDance/Meitu)
  - FLUX.1-based identity-preserving generation model trained on a large face dataset. Slightly different identity injection mechanism. Worth A/B testing against PuLID-FLUX on
  identity fidelity vs. creative variation tradeoff. May produce more stylistically interesting outputs at the cost of strict identity lock.

  Fallback: InstantID + RealVisXL (current)
  - Keep working unchanged. If Phase 2 primary fails or produces worse identity fidelity on specific edge cases (extreme profile angles, non-standard face geometry), fall back to
   this path automatically.

  Layer C — Stage 3 Dataset Expansion

  Primary (Phase 3 target): FLUX.1 Kontext-dev
  - Kontext is FLUX.1's image-to-image context-aware generation variant. It accepts a reference image and generates scene-varied outputs maintaining the subject identity without
  an external adapter — the model natively understands "keep this person, change the scene/lighting/pose." This is architecturally ideal for Stage 3's bucket-based expansion
  (portrait_clean, portrait_candid, half_body_indoor, etc.).
  - Identity consistency across a 100-image expansion dataset improves dramatically because Kontext maintains the face from the reference directly, rather than injecting face
  embeddings which can drift under high denoise strength.

  Fallback: RealVisXL V5.0 + IPAdapter (current)
  - Keep the Stage 3 SDXL path intact. Fallback to it if Kontext is unavailable, if reference-image conditioning produces artifacts on specific angles, or as a lower-GPU-memory
  alternative.

  Layer D — Pose / Control

  Keep: Blender reference pipeline. Model-agnostic. No change.
  Keep: comfyui_controlnet_aux. Works across SDXL and FLUX.
  Add for FLUX path: XLabs FLUX ControlNet (depth/canny) — for Stage 2 and Stage 3 if additional structural guidance is needed beyond Kontext's native reference conditioning.
  Demote: InstantID ControlNet — SDXL fallback path only.

  Layer E — Face Analysis / Scoring

  No changes required in Phase 1 or Phase 2. ArcFace, CLIP, and OpenCV remain the right tools.

  Phase 3 optional upgrade: Evaluate SigLIP2 (Google, 2024) as a drop-in replacement for CLIP ViT-L/14 for concept and prompt matching scoring. SigLIP2 has stronger image-text
  alignment with no additional infrastructure cost since it's available via the same HuggingFace transformers interface.

  ---
  4. Quality-First Modernization Roadmap

  Phase 1 — FLUX.1-dev in Stage 1 Discovery

  Target layer: Stage 1 discovery generation
  Timeline: Weeks 1–3 from decision
  Complexity: Low-medium (backend already wired, needs checkpoint + config)

  Model changes:
  1. Download flux1-dev.safetensors to models/checkpoints/
  2. Set flux_checkpoint: "flux1-dev.safetensors" in generation.yaml
  3. Set initial hybrid allocation: flux_discovery: 0.5, sdxl_discovery: 0.4, epicrealism_discovery: 0.1
  4. Tune flux_guidance to 3.2 as starting point (range 2.5–4.0 for face work)
  5. Update FLUX negative_template in prompt_templates (FLUX handles negative prompts differently — feed key anti-plastic terms via guidance rather than negative conditioning;
  the current template "{negative_prompt}" is correct, just verify behavior)
  6. Validate FLUX prompt via T5XXL encoding — longer, more descriptive prompts benefit FLUX more than SDXL
  7. Remove EpicRealism XL from allocation

  Expected quality gains:
  - Natural skin texture with visible pore structure without prompt engineering
  - Reduced plastic/waxy output as a baseline behavior (FLUX's training data and architecture produce this naturally)
  - More diverse face shapes and proportions across the 64-candidate run
  - Better handling of subtle asymmetry and under-eye realism

  Expected realism gains:
  - FLUX.1-dev is broadly rated 15–25% better on photorealistic face quality in community benchmarks vs. any SDXL model
  - Candid photography aesthetics emerge more naturally from the model

  Risks:
  - FLUX.1-dev is 12B parameters — slower generation than SDXL (28 steps ≈ 2–3× longer per image). Acceptable for a 64-candidate discovery batch that already runs offline.
  - FLUX.1-dev does not use negative prompts in the SDXL sense. The existing negative prompt additions in the config will route via the FLUX template, but the effect of negatives
   is significantly reduced compared to SDXL. Anti-plastic behavior comes from positive prompt design with FLUX.
  - The FluxDiscoveryBackend.availability() check raises ValueError if flux_checkpoint is empty — will cause clean failure and fallback to sdxl_discovery if not configured.
  - Current FLUX backend uses the same ComfyUI workflow runner as SDXL — the workflow file (workflows/01.json or equivalent) must support FLUX encoding nodes. Verify the workflow
   supports ClipTextEncodeFlux and the FLUX sampler.

  Rollback path: Set flux_checkpoint: "" in generation.yaml and revert hybrid_allocation to the pre-Phase-1 values. The SDXL path remains untouched throughout.

  ---
  Phase 2 — PuLID-FLUX in Stage 2 Identity Pack

  Target layer: Stage 2 identity preservation generation
  Timeline: Weeks 4–8 after Phase 1 validates
  Complexity: Medium-high (requires new ComfyUI workflow, new backend class, adapter integration)

  Model changes:
  1. Install ComfyUI-PuLID-Flux custom node
  2. Download PuLID-FLUX checkpoint (EVA-CLIP + PuLID adapter weights for FLUX.1)
  3. Build new ComfyUI workflow for Stage 2: FLUX.1-dev + PuLID face injection + Blender pose reference
  4. Implement FluxIdentityPackBackend (new backend class, parallel to current Stage 2 SDXL backend)
  5. Add routing in _resolve_checkpoint_for_stage() to select FLUX or SDXL path based on config flag
  6. Validate all angle families: frontal, three-quarter, profile — PuLID must hold identity fidelity at all critical angles
  7. Keep InstantID + RealVisXL as the active fallback, switchable via a single config field

  Expected quality gains:
  - FLUX-quality rendering in identity pack — dramatically improved skin texture, lighting response, and overall realism across all angles
  - PuLID-FLUX outperforms InstantID-SDXL on identity fidelity per published benchmarks; the face reads as the same person without the SDXL-induced softening

  Expected realism gains:
  - Identity pack images will match or exceed Stage 1 FLUX discovery quality
  - Angle-specific shots (profile, three-quarter) benefit most — SDXL struggles at strong yaw; FLUX handles it more naturally

  Risks:
  - Stage 2 has the highest identity-lock requirement in the pipeline. PuLID-FLUX identity fidelity at extreme angles (85–90° profile) must be validated against the Stage 3
  threshold before promotion to primary.
  - New ComfyUI workflow is required — cannot reuse the existing Stage 2 SDXL workflow without modification.
  - The Blender reference image routing (angle family → ref image selection) is model-agnostic and remains unchanged.

  Rollback path: Set an identity_backend: "instantid_sdxl" flag (or equivalent) in the character config or generation.yaml. The current SDXL Stage 2 path continues to run without
   modification.

  ---
  Phase 3 — FLUX.1 Kontext-dev in Stage 3 Expansion

  Target layer: Stage 3 dataset expansion
  Timeline: Weeks 8–14 after Phase 2 validates
  Complexity: Medium (Kontext follows a different generation paradigm — reference-image-to-image, not prompt-to-image with adapter)

  Model changes:
  1. Download FLUX.1 Kontext-dev checkpoint
  2. Implement FluxKontextExpansionBackend (new backend class for Stage 3)
  3. Adapt the expansion bucket system: Kontext accepts a reference image + variation prompt. Each bucket run provides the identity-pack image as the reference and the bucket's
  framing/scene/outfit/expression as the variation prompt.
  4. Tune Kontext guidance scale per bucket — portrait_clean (high guidance, 2.5–3.0) vs. walking_street (lower guidance, 2.0–2.5) for scene/pose freedom
  5. Update generation.yaml dataset_expansion section with Kontext backend and settings
  6. Keep comfy_sdxl_realvis fallback for high-angle edge cases where Kontext drifts

  Expected quality gains:
  - Native reference-image understanding means the face is preserved across the 100-image expansion without IPAdapter strength fighting against denoise strength
  - Scene diversity per bucket improves — Kontext understands "change the scene, keep the face" at an architectural level, not as a strength parameter tradeoff

  Expected realism gains:
  - All expansion images will be FLUX-quality throughout
  - Lighting and skin consistency across the full expansion dataset improves because Kontext inherits FLUX.1's rendering quality

  Risks:
  - Kontext's image-conditioning paradigm is meaningfully different from Stage 3's current prompt+IPAdapter approach. The bucket system will need adaptation rather than direct
  port.
  - Identity consistency over many generation steps can degrade at high-motion buckets (walking_street, full_body_editorial). Tune carefully or keep these specific buckets on
  SDXL fallback during validation.

  Rollback path: Keep comfy_sdxl_realvis as the active backend with a config flag. Kontext runs as an opt-in branch until fully validated.

  ---
  5. A/B Testing Plan

  Phase 1 A/B: FLUX.1-dev vs. RealVisXL vs. EpicRealism XL (Stage 1)

  What to compare: Three side-by-side Stage 1 discovery runs on the same character config with:
  - Run A: FLUX.1-dev only (flux_discovery at 100%)
  - Run B: RealVisXL only (sdxl_discovery at 100%, current promoted baseline)
  - Run C: EpicRealism XL only (epicrealism_discovery at 100%, current partner baseline)

  Hold constant:
  - Same character config with no description (pure defaults: early 20s, woman)
  - Same base seed
  - Same Stage 1 prompt policy (post current tuning session)
  - Same shortlist_count: 12
  - Same diversity_distance_threshold: 0.25
  - Same glasses weighting
  - 64 candidates per run

  Quality metrics to inspect:
  1. ArcFace diversity score — average pairwise distance among the 12 shortlisted candidates. Higher = more diverse.
  2. Photographic score distribution — mean and std of the shortlist's photographic_score. Higher mean = better rendering quality.
  3. Glasses count in shortlist — raw count of glasses-wearing candidates.
  4. Plastic/waxy face count — manual visual count of candidates that look over-smoothed or editorial.
  5. Concept match score — average CLIP concept score for the shortlist.
  6. Face family collapse — visual count of how many shortlist slots look like "the same person in different hair."

  Visual criteria that matter most (in order):
  1. Is the skin texture visibly pore-level realistic or smoothed/waxy?
  2. Does the shortlist contain 8+ visually distinct face identities?
  3. Do faces look like real candid photographs or editorial beauty shots?
  4. Are expression and lighting varied or repetitive?
  5. Is the face proportioned naturally (not over-symmetrical, not stylized)?

  Promotion threshold: FLUX.1-dev shortlist is promoted to primary default (≥50% allocation) when:
  - ≥8/12 FLUX shortlist slots rate as "visually more natural" than the corresponding quality-ranked RealVisXL slot on a manual side-by-side review
  - ArcFace diversity score is ≥ the RealVisXL baseline (parity or better)
  - Photographic score is ≥ 0.90× the RealVisXL baseline (parity or slight reduction acceptable since FLUX may score differently on colorfulness metrics)
  - Generation time is acceptable for the full 64-candidate batch on the available hardware

  Phase 2 A/B: PuLID-FLUX vs. InstantID (Stage 2, one character)

  What to compare: Same Stage 1 master face, same angle set, same prompt config.
  - Run A: PuLID-FLUX (new backend)
  - Run B: InstantID + RealVisXL (current validated path)

  Hold constant: Same master reference image. Same angle family set. Same prompt tags.

  Key visual criteria:
  1. Does the identity-pack face look like the same person as the Stage 1 master at every angle?
  2. Is skin rendering at FLUX quality or still at SDXL quality?
  3. Does the profile (90°) hold identity fidelity above the 0.35 ArcFace threshold?
  4. Is there any identity collapse (face "averages out" at extreme angles)?

  Promotion threshold: PuLID-FLUX is promoted when identity fidelity (ArcFace similarity to master reference) is ≥ InstantID baseline at frontal and three-quarter angles, and
  within 5% at profile angles.

  ---
  6. Final Recommendation

  Near-term Default Stack (Phase 1 complete)

  ┌───────────────────┬────────────────────────────────────────────┐
  │       Layer       │                   Model                    │
  ├───────────────────┼────────────────────────────────────────────┤
  │ Stage 1 primary   │ FLUX.1-dev (50% allocation)                │
  ├───────────────────┼────────────────────────────────────────────┤
  │ Stage 1 secondary │ RealVisXL V5.0 (40%)                       │
  ├───────────────────┼────────────────────────────────────────────┤
  │ Stage 1 fallback  │ EpicRealism XL (10%, demoted)              │
  ├───────────────────┼────────────────────────────────────────────┤
  │ Stage 2           │ InstantID + RealVisXL (unchanged)          │
  ├───────────────────┼────────────────────────────────────────────┤
  │ Stage 3           │ RealVisXL + IPAdapter (unchanged)          │
  ├───────────────────┼────────────────────────────────────────────┤
  │ Face scoring      │ ArcFace + CLIP ViT-L/14 (unchanged)        │
  ├───────────────────┼────────────────────────────────────────────┤
  │ Pose / control    │ Blender + InstantID ControlNet (unchanged) │
  └───────────────────┴────────────────────────────────────────────┘

  Mid-term Target Stack (Phase 2 complete)

  ┌──────────────────┬─────────────────────────────────────────────────┐
  │      Layer       │                      Model                      │
  ├──────────────────┼─────────────────────────────────────────────────┤
  │ Stage 1 primary  │ FLUX.1-dev (70% allocation)                     │
  ├──────────────────┼─────────────────────────────────────────────────┤
  │ Stage 1 fallback │ RealVisXL V5.0 (30%)                            │
  ├──────────────────┼─────────────────────────────────────────────────┤
  │ Stage 2 primary  │ PuLID-FLUX                                      │
  ├──────────────────┼─────────────────────────────────────────────────┤
  │ Stage 2 fallback │ InstantID + RealVisXL                           │
  ├──────────────────┼─────────────────────────────────────────────────┤
  │ Stage 3          │ RealVisXL + IPAdapter (transitional)            │
  ├──────────────────┼─────────────────────────────────────────────────┤
  │ Face scoring     │ ArcFace + CLIP ViT-L/14                         │
  ├──────────────────┼─────────────────────────────────────────────────┤
  │ Pose / control   │ Blender + XLabs FLUX ControlNet (for FLUX path) │
  └──────────────────┴─────────────────────────────────────────────────┘

  Long-term Target Stack (Phase 3 complete)

  ┌──────────────────┬────────────────────────────────────────┐
  │      Layer       │                 Model                  │
  ├──────────────────┼────────────────────────────────────────┤
  │ Stage 1 primary  │ FLUX.1-dev (or portrait fine-tune)     │
  ├──────────────────┼────────────────────────────────────────┤
  │ Stage 1 fallback │ RealVisXL V5.0                         │
  ├──────────────────┼────────────────────────────────────────┤
  │ Stage 2 primary  │ PuLID-FLUX                             │
  ├──────────────────┼────────────────────────────────────────┤
  │ Stage 2 fallback │ InstantID + RealVisXL                  │
  ├──────────────────┼────────────────────────────────────────┤
  │ Stage 3 primary  │ FLUX.1 Kontext-dev                     │
  ├──────────────────┼────────────────────────────────────────┤
  │ Stage 3 fallback │ RealVisXL + IPAdapter                  │
  ├──────────────────┼────────────────────────────────────────┤
  │ Face scoring     │ ArcFace + SigLIP2 (upgraded from CLIP) │
  ├──────────────────┼────────────────────────────────────────┤
  │ Pose / control   │ Blender + FLUX ControlNet              │
  └──────────────────┴────────────────────────────────────────┘

  Fallback Policy

  - Every SDXL component (RealVisXL, EpicRealism, InstantID, IPAdapter) remains installed and configured as a named fallback.
  - Fallback is triggered by: checkpoint not found, ComfyUI node missing, Phase N backend availability check fails, or explicit config override.
  - The fallback chain is never deleted — the SDXL path is the proven floor, not an obstacle.
  - EpicRealism XL stays on disk but is removed from active hybrid_allocation. It can be re-introduced for A/B testing at any time.
  - StyleGAN3-FFHQ: remove from the hybrid allocation plan entirely. Keep the checkpoint and backend class but do not include it in any active discovery run — it has no text
  prompt control and is outclassed by every modern alternative.

  The Single Most Impactful Action

  Activate the FLUX.1-dev backend that is already wired in the codebase. Set flux_checkpoint: "flux1-dev.safetensors" in generation.yaml, download the checkpoint, give it 50%
  hybrid allocation, and run a 64-candidate Stage 1 batch. The infrastructure is already there. The quality improvement on first run will be immediately visible and will make
  every subsequent roadmap decision clearer.