# VFactory Pipeline v2 — Research & Architecture Document

> **ARCHIVED:** This is the pre-implementation design document for the v2 rebuild. The pipeline described here has since been implemented and iterated on. Current authoritative state is in `src/vfactory/`, `automation/character_factory/`, and `configs/`. For current checkpoint policy, see `configs/global.yaml` and `RELEASE_NOTES.md`. For current CLI commands, see `docs/cli-command-flags.md`.

> **Purpose:** Redesign the e-influencer dataset generation pipeline based on current research.
> Strip over-engineering. Make each stage debuggable, testable, and independent.

---

## Executive Summary — What's Wrong with v1

| Problem | Root cause |
|---|---|
| `cli.py` = 174 KB, `discovery.py` = 85 KB | Too many code paths: StyleGAN3 + FLUX + SDXL discovery backends, hybrid allocation, preview rendering |
| Bugs cascade across stages | Tight coupling — scoring, curation, expansion, runner all share complex state |
| Hard to debug | One enormous CLI file; no clear boundary between "generate image" and "evaluate image" |
| Identity drift in expansion | IPAdapter FaceID alone at low weight (0.46) is too loose for identity lock |

**Recommendation: Rebuild from scratch** with a lean 3-stage pipeline. Salvage the ComfyUI client (`comfy.py`), InsightFace scoring logic, and the YAML config structure. Delete everything else.

---

## Technology Stack — Research Summary

### Checkpoint Selection

| Checkpoint | Best for | Notes |
|---|---|---|
| **RealVisXL V5.0 fp16** | Faces, skin texture, editorial portraits | Community consensus: best SDXL model for people. Sharp facial details, natural skin, expressive eyes. Use for **all 3 stages**. |
| epiCRealism XL | Overall photorealism | Excellent texture depth, but RealVisXL is better specifically for face identity work |
| Juggernaut XL v9 | Versatility, hands | Good fallback. Less face-specialized than RealVisXL |
| CyberRealistic XL | Faces, cinema | Strong face rendering but less community tooling |

**Decision: Use RealVisXL V5.0 fp16 as the single checkpoint for all stages.** One checkpoint = fewer variables = easier debugging. No StyleGAN3, no FLUX, no SDXL base — just one proven realism model.

### Identity Preservation Technology

| Technology | Identity Accuracy | Speed | VRAM | Best for |
|---|---|---|---|---|
| **PuLID** | Highest (best fidelity) | Slowest (25-40% slower) | 10GB+ | Stage 2 (identity lock) where accuracy is critical |
| **InstantID** | High (balanced) | Medium | 8-10GB | Stage 3 (dataset expansion) — good balance of identity + prompt flexibility |
| **IPAdapter FaceID** | Moderate | Fastest | 8GB | Stage 1 filtering only (not generation) |

**Decision for each stage:**
- **Stage 1:** No identity module needed (txt2img only, we're discovering new faces)
- **Stage 2:** **PuLID** (FLUX-based) or **InstantID + ControlNet** (SDXL-based). PuLID gives highest identity fidelity but needs FLUX. Since we're on SDXL/RealVisXL, use **InstantID** with high weight (0.80-0.85) + ControlNet for structural guidance from Blender refs
- **Stage 3:** **InstantID** at moderate weight (0.65-0.75) for identity preservation with more prompt freedom

### Emerging Alternative: Qwen Image Edit

Qwen Image Edit (2025) is a newer approach that can generate consistent character datasets from a single reference image. It uses instruction-based editing ("change pose to 3/4 view", "put in a cafe") rather than adapter-based conditioning.

**Pros:** Better consistency reported, handles pose transfer natively, auto-captioning for LoRA training.
**Cons:** Requires 20GB+ VRAM (FP8) or 40GB+ (BF16), still maturing, less control over fine details.

**Verdict:** Worth monitoring but not ready to replace the InstantID/ControlNet pipeline for production-quality identity lock. Consider as a Stage 3 expansion tool in future.

---

## Stage 1: MasterFace Discovery

### Goal
Generate 12-18 diverse, realistic biometric-style face photos of fictional people matching the user's description (age, gender, ethnicity, hair, etc.). User picks one as the "master face."

### What "biometric-style" means
- Frontal face, neutral expression
- No sunglasses, no heavy makeup, no hands on face
- Clear visibility of: eyes, nose, mouth, jawline, ears
- Uniform/simple background
- Like a passport photo but with slightly more natural lighting

### Technology
- **Checkpoint:** RealVisXL V5.0 fp16
- **Method:** Plain txt2img (no identity modules — we're creating new faces)
- **Resolution:** 1024×1024
- **Sampler:** DPM++ 2M Karras
- **Steps:** 28-30
- **CFG:** 5.0-5.5

### Prompt Construction
```
Template:
"photorealistic passport-style portrait photo of a {age} year old {gender} {ethnicity_hint},
{hair_description}, {eye_color}, natural skin texture, neutral expression,
looking directly at camera, centered face, simple neutral background,
natural soft lighting, 85mm portrait lens, sharp focus on eyes,
realistic pores, subtle facial asymmetry"

Negative:
"illustration, cartoon, anime, painting, sketch, 3d render, CGI, doll, figurine,
mannequin, multiple people, sunglasses, heavy makeup, hands on face, mask,
hat covering face, side profile, blurry, low quality, watermark,
overly smooth skin, plastic skin, waxy skin, airbrushed"
```

### Variation Strategy
Instead of complex bucket-based prompt composition, use a simple variation list:

```yaml
variations:
  hair_styles: ["short textured hair", "shoulder-length wavy hair", "long straight hair", "bob haircut", "hair tied back"]
  hair_colors: ["black", "dark brown", "light brown", "auburn", "dark blonde"]
  expressions: ["neutral expression", "subtle smile"]  # Keep minimal for biometric
  lighting: ["soft window light", "overcast daylight", "gentle studio light"]
```

Generate by randomly combining one from each list. 18 images = 18 random combinations + different seeds.

### Scoring System — LOOSE

The goal is to filter out clearly broken images, not to be picky.

| Check | Threshold | Action |
|---|---|---|
| Face detected | Yes/No | **REJECT** if no face detected |
| Face count | == 1 | **REJECT** if multiple faces |
| Face area ratio | > 0.10 of image | **REJECT** if face too small |
| Age estimate (InsightFace genderage) | 18-30 | **REJECT** if outside range |
| Blur score (Laplacian variance) | > 100 | **REJECT** if too blurry |
| Side profile detection (yaw > 45°) | < 45° | **REJECT** if extreme profile |
| Realism check (photographic_score via CLIP) | > 0.20 | **REJECT** if looks like drawing/cartoon |

**No ranking. No shortlisting. Just pass/reject.** All passed images go to the user for selection.

### Output
- `characters/{id}/generated/masterface_candidates/` — all passed images
- `characters/{id}/generated/masterface_candidates/_rejected/` — failed images with reason
- Contact sheet of all passed candidates for easy selection

---

## Stage 2: Identity Lock (Blender Reference Poses)

### Goal
Take the selected master face and generate the same person from 17 different angles/expressions matching the Blender mannequin references. These become the "identity pack" — the ground truth for this character.

### Why This Matters
The identity pack is the anchor for all future generation. If identity drifts here, it drifts everywhere. This stage must be **strict**.

### Technology
- **Checkpoint:** RealVisXL V5.0 fp16
- **Identity Module:** InstantID (weight 0.80-0.85)
  - Uses InsightFace face embedding from master face
  - Uses ControlNet for spatial/structural guidance from Blender refs
- **ControlNet:** InstantID ControlNet + optional OpenPose/depth from Blender refs
- **Resolution:** 1024×1024
- **Sampler:** DPM++ 2M Karras
- **Steps:** 35-40 (higher than Stage 1 for quality)
- **CFG:** 5.5-6.0

### How InstantID Works Here
1. Extract face embedding from master face using InsightFace
2. Load Blender reference image for target pose
3. Extract facial keypoints/structure from Blender ref via ControlNet
4. Generate: InstantID provides identity, ControlNet provides pose, prompt provides realism

### Prompt Construction
```
Template per angle:
"photorealistic portrait photo of the same person, {angle_description},
natural skin texture, realistic pores, subtle facial asymmetry,
natural hair texture, soft natural lighting, simple neutral background,
sharp focus, 85mm portrait lens, DSLR photo quality"

Negative:
"illustration, cartoon, anime, painting, sketch, 3d render, CGI, doll,
figurine, mannequin, different person, identity change, plastic skin,
waxy skin, airbrushed, blurry, deformed face, extra fingers"
```

### Blender Reference Mapping (17 actual files from `identity_ref/`)
```yaml
identity_pack_angles:
  # Yaw rotations (horizontal head turn)
  - name: "yaw_0"
    ref: "yaw_0.png"
    description: "looking directly at camera, frontal view"
  - name: "yaw_plus_15"
    ref: "yaw_plus_15.png"
    description: "head turned slightly right about 15 degrees"
  - name: "yaw_plus_30"
    ref: "yaw_plus_30.png"
    description: "head turned right about 30 degrees, three-quarter view"
  - name: "yaw_plus_45"
    ref: "yaw_plus_45.png"
    description: "head turned right about 45 degrees"
  - name: "yaw_plus_60"
    ref: "yaw_plus_60.png"
    description: "head turned right about 60 degrees, near profile"
  - name: "yaw_plus_75"
    ref: "yaw_plus_75.png"
    description: "head turned right about 75 degrees"
  - name: "yaw_plus_90"
    ref: "yaw_plus_90.png"
    description: "full right side profile view"
  - name: "yaw_minus_15"
    ref: "yaw_minus_15.png"
    description: "head turned slightly left about 15 degrees"
  - name: "yaw_minus_30"
    ref: "yaw_minus_30.png"
    description: "head turned left about 30 degrees, three-quarter view"
  - name: "yaw_minus_45"
    ref: "yaw_minus_45.png"
    description: "head turned left about 45 degrees"
  - name: "yaw_minus_60"
    ref: "yaw_minus_60.png"
    description: "head turned left about 60 degrees, near profile"
  - name: "yaw_minus_75"
    ref: "yaw_minus_75.png"
    description: "head turned left about 75 degrees"
  - name: "yaw_minus_90"
    ref: "yaw_minus_90.png"
    description: "full left side profile view"
  # Pitch rotations (vertical head tilt)
  - name: "pitch_plus_10"
    ref: "pitch_plus_10.png"
    description: "chin tilted slightly upward"
  - name: "pitch_plus_20"
    ref: "pitch_plus_20.png"
    description: "chin tilted upward"
  - name: "pitch_minus_10"
    ref: "pitch_minus_10.png"
    description: "chin tilted slightly downward, looking up"
  - name: "pitch_minus_20"
    ref: "pitch_minus_20.png"
    description: "chin tilted downward, looking up"
```

### Crop & Alignment
All identity pack images must be cropped to the **same bounding box ratio** as the Blender references. This means:
- Same head position in frame
- Same crop margins
- Same resolution

### Scoring System — STRICT

| Check | Threshold | Action |
|---|---|---|
| Face detected | Yes | **REJECT + RETRY** if no face |
| Identity similarity (InsightFace cosine) | **> 0.55** | **REJECT + RETRY** if below |
| Face area ratio | > 0.15 | **REJECT + RETRY** |
| Pose match (estimated yaw/pitch vs Blender ref) | < 15° deviation | **REJECT + RETRY** |
| Blur score | > 150 | **REJECT + RETRY** |
| Eye color consistency | Visual check (manual) | Flag for review |
| Skin tone consistency | Histogram correlation > 0.7 | **FLAG** if below |

**Retry logic:** Each angle gets up to 3 generation attempts with increasing CFG (+0.5 per retry) and InstantID weight (+0.05 per retry). If all 3 fail, flag for manual intervention.

### Identity Similarity Explained
Using InsightFace ArcFace embeddings:
- Extract 512-d embedding from master face
- Extract 512-d embedding from generated image
- Compute cosine similarity
- **> 0.55** = same person (research-backed threshold from FLUXSynID paper: ArcFace threshold 0.423 for FMR 0.1%, we use stricter)
- This catches: wrong face shape, wrong nose, wrong eye spacing, different person entirely

### Output
- `characters/{id}/refs/identity_pack/` — all 17 passed identity images
- `characters/{id}/refs/identity_pack/_failed/` — failed attempts with scores
- Identity scorecard JSON with all similarity scores

---

## Stage 3: Dataset Expansion

### Goal
Generate 40-60 diverse training images of the character in various poses, outfits, lighting, environments, and framings — suitable for LoRA training. Identity must stay consistent but with natural variation.

### Technology
- **Checkpoint:** RealVisXL V5.0 fp16
- **Identity Module:** InstantID (weight 0.65-0.75, lower than Stage 2 for more prompt freedom)
- **Reference Pool:** Mix of master face + identity pack images (randomly selected per generation)
- **Resolution:** 1024×1024
- **Sampler:** DPM++ 2M Karras
- **Steps:** 28-30
- **CFG:** 4.8-5.2
- **Denoise:** 1.0 (txt2img with identity conditioning, NOT img2img)

### Dataset Composition
Based on LoRA training best practices (research consensus: 20-30 minimum, 40-60 optimal):

```yaml
dataset_buckets:
  portrait_close:        # tight face crop
    count: 8
    framing: "close-up portrait, head and neck visible"
    identity_weight: 0.72

  portrait_shoulders:    # head + shoulders
    count: 8
    framing: "head and shoulders portrait"
    identity_weight: 0.70

  half_body:             # waist up
    count: 10
    framing: "waist-up portrait"
    identity_weight: 0.65

  full_body:             # full body visible
    count: 8
    framing: "full body photo"
    identity_weight: 0.60

  selfie:                # phone selfie style
    count: 6
    framing: "smartphone selfie, chest up"
    identity_weight: 0.68

  seated:                # sitting poses
    count: 5
    framing: "seated waist-up photo"
    identity_weight: 0.65

  walking:               # movement/street
    count: 5
    framing: "walking street candid, three-quarter or full body"
    identity_weight: 0.58
```

**Total: 50 images** (oversample to ~75, score and keep best 50)

### Prompt Composition
Each image gets a prompt assembled from random selections:

```yaml
prompt_pools:
  camera_angle:
    - "eye-level camera"
    - "slight high angle"
    - "slight low angle"
    - "three-quarter angle"

  lens:
    - "85mm portrait lens"
    - "50mm lens"
    - "35mm lens"
    - "smartphone camera"

  lighting:
    - "soft window daylight"
    - "overcast outdoor light"
    - "warm indoor ambient light"
    - "cafe interior light"
    - "sunset golden hour light"
    - "studio softbox light"
    - "neon/street light at night"

  environment:
    - "apartment interior"
    - "cafe interior"
    - "urban sidewalk"
    - "park"
    - "office"
    - "bedroom"
    - "city street at dusk"
    - "rooftop"
    - "library"
    - "restaurant"

  outfit:
    - "black fitted top"
    - "oversized hoodie"
    - "leather jacket"
    - "simple knitwear"
    - "casual streetwear"
    - "simple dress"
    - "tank top"
    - "blazer and shirt"

  expression:
    - "neutral expression"
    - "soft smile"
    - "thoughtful look"
    - "confident direct gaze"
    - "candid mid-thought"
    - "slight smirk"
    - "relaxed look"

  posture:
    - "relaxed natural posture"
    - "leaning against wall"
    - "arms crossed"
    - "hand in pocket"
    - "sitting casually"
    - "walking naturally"
    - "looking over shoulder"
```

```
Prompt template:
"photorealistic {framing} of the same person, {posture}, {expression},
wearing {outfit}, {environment}, {lighting}, {camera_angle}, {lens},
natural skin texture, realistic details, sharp focus"

Negative:
"illustration, cartoon, anime, painting, sketch, 3d render, CGI,
doll, mannequin, different person, identity change, duplicate person,
plastic skin, airbrushed, blurry, deformed, extra limbs, bad hands"
```

### Scoring System — MEDIUM

Between Stage 1 (loose) and Stage 2 (strict).

| Check | Threshold | Action |
|---|---|---|
| Face detected | Yes | **REJECT** if no face found |
| Identity similarity (InsightFace cosine) | **> 0.42** | **REJECT** if below |
| Face area ratio (depends on bucket) | portrait > 0.12, half_body > 0.06, full_body > 0.03 | **REJECT** if too small |
| Blur score | > 80 | **REJECT** if too blurry |
| Age estimate | 18-32 (slightly wider than Stage 1) | **FLAG** if outside |
| Duplicate detection (cosine between generated images) | < 0.92 | **REJECT** if too similar to existing |
| Prompt adherence (CLIP score) | > 0.18 | **FLAG** if low (don't hard reject) |

### Diversity Enforcement
- Track which prompt combinations have been used
- Ensure no two images in the final dataset share the same (environment + outfit + expression) combination
- At least 3 different lighting conditions represented
- At least 4 different environments
- All bucket quotas must be met before export

### Output
- `characters/{id}/generated/dataset_expansion/` — all generated images
- `characters/{id}/generated/dataset_expansion/_rejected/` — failed + reason
- `characters/{id}/dataset/train/` — final curated set
- `characters/{id}/dataset/manifest.json` — metadata for each image (prompt, scores, bucket)

---

## Scoring Implementation Detail

### InsightFace Setup
```python
# Single shared analyzer instance
from insightface.app import FaceAnalysis

app = FaceAnalysis(
    name="antelopev2",
    allowed_modules=["detection", "recognition", "genderage"],
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
app.prepare(ctx_id=0, det_size=(640, 640))
```

### Core Scoring Function
```python
def score_image(image_path, master_embedding, stage, bucket=None):
    """
    Returns: {
        "passed": bool,
        "face_detected": bool,
        "face_count": int,
        "identity_score": float,   # cosine similarity to master
        "blur_score": float,       # Laplacian variance
        "face_area_ratio": float,
        "age_estimate": int,
        "gender_estimate": str,
        "reject_reasons": [],
        "flags": []
    }
    """
```

### Thresholds by Stage
```yaml
scoring:
  stage_1_discovery:
    identity_score: null          # not applicable (no master yet)
    blur_min: 100
    face_area_min: 0.10
    age_range: [18, 30]
    max_yaw: 45
    photographic_min: 0.20

  stage_2_identity_lock:
    identity_score_min: 0.55
    blur_min: 150
    face_area_min: 0.15
    pose_deviation_max: 15        # degrees from Blender ref
    retries: 3
    retry_cfg_bump: 0.5
    retry_weight_bump: 0.05

  stage_3_expansion:
    identity_score_min: 0.42
    blur_min: 80
    face_area_min_portrait: 0.12
    face_area_min_halfbody: 0.06
    face_area_min_fullbody: 0.03
    age_range: [18, 32]
    duplicate_threshold: 0.92
```

---

## Simplified Code Architecture

### File Structure (target)
```
automation/
  character_factory/
    __init__.py
    cli.py              # ~200 lines. Just CLI commands, delegates to pipeline.
    pipeline.py          # ~300 lines. Orchestrates stages 1→2→3.
    stage1_discovery.py  # ~200 lines. MasterFace generation + loose scoring.
    stage2_identity.py   # ~250 lines. Identity lock with Blender refs.
    stage3_expansion.py  # ~250 lines. Dataset expansion.
    scoring.py           # ~150 lines. Shared scoring functions.
    comfy_client.py      # ~150 lines. ComfyUI API wrapper (salvage from v1).
    config.py            # ~100 lines. YAML config loader.
    models.py            # ~50 lines.  Pydantic models for character, scores.
configs/
  pipeline.yaml          # Single config file. All stages.
workflows/
  01_discovery.json      # ComfyUI workflow: plain txt2img
  02_identity.json       # ComfyUI workflow: InstantID + ControlNet
  03_expansion.json      # ComfyUI workflow: InstantID
```

**Total Python: ~1,650 lines** vs v1's ~600KB+ of Python. That's roughly **10x smaller**.

### Key Design Principles
1. **Each stage is one file, one function.** `run_stage1(character_id)` → generates images, scores, saves.
2. **No inheritance, no abstract backends, no plugin system.** Just functions.
3. **One checkpoint, one identity module.** No backend switching.
4. **Config is flat.** One YAML file with three sections.
5. **Scoring is a pure function.** Takes image path + thresholds → returns dict.
6. **Progress is a JSON file.** Each stage writes `_progress.json` listing completed images.
7. **Errors are logged, not swallowed.** If ComfyUI fails, the error is printed and the image is skipped.

---

## ComfyUI Workflow Details

### Workflow 01 — Discovery (Plain txt2img)
```
CheckpointLoaderSimple → KSampler → VAEDecode → SaveImage
                       ↗
CLIPTextEncode (positive) 
CLIPTextEncode (negative)
EmptyLatentImage (1024×1024)
```
No identity modules. No adapters. Pure text-to-image.

### Workflow 02 — Identity Lock (InstantID + ControlNet)
```
CheckpointLoaderSimple ──→ KSampler → VAEDecode → SaveImage
                          ↗
InstantIDModelLoader ──→ ApplyInstantID ──→ (patches model)
InstantIDFaceAnalysis ──→ (extracts face from master)
LoadImage (blender_ref) ──→ (ControlNet guidance)
CLIPTextEncode (positive)
CLIPTextEncode (negative)
EmptyLatentImage (1024×1024)
```

### Workflow 03 — Expansion (InstantID, lighter)
Same as Workflow 02 but with lower InstantID weight and no Blender refs as ControlNet input.
Instead, identity pack images are used as the face reference.

---

## Required Models & Downloads

| Model | Purpose | Path | Source |
|---|---|---|---|
| RealVisXL V5.0 fp16 | Base checkpoint (all stages) | `models/checkpoints/RealVisXL_V5.0_fp16.safetensors` | [HuggingFace](https://huggingface.co/SG161222/RealVisXL_V5.0) |
| InstantID ip-adapter | Identity injection | `models/instantid/ip-adapter.bin` | [HuggingFace](https://huggingface.co/InstantX/InstantID) |
| InstantID ControlNet | Structural guidance | `models/controlnet/instant_id_controlnet.safetensors` | [HuggingFace](https://huggingface.co/InstantX/InstantID) |
| antelopev2 | Face analysis (InsightFace) | `models/insightface/models/antelopev2/` | [InsightFace](https://github.com/deepinsight/insightface) |

### ComfyUI Custom Nodes Required
- **ComfyUI_InstantID** — `cubiq/ComfyUI_InstantID`
- **ComfyUI_IPAdapter_plus** — `cubiq/ComfyUI_IPAdapter_plus` (dependency of InstantID)
- **comfyui_controlnet_aux** — `Fannovel16/comfyui_controlnet_aux` (pose estimation)

---

## Implementation Plan

### Phase 1 — Foundation (Day 1-2)
1. Create `configs/pipeline.yaml` — single flat config
2. Create `comfy_client.py` — salvage from v1's `comfy.py`
3. Create `scoring.py` — pure scoring functions with InsightFace
4. Create `models.py` — Pydantic data models
5. Create `config.py` — simple YAML loader

### Phase 2 — Stage 1 Discovery (Day 2-3)
1. Create `stage1_discovery.py`
2. Create `workflows/01_discovery.json`
3. Test: generate 18 faces, score, filter
4. Verify scoring thresholds are loose enough

### Phase 3 — Stage 2 Identity Lock (Day 3-5)
1. Create `stage2_identity.py`
2. Create `workflows/02_identity.json` (InstantID + ControlNet)
3. Map Blender references to angle configs
4. Test: generate 17 angle images, strict scoring
5. Tune InstantID weight for best identity preservation

### Phase 4 — Stage 3 Expansion (Day 5-7)
1. Create `stage3_expansion.py`
2. Create `workflows/03_expansion.json`
3. Implement prompt composition from pools
4. Implement diversity enforcement
5. Test: generate 75 images, score, curate to 50

### Phase 5 — CLI & Integration (Day 7-8)
1. Create `cli.py` — thin Typer wrapper
2. Create `pipeline.py` — orchestrator
3. End-to-end test: init → discover → select → identity lock → expand → export

---

## LoRA Training Notes (Post-Pipeline)

Once the dataset is generated, for training a LoRA:

| Parameter | SDXL | Flux |
|---|---|---|
| Images needed | 40-60 | 20-30 |
| Network rank | 16-32 | 16-32 |
| Steps | 800-1200 | 800-1200 |
| Learning rate | 1e-4 to 2e-4 | 1e-4 to 5e-4 |
| Resolution | 1024×1024 | 1024×1024 |
| Batch size | 4-8 | 4-8 |

The pipeline should produce images that are:
- All 1024×1024 or larger
- Diverse across angle, framing, lighting, environment
- Not near-duplicates
- All clearly the same person
- Properly captioned (filename includes bucket + prompt metadata)

---

## Comparison: v1 vs v2

| Aspect | v1 (current) | v2 (proposed) |
|---|---|---|
| Python LOC | ~600KB / ~15,000+ lines | ~1,650 lines |
| Backends | StyleGAN3 + FLUX + SDXL + hybrid | RealVisXL only |
| Identity tech | IPAdapter FaceID (loose) | InstantID (tuned per stage) |
| Discovery | Complex bucket composition, preview rendering | Simple random-combine from small pools |
| Config files | 6 YAML files | 1 YAML file |
| Scoring | Complex multi-profile, soft/hard pass | 3 simple threshold tables |
| CLI commands | 20+ commands | 7 commands |
| Debug difficulty | Very hard (state shared everywhere) | Easy (each stage is independent) |

---

## Open Questions for User

1. **Blender references:** Are all 17 Blender mannequin renders ready? What exact filenames/naming convention?
2. **GPU:** What GPU are you running on? (affects InstantID weight tuning)
3. **Local vs cloud:** Running ComfyUI locally or on Vast.ai/RunPod?
4. **Existing characters:** Do you have any existing character data from v1 that needs to be migrated?
5. **Captioning:** Do you want auto-captioning of the final dataset for LoRA training? (can add Florence-2 or Qwen VL for this)
