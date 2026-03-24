"""Integration test: exercises the full generation flow with a mock pipeline.

Validates:
- config loading and merging
- character creation
- seed computation and non-overlap
- prompt building
- image saving (real PIL image, not diffusers)
- metadata CSV and JSONL writing
- manifest creation and correctness
- log file creation
- failure injection and metadata recording
- filename determinism (matches seed)
- output directory structure
"""

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Create a fully isolated environment with configs copied to tmp_path."""
    # Copy configs to temp
    import shutil
    src_configs = PROJECT_ROOT / "configs"
    dst_configs = tmp_path / "configs"
    shutil.copytree(src_configs, dst_configs)

    # Create required dirs
    (tmp_path / "models" / "checkpoints").mkdir(parents=True)
    (tmp_path / "models" / "cache").mkdir(parents=True)
    (tmp_path / "characters").mkdir(parents=True)
    (tmp_path / "logs").mkdir(parents=True)

    # Point paths.project_root to tmp_path
    import vfactory.paths as paths_mod
    monkeypatch.setattr(paths_mod, "project_root", lambda: tmp_path)
    monkeypatch.setenv("VFACTORY_CHARACTER_ROOT", str(tmp_path / "characters"))
    monkeypatch.setenv("VFACTORY_LOG_ROOT", str(tmp_path / "logs"))
    monkeypatch.setenv("VFACTORY_MODEL_ROOT", str(tmp_path / "models"))

    return tmp_path


def _make_fake_checkpoint(env_path: Path, key: str) -> Path:
    """Create a fake .safetensors file so the registry considers it present."""
    ckpt_path = env_path / "models" / "checkpoints" / f"{key}.safetensors"
    ckpt_path.write_bytes(b"\x00" * 1024)  # dummy content
    return ckpt_path


def _make_test_image(width: int = 1024, height: int = 1024) -> Image.Image:
    """Create a real PIL image with noise for testing save/sanity logic.

    A solid-color image compresses to ~5KB in PNG which correctly triggers
    the sanity size check. Real SDXL images have high entropy so we add
    random noise to simulate realistic file sizes.
    """
    import numpy as np
    rng = np.random.default_rng(42)
    data = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(data, mode="RGB")


def test_full_generation_flow_with_mock(isolated_env):
    """End-to-end generation with mocked pipeline — validates all output artifacts."""
    from vfactory.character.create_character import create_character
    from vfactory.config import load_character_config, load_checkpoints_config, load_defaults
    from vfactory.config import resolve_generation_params
    from vfactory.generation.seed_manager import compute_seeds
    from vfactory.generation.prompt_builder import build_prompts
    from vfactory.generation.save_result import save_image, build_metadata_row, append_csv, append_jsonl
    from vfactory.character.manifest import RunManifest
    from vfactory.sanity.image_sanity import run_sanity_checks
    from vfactory import paths

    char_name = "integration_test_01"

    # ── Step 1: Create character ──────────────────────────────────
    char_dir = create_character(char_name)
    assert char_dir.is_dir()
    assert (char_dir / "character.yaml").is_file()

    # ── Step 2: Load configs ──────────────────────────────────────
    char_cfg = load_character_config(char_name)
    ckpts_cfg = load_checkpoints_config()
    defaults_cfg = load_defaults()

    assert char_cfg["character"]["name"] == char_name
    assert "epicrealism_xl" in ckpts_cfg
    assert "realvisxl_v5" in ckpts_cfg

    # ── Step 3: Create fake checkpoint files ──────────────────────
    _make_fake_checkpoint(isolated_env, "epicrealism_xl")
    _make_fake_checkpoint(isolated_env, "realvisxl_v5")

    # ── Step 4: Resolve params and seeds for each checkpoint ──────
    enabled_keys = char_cfg["checkpoints"]["enabled"]
    assert enabled_keys == ["epicrealism_xl", "realvisxl_v5"]

    # Use 2 images per checkpoint for fast test
    char_cfg["generation"]["images_per_checkpoint"] = 2

    all_seeds = {}
    all_params = {}
    for idx, key in enumerate(enabled_keys):
        params = resolve_generation_params(char_cfg, key, ckpts_cfg, defaults_cfg)
        seeds = compute_seeds(
            base_seed=params["base_seed"],
            count=params["images_per_checkpoint"],
            checkpoint_index=idx,
        )
        all_params[key] = params
        all_seeds[key] = seeds

    # Verify seed ranges don't overlap
    epic_seeds = set(all_seeds["epicrealism_xl"])
    real_seeds = set(all_seeds["realvisxl_v5"])
    assert epic_seeds.isdisjoint(real_seeds), f"Seed overlap: {epic_seeds & real_seeds}"

    # Verify seed values match spec
    assert all_seeds["epicrealism_xl"] == [100000, 100001]
    assert all_seeds["realvisxl_v5"] == [200000, 200001]

    # ── Step 5: Build prompts ─────────────────────────────────────
    positive, negative = build_prompts(char_cfg)
    assert "ultra realistic" in positive.lower()
    assert "blurry" in negative.lower() or "out of focus" in negative.lower()

    # ── Step 6: Simulate generation + save ────────────────────────
    manifest = RunManifest(character_name=char_name, enabled_checkpoints=enabled_keys)
    total_success = 0
    total_fail = 0

    for ckpt_idx, ckpt_key in enumerate(enabled_keys):
        params = all_params[ckpt_key]
        seeds = all_seeds[ckpt_key]
        n_images = params["images_per_checkpoint"]
        manifest.images_requested += n_images

        output_dir = paths.character_outputs_dir(char_name) / ckpt_key
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir = paths.character_metadata_dir(char_name)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        for img_idx, seed in enumerate(seeds, start=1):
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            status = "success"
            error_msg = None
            image_path_str = ""

            # Generate a real test image (skip diffusers)
            image = _make_test_image(params["width"], params["height"])

            img_path = save_image(
                image=image,
                output_dir=output_dir,
                image_index=img_idx,
                seed=seed,
                save_format=params["save_format"],
            )
            image_path_str = str(img_path.relative_to(isolated_env))

            # Verify filename matches seed
            assert f"seed{seed}" in img_path.name
            assert img_path.name.startswith(f"{img_idx:04d}_")

            # Sanity check
            ok, msg = run_sanity_checks(img_path, params["width"], params["height"])
            assert ok, f"Sanity check failed: {msg}"

            total_success += 1

            row = build_metadata_row(
                character_name=char_name,
                checkpoint_key=ckpt_key,
                checkpoint_label=ckpts_cfg[ckpt_key].get("label", ckpt_key),
                image_index=img_idx,
                seed=seed,
                width=params["width"],
                height=params["height"],
                sampler=params["sampler"],
                steps=params["steps"],
                cfg=params["cfg"],
                positive_prompt=positive,
                negative_prompt=negative,
                image_path=image_path_str,
                timestamp_utc=timestamp,
                status=status,
                error_message=error_msg,
            )
            append_csv(metadata_dir, ckpt_key, row)
            append_jsonl(metadata_dir, row)

    # ── Step 7: Finalize manifest ─────────────────────────────────
    manifest.successful_images = total_success
    manifest.failed_images = total_fail
    manifest.finish()
    manifest_dir = paths.character_manifests_dir(char_name)
    manifest_path = manifest.save(manifest_dir)

    # ── ASSERTIONS ────────────────────────────────────────────────

    # Output images exist
    epic_imgs = sorted((paths.character_outputs_dir(char_name) / "epicrealism_xl").glob("*.png"))
    real_imgs = sorted((paths.character_outputs_dir(char_name) / "realvisxl_v5").glob("*.png"))
    assert len(epic_imgs) == 2
    assert len(real_imgs) == 2
    assert "seed100000" in epic_imgs[0].name
    assert "seed100001" in epic_imgs[1].name
    assert "seed200000" in real_imgs[0].name
    assert "seed200001" in real_imgs[1].name

    # CSV files
    epic_csv = metadata_dir / "epicrealism_xl.csv"
    real_csv = metadata_dir / "realvisxl_v5.csv"
    assert epic_csv.exists()
    assert real_csv.exists()

    with open(epic_csv, "r") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 2
        assert reader[0]["seed"] == "100000"
        assert reader[1]["seed"] == "100001"
        assert reader[0]["checkpoint_key"] == "epicrealism_xl"
        assert reader[0]["status"] == "success"
        assert reader[0]["error_message"] == ""  # None -> empty in CSV

    with open(real_csv, "r") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 2
        assert reader[0]["seed"] == "200000"

    # JSONL file
    jsonl_path = metadata_dir / "all_images.jsonl"
    assert jsonl_path.exists()
    with open(jsonl_path, "r") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert len(lines) == 4  # 2 checkpoints * 2 images
    # Verify JSONL paths match actual files
    for row in lines:
        img_file = isolated_env / row["image_path"]
        assert img_file.exists(), f"JSONL references missing file: {row['image_path']}"

    # Manifest
    assert manifest_path.exists()
    with open(manifest_path, "r") as f:
        mdata = json.load(f)
    assert mdata["character_name"] == char_name
    assert mdata["successful_images"] == 4
    assert mdata["failed_images"] == 0
    assert mdata["images_generated_total"] == 4
    assert mdata["images_requested_per_checkpoint"] == 2
    assert mdata["enabled_checkpoints"] == ["epicrealism_xl", "realvisxl_v5"]
    assert mdata["duration_seconds"] >= 0
    assert mdata["started_at_utc"] is not None
    assert mdata["finished_at_utc"] is not None


def test_failure_injection_records_metadata(isolated_env):
    """Simulate a per-image failure and verify metadata + manifest track it correctly."""
    from vfactory.character.create_character import create_character
    from vfactory.config import load_character_config, load_checkpoints_config, load_defaults
    from vfactory.config import resolve_generation_params
    from vfactory.generation.seed_manager import compute_seeds
    from vfactory.generation.prompt_builder import build_prompts
    from vfactory.generation.save_result import build_metadata_row, append_csv, append_jsonl, save_image
    from vfactory.character.manifest import RunManifest
    from vfactory import paths

    char_name = "failure_test_01"
    create_character(char_name)
    _make_fake_checkpoint(isolated_env, "epicrealism_xl")

    char_cfg = load_character_config(char_name)
    char_cfg["generation"]["images_per_checkpoint"] = 3
    char_cfg["checkpoints"]["enabled"] = ["epicrealism_xl"]
    ckpts_cfg = load_checkpoints_config()
    defaults_cfg = load_defaults()

    params = resolve_generation_params(char_cfg, "epicrealism_xl", ckpts_cfg, defaults_cfg)
    seeds = compute_seeds(params["base_seed"], params["images_per_checkpoint"], 0)
    positive, negative = build_prompts(char_cfg)

    manifest = RunManifest(character_name=char_name, enabled_checkpoints=["epicrealism_xl"])
    manifest.images_requested = 3

    output_dir = paths.character_outputs_dir(char_name) / "epicrealism_xl"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = paths.character_metadata_dir(char_name)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    success_count = 0
    fail_count = 0

    for img_idx, seed in enumerate(seeds, start=1):
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        status = "success"
        error_msg = None
        image_path_str = ""

        # Inject failure on image 2
        if img_idx == 2:
            status = "failure"
            error_msg = "Simulated CUDA OOM error for testing"
            fail_count += 1
        else:
            image = _make_test_image(params["width"], params["height"])
            img_path = save_image(image, output_dir, img_idx, seed, params["save_format"])
            image_path_str = str(img_path.relative_to(isolated_env))
            success_count += 1

        row = build_metadata_row(
            character_name=char_name,
            checkpoint_key="epicrealism_xl",
            checkpoint_label="EpicRealism XL",
            image_index=img_idx,
            seed=seed,
            width=params["width"],
            height=params["height"],
            sampler=params["sampler"],
            steps=params["steps"],
            cfg=params["cfg"],
            positive_prompt=positive,
            negative_prompt=negative,
            image_path=image_path_str,
            timestamp_utc=timestamp,
            status=status,
            error_message=error_msg,
        )
        append_csv(metadata_dir, "epicrealism_xl", row)
        append_jsonl(metadata_dir, row)

    manifest.successful_images = success_count
    manifest.failed_images = fail_count
    manifest.finish()
    manifest_path = manifest.save(paths.character_manifests_dir(char_name))

    # ── ASSERTIONS ────────────────────────────────────────────────

    # Only 2 images should exist on disk (image 2 failed)
    saved_imgs = list(output_dir.glob("*.png"))
    assert len(saved_imgs) == 2

    # All 3 rows should exist in CSV (including the failure)
    csv_path = metadata_dir / "epicrealism_xl.csv"
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert rows[0]["status"] == "success"
    assert rows[1]["status"] == "failure"
    assert rows[1]["error_message"] == "Simulated CUDA OOM error for testing"
    assert rows[1]["image_path"] == ""  # no image saved on failure
    assert rows[2]["status"] == "success"

    # All 3 rows in JSONL too
    with open(metadata_dir / "all_images.jsonl", "r") as f:
        jlines = [json.loads(line) for line in f if line.strip()]
    assert len(jlines) == 3
    assert jlines[1]["status"] == "failure"
    assert jlines[1]["error_message"] == "Simulated CUDA OOM error for testing"

    # Manifest counts correct
    with open(manifest_path, "r") as f:
        mdata = json.load(f)
    assert mdata["successful_images"] == 2
    assert mdata["failed_images"] == 1
    assert mdata["images_generated_total"] == 3


def test_log_file_creation(isolated_env):
    """Verify add_file_handler creates a log file and latest.log symlink."""
    from vfactory.logger import add_file_handler
    from vfactory import paths

    char_name = "log_test_01"
    log_dir = isolated_env / "characters" / char_name / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = add_file_handler(log_dir, prefix="generation")

    assert log_path.exists()
    assert log_path.name.startswith("generation_")
    assert log_path.suffix == ".log"

    latest = log_dir / "latest.log"
    assert latest.is_symlink() or latest.exists()


def test_checkpoint_override_params_apply(isolated_env):
    """Verify that checkpoint_overrides in character.yaml actually propagate."""
    from vfactory.character.create_character import create_character
    from vfactory.config import load_character_config, load_checkpoints_config, load_defaults
    from vfactory.config import resolve_generation_params
    import yaml

    char_name = "override_test"
    create_character(char_name)

    # Modify the character YAML to set distinct override values
    yaml_path = isolated_env / "characters" / char_name / "character.yaml"
    cfg = yaml.safe_load(yaml_path.read_text())
    cfg["checkpoint_overrides"]["epicrealism_xl"]["steps"] = 42
    cfg["checkpoint_overrides"]["epicrealism_xl"]["cfg"] = 3.14
    cfg["checkpoint_overrides"]["realvisxl_v5"]["steps"] = 99
    yaml_path.write_text(yaml.dump(cfg, default_flow_style=False))

    char_cfg = load_character_config(char_name)
    ckpts_cfg = load_checkpoints_config()
    defaults_cfg = load_defaults()

    epic_params = resolve_generation_params(char_cfg, "epicrealism_xl", ckpts_cfg, defaults_cfg)
    real_params = resolve_generation_params(char_cfg, "realvisxl_v5", ckpts_cfg, defaults_cfg)

    assert epic_params["steps"] == 42
    assert epic_params["cfg"] == 3.14
    assert real_params["steps"] == 99
