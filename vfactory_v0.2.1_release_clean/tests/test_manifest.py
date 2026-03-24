"""Tests for run manifest generation."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def test_manifest_creation():
    """RunManifest initializes with correct fields."""
    from vfactory.character.manifest import RunManifest

    m = RunManifest(character_name="test_char", enabled_checkpoints=["epicrealism_xl", "realvisxl_v5"])

    assert m.character_name == "test_char"
    assert m.enabled_checkpoints == ["epicrealism_xl", "realvisxl_v5"]
    assert m.images_requested == 0
    assert m.successful_images == 0
    assert m.failed_images == 0
    assert m.run_id is not None
    assert len(m.run_id) == 12
    assert isinstance(m.started_at, datetime)


def test_manifest_finish():
    """finish() sets finished_at and computes duration."""
    from vfactory.character.manifest import RunManifest

    m = RunManifest(character_name="test_char", enabled_checkpoints=["epicrealism_xl"])
    m.images_requested = 10
    m.successful_images = 8
    m.failed_images = 2
    m.finish()

    assert m.finished_at is not None
    assert m.duration_seconds >= 0


def test_manifest_to_dict():
    """to_dict() returns all required fields."""
    from vfactory.character.manifest import RunManifest

    m = RunManifest(character_name="test_char", enabled_checkpoints=["epicrealism_xl", "realvisxl_v5"])
    m.images_requested = 20
    m.successful_images = 18
    m.failed_images = 2
    m.finish()

    d = m.to_dict()

    required_keys = [
        "run_id",
        "character_name",
        "gpu_name",
        "cuda_available",
        "torch_version",
        "enabled_checkpoints",
        "images_requested_per_checkpoint",
        "images_generated_total",
        "successful_images",
        "failed_images",
        "started_at_utc",
        "finished_at_utc",
        "duration_seconds",
    ]
    for key in required_keys:
        assert key in d, f"Missing key: {key}"

    assert d["character_name"] == "test_char"
    assert d["successful_images"] == 18
    assert d["failed_images"] == 2
    assert d["images_generated_total"] == 20
    assert d["images_requested_per_checkpoint"] == 10


def test_manifest_save(tmp_path):
    """save() writes a valid JSON manifest file."""
    from vfactory.character.manifest import RunManifest

    m = RunManifest(character_name="save_test", enabled_checkpoints=["epicrealism_xl"])
    m.images_requested = 10
    m.successful_images = 10
    m.failed_images = 0
    m.finish()

    manifest_dir = tmp_path / "manifests"
    filepath = m.save(manifest_dir)

    assert filepath.exists()
    assert filepath.suffix == ".json"
    assert manifest_dir.is_dir()

    with open(filepath, "r") as f:
        data = json.load(f)

    assert data["character_name"] == "save_test"
    assert data["successful_images"] == 10
    assert "run_id" in data
