"""Tests for the atomic YAML write helper in character_service.

Covers commit: "fix: atomic YAML writes in character_service"

The point of the fix is that a partial write must NEVER corrupt an
existing character.yaml — on any failure, the original file must be
preserved and the .tmp scratch file must be cleaned up.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from app.services import character_service


def test_atomic_write_yaml_happy_path(tmp_path):
    target = tmp_path / "character.yaml"
    target.write_text("old: value\n")

    character_service._atomic_write_yaml(target, {"new": "data", "n": 42})

    assert yaml.safe_load(target.read_text()) == {"new": "data", "n": 42}
    assert not (tmp_path / "character.yaml.tmp").exists(), "tmp file leaked"


def test_atomic_write_yaml_dump_failure_preserves_original(tmp_path):
    """If yaml.dump raises mid-write, the original file is untouched."""
    target = tmp_path / "character.yaml"
    original = "keep: this\nimportant: yes\n"
    target.write_text(original)

    with patch.object(character_service.yaml, "dump", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            character_service._atomic_write_yaml(target, {"x": 1})

    # Original is bit-for-bit identical
    assert target.read_text() == original
    # Scratch file cleaned up
    assert not (tmp_path / "character.yaml.tmp").exists()


def test_atomic_write_yaml_replace_failure_preserves_original(tmp_path):
    """If Path.replace fails (e.g. cross-device, permission), the original survives."""
    target = tmp_path / "character.yaml"
    original = "keep: this\n"
    target.write_text(original)

    real_replace = Path.replace

    def fail_when_replacing_tmp(self, *args, **kwargs):
        if str(self).endswith(".tmp"):
            raise OSError("simulated rename failure")
        return real_replace(self, *args, **kwargs)

    with patch.object(Path, "replace", fail_when_replacing_tmp):
        with pytest.raises(OSError, match="simulated rename failure"):
            character_service._atomic_write_yaml(target, {"x": 1})

    assert target.read_text() == original
    assert not (tmp_path / "character.yaml.tmp").exists()


def test_atomic_write_yaml_creates_new_file_when_target_absent(tmp_path):
    """First-time character creation must work too — no original to preserve."""
    target = tmp_path / "character.yaml"
    assert not target.exists()

    character_service._atomic_write_yaml(target, {"description": "new"})

    assert target.exists()
    assert yaml.safe_load(target.read_text()) == {"description": "new"}
    assert not (tmp_path / "character.yaml.tmp").exists()
