"""Tests for character creation logic."""

import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@pytest.fixture
def temp_characters(tmp_path, monkeypatch):
    """Redirect character_root to a temp directory for test isolation."""
    monkeypatch.setenv("VFACTORY_CHARACTER_ROOT", str(tmp_path / "characters"))
    return tmp_path / "characters"


def test_create_character_basic(temp_characters):
    """Creating a character produces the expected directory structure and YAML."""
    from vfactory.character.create_character import create_character

    name = "test_char_01"
    char_dir = create_character(name)

    assert char_dir.is_dir()
    assert (char_dir / "character.yaml").is_file()
    assert (char_dir / "outputs").is_dir()
    assert (char_dir / "logs").is_dir()
    assert (char_dir / "metadata").is_dir()
    assert (char_dir / "manifests").is_dir()


def test_create_character_yaml_content(temp_characters):
    """The generated character.yaml has the correct structure and name."""
    from vfactory.character.create_character import create_character

    name = "yaml_check_char"
    create_character(name)

    yaml_path = temp_characters / name / "character.yaml"
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    assert cfg["character"]["name"] == name
    assert "prompts" in cfg
    assert "positive" in cfg["prompts"]
    assert "negative" in cfg["prompts"]
    assert "generation" in cfg
    assert cfg["generation"]["width"] == 1024
    assert cfg["generation"]["height"] == 1024
    assert cfg["generation"]["images_per_checkpoint"] == 10
    assert "sampler" in cfg
    assert "checkpoints" in cfg
    assert "epicrealism_xl" in cfg["checkpoints"]["enabled"]
    assert "realvisxl_v5" in cfg["checkpoints"]["enabled"]


def test_create_character_duplicate_fails(temp_characters):
    """Creating a character twice without --force raises FileExistsError."""
    from vfactory.character.create_character import create_character

    name = "dup_char"
    create_character(name)

    with pytest.raises(FileExistsError):
        create_character(name)


def test_create_character_force_overwrite(temp_characters):
    """Creating a character with force=True overwrites existing YAML."""
    from vfactory.character.create_character import create_character

    name = "force_char"
    create_character(name)

    # Modify the YAML
    yaml_path = temp_characters / name / "character.yaml"
    yaml_path.write_text("modified: true\n")

    # Force re-create
    create_character(name, force=True)

    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Should have the default template again
    assert cfg["character"]["name"] == name
    assert "prompts" in cfg
