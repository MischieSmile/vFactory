"""Tests for configuration loading and merging."""

import sys
from pathlib import Path

import pytest
import yaml

# Ensure src is on the path for test discovery
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def test_load_defaults():
    """defaults.yaml loads and contains expected keys."""
    from vfactory.config import load_defaults

    defaults = load_defaults()
    gen = defaults.get("generation", {})
    assert gen["width"] == 1024
    assert gen["height"] == 1024
    assert gen["images_per_checkpoint"] == 10
    assert gen["steps"] == 30
    assert gen["cfg"] == 5.0
    assert gen["seed_mode"] == "sequential"
    assert gen["base_seed"] == 100000
    assert gen["save_format"] == "png"


def test_load_checkpoints_config():
    """checkpoints.yaml loads and contains the two default checkpoints."""
    from vfactory.config import load_checkpoints_config

    ckpts = load_checkpoints_config()
    assert "epicrealism_xl" in ckpts
    assert "realvisxl_v5" in ckpts
    assert ckpts["epicrealism_xl"]["type"] == "sdxl"
    assert ckpts["realvisxl_v5"]["type"] == "sdxl"


def test_load_app_config():
    """app.yaml loads and contains expected structure."""
    from vfactory.config import load_app_config

    cfg = load_app_config()
    assert "app" in cfg
    assert "paths" in cfg
    assert "smoke_test" in cfg
    assert cfg["app"]["name"] == "VFactory Face Discovery Pipeline"


def test_resolve_generation_params():
    """resolve_generation_params merges layers correctly."""
    from vfactory.config import resolve_generation_params

    character_cfg = {
        "generation": {
            "width": 1024,
            "height": 1024,
            "images_per_checkpoint": 5,
            "batch_size": 1,
            "base_seed": 200000,
            "seed_mode": "sequential",
            "save_format": "png",
        },
        "sampler": {
            "name": "euler_a",
            "steps": 25,
            "cfg": 7.0,
        },
        "checkpoint_overrides": {
            "epicrealism_xl": {
                "steps": 35,
                "cfg": 6.0,
            },
        },
    }

    checkpoints_cfg = {
        "epicrealism_xl": {
            "default_sampler": "dpmpp_sde_karras",
            "default_steps": 30,
            "default_cfg": 5.5,
        },
    }

    defaults_cfg = {
        "generation": {
            "width": 1024,
            "height": 1024,
            "images_per_checkpoint": 10,
            "steps": 30,
            "cfg": 5.5,
            "sampler": "dpmpp_sde_karras",
            "base_seed": 100000,
            "seed_mode": "sequential",
            "save_format": "png",
            "batch_size": 1,
        },
    }

    # For epicrealism_xl, checkpoint_overrides should take priority
    params = resolve_generation_params(character_cfg, "epicrealism_xl", checkpoints_cfg, defaults_cfg)
    assert params["steps"] == 35  # from checkpoint_overrides
    assert params["cfg"] == 6.0   # from checkpoint_overrides
    assert params["images_per_checkpoint"] == 5  # from character generation
    assert params["base_seed"] == 200000  # from character generation

    # For a checkpoint without overrides, character sampler should take priority
    params2 = resolve_generation_params(character_cfg, "realvisxl_v5", checkpoints_cfg, defaults_cfg)
    assert params2["steps"] == 25   # from character sampler
    assert params2["cfg"] == 7.0    # from character sampler
    assert params2["sampler"] == "euler_a"  # from character sampler


def test_resolve_generation_params_zero_values():
    """Verify that 0 values in overrides are not silently skipped (falsy bug)."""
    from vfactory.config import resolve_generation_params

    character_cfg = {
        "generation": {"width": 1024, "height": 1024},
        "sampler": {"steps": 25, "cfg": 7.0},
        "checkpoint_overrides": {
            "test_ckpt": {"steps": 0, "cfg": 0},
        },
    }
    checkpoints_cfg = {"test_ckpt": {"default_steps": 30, "default_cfg": 5.5}}
    defaults_cfg = {"generation": {"steps": 30, "cfg": 5.5}}

    params = resolve_generation_params(character_cfg, "test_ckpt", checkpoints_cfg, defaults_cfg)
    # 0 should be respected, not skipped in favor of the next layer
    assert params["steps"] == 0
    assert params["cfg"] == 0.0


def test_first_defined_none_handling():
    """_first_defined returns the first non-None value."""
    from vfactory.config import _first_defined

    assert _first_defined(None, None, 42) == 42
    assert _first_defined(0, 10, 20) == 0  # 0 is not None
    assert _first_defined(None, "", "fallback") == ""  # empty string is not None
    assert _first_defined(None, None, None) is None


def test_load_yaml_missing_file():
    """Loading a non-existent YAML raises FileNotFoundError."""
    from vfactory.config import _load_yaml

    with pytest.raises(FileNotFoundError):
        _load_yaml(Path("/nonexistent/path/file.yaml"))
