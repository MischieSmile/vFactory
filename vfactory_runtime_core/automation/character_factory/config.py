"""Re-export shim — Phase 2 migration.

The authoritative implementation of this module now lives at
``src/vfactory/config.py``.  All symbols are re-exported from there so that
existing callers using ``automation.character_factory.config`` continue to
work without modification.
"""
from vfactory.config import *  # noqa: F401, F403
from vfactory.config import (  # noqa: F401  (explicit re-export for type checkers)
    REALVISXL_FILENAME,
    REALVISXL_LEGACY_ALIAS,
    STAGE_CHECKPOINT_KEYS,
    STAGE_CONFIG_KEYS,
    STAGE_BACKEND_DEFAULTS,
    _looks_like_project_root,
    project_root,
    load_config,
    global_config,
    generation_config,
    dataset_expansion_config,
    dataset_config,
    scoring_config,
    validation_config,
    characters_dir,
    global_identity_refs_dir,
    models_dir,
    workflows_dir,
    checkpoint_aliases,
    resolve_checkpoint_name,
    checkpoint_settings,
    checkpoint_inventory,
    resolve_stage_checkpoint,
    stage_backend_settings,
    resolve_stage_backend,
    sdxl_runtime_settings,
    instantid_settings,
    stylegan3_source_settings,
    stylegan3_runtime_settings,
    resolve_sdxl_vae_override,
    realvisxl_source_settings,
)
