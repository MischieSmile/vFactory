"""Re-export shim — Phase 2 migration.

The authoritative implementation of this module now lives at
``src/vfactory/character.py``.  All symbols are re-exported from there so that
existing callers using ``automation.character_factory.character`` continue to
work without modification.
"""
from vfactory.character import *  # noqa: F401, F403
from vfactory.character import (  # noqa: F401  (explicit re-export for type checkers)
    PIPELINE_STATES,
    LEGACY_STATE_ALIASES,
    HUMAN_CHECKPOINTS,
    IMAGE_SUFFIXES,
    IGNORED_REF_DIR_NAMES,
    IGNORED_REF_FILE_PREFIXES,
    IGNORED_REF_FILE_SUFFIXES,
    CharacterConfigError,
    character_dir,
    collect_image_files,
    identity_pack_completion_report,
    init_character,
    load_character,
    save_character,
    set_state,
    list_characters,
    ingest_refs,
)
