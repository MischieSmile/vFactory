"""Core stage business logic for the vFactory pipeline.

Stage 1: Discovery — generate and review selectable identity candidates
Stage 2: Identity Pack — lock selected identity into multi-angle reference pack
Stage 3: Dataset Expansion — expand identity pack into training dataset

Public entry points:
    from vfactory.core.stage1_discovery import run_master_discovery, select_master
    from vfactory.core.stage2_identity import run_identity_pack
    from vfactory.core.stage3_expansion import run_dataset_expansion, run_scoring, run_export
    from vfactory.core.character_ops import init_character, character_status
    from vfactory.core.doctor import run_doctor
"""
