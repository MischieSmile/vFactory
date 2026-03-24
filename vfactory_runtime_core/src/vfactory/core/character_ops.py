"""Character management operations.

Extracted from the monolithic ``automation.character_factory.cli`` module.
This module contains character lifecycle helpers: init, ingest, status,
list, identity-pack status summary, and test runner.

Upstream helper modules (character, config, dataset_expansion) are still
imported from ``automation.character_factory.*`` until they are migrated
into the new package layout.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from vfactory.core.stage2_identity import (
    _load_char,
    _project_root,
    _checkpoint_policy,
)

console = Console()


# ── Helpers ────────────────────────────────────────────────────────────────


def _identity_pack_status_summary(cdir: Path) -> dict[str, object]:
    from automation.character_factory.character import identity_pack_completion_report
    from automation.character_factory.dataset_expansion import identity_pack_preflight, load_dataset_expansion_settings

    settings = load_dataset_expansion_settings()
    pack_report = identity_pack_completion_report(cdir=cdir)
    expansion_preflight = identity_pack_preflight(cdir, settings)
    blocked = bool(settings.preconditions.require_identity_pack_complete and not expansion_preflight["complete"])
    return {
        "required_views": list(pack_report["required_views"]),
        "accepted_view_names": sorted(pack_report["available_views"].keys()),
        "missing_view_names": list(pack_report["missing_views"]),
        "accepted_view_count": int(pack_report["accepted_view_count"]),
        "synced_ref_count": int(pack_report["synced_ref_count"]),
        "synced_ref_names": [Path(path).name for path in pack_report["synced_refs"]],
        "expansion_blocked": blocked,
        "block_reason": "missing required identity-pack views" if blocked else "",
    }


def run_tests(smoke: bool = False) -> None:
    smoke = bool(smoke or os.environ.get("FAST_TESTS"))
    cmd = [sys.executable, "-m", "unittest"]
    if smoke:
        cmd.extend([
            "tests.test_dataset_pipeline.VariationPlannerTests.test_identity_pack_completeness_guard_reports_missing_views",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_reference_sanitization_excludes_checkpoint_artifacts",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_prompt_simplification_removes_camera_conflicts_from_identity_block",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_prompt_bundle_stays_compact_under_clean_recipe",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_profile_aware_imperfection_policy_blocks_disruptive_clean_portrait_noise",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_composition_safety_rules_flag_full_body_and_closeup",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_manifest_carries_prompt_blocks_policy_and_backend",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_backend_runtime_report_warns_for_fp16_without_explicit_vae",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_quality_mode_prevents_phone_dslr_contradictions",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_empty_latent_txt2img_forces_full_denoise",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_default_training_recipe_disables_robustness_quality_and_imperfections",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_apply_expansion_runtime_overrides_mini_limits_sample_count",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_output_quality_guard_flags_washed_out_and_broken_frame",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_vae_override_injection_replaces_decode_vae_input",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_sdxl_vae_alias_creation_is_idempotent",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_instantid_asset_paths_use_official_filename_and_alias",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_instantid_injection_wires_identity_and_pose_images",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_identity_pack_state_semantics_partial_vs_complete",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_identity_pack_sync_copies_only_image_output",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_reconcile_identity_pack_refs_ignores_progress_only_views",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_partial_identity_pack_blocks_expansion_preflight",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_state_inference_marks_partial_pack_honestly",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_status_summary_reports_missing_views_and_blocking",
            "tests.test_dataset_pipeline.VariationPlannerTests.test_angle_family_policy_selection_prefers_pose_for_side_angles",
            "-v",
        ])
    else:
        cmd.extend(["discover", "-s", "tests", "-v"])
    console.print(f"[cyan]Running {'smoke' if smoke else 'full'} tests...[/cyan]")
    completed = subprocess.run(cmd, cwd=str(_project_root()))
    if completed.returncode != 0:
        raise typer.Exit(completed.returncode)


# ── Character lifecycle operations ─────────────────────────────────────────


def init_character(
    char_id: str,
    description: str = "",
    trigger_token: str = "",
) -> dict:
    """Initialize a new character with full directory structure.

    Returns the character dict produced by the underlying ``init_character``
    helper from ``automation.character_factory.character``.
    """
    from automation.character_factory.character import init_character as _init
    from automation.character_factory.config import checkpoint_inventory

    try:
        char = _init(char_id, description=description, trigger_token=trigger_token)
    except FileExistsError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    from automation.character_factory.config import characters_dir
    policy = checkpoint_inventory()
    console.print(f"[green]Character '{char_id}' initialized.[/green]")
    console.print(f"  {characters_dir() / char_id}")
    console.print(f"  trigger_token: {char['trigger_token']}")
    console.print(f"  checkpoint: {char['checkpoint']}")
    if char.get("blender_ref_count"):
        console.print(
            f"  global Blender refs seeded: {char['blender_ref_count']} from {char.get('blender_refs_source', 'identity_ref')}"
        )
    if policy["mode"] != "production-ready":
        console.print(
            f"  [yellow]Fallback active: recommended checkpoint {policy['recommended']['name']} is missing at {policy['recommended']['path']}[/yellow]"
        )
    console.print(f"\nNext steps:")
    if char.get("blender_ref_count"):
        console.print(f"  vfactory run-master-discovery {char_id}")
    else:
        console.print(f"  vfactory ingest-blender-refs {char_id} /path/to/blender/renders")
        console.print(f"  vfactory run-master-discovery {char_id}")

    return char


def ingest_blender_refs(char_id: str, source_dir: Path) -> int:
    """Copy Blender reference images into the character's blender_angles/ directory.

    Returns the number of ingested references.
    """
    from automation.character_factory.character import ingest_refs

    if not source_dir.exists():
        console.print(f"[red]Path not found: {source_dir}[/red]")
        raise typer.Exit(1)
    try:
        n = ingest_refs(char_id, source_dir)
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Ingested {n} Blender refs for '{char_id}'.[/green]")
    console.print(f"\nNext: vfactory run-master-discovery {char_id}")
    return n


def character_status(char_id: str) -> dict[str, Any]:
    """Show current pipeline state for a character.

    Returns a dict with the character's status information.
    """
    char = _load_char(char_id)
    from automation.character_factory.character import PIPELINE_STATES, character_dir
    state = char.get("pipeline_state", "unknown")
    cdir = character_dir(char_id)
    pack_status = _identity_pack_status_summary(cdir)

    console.print(f"\n[bold]{char_id}[/bold]")
    console.print(f"  state:         {state}")
    console.print(f"  description:   {char.get('description', '')}")
    console.print(f"  trigger_token: {char.get('trigger_token', '')}")
    console.print(f"  checkpoint:    {char.get('checkpoint', '')}")
    console.print(f"  updated_at:    {char.get('updated_at', '')}")

    # Image counts
    for label, glob_path in [
        ("master candidates", cdir / "generated" / "master_face_candidates"),
        ("identity pack", cdir / "generated" / "identity_pack"),
        ("dataset expansion", cdir / "generated" / "dataset_expansion"),
        ("dataset/train", cdir / "dataset" / "train"),
        ("dataset/val", cdir / "dataset" / "val"),
    ]:
        n = len(list(glob_path.rglob("*.png")) + list(glob_path.rglob("*.jpg"))) if glob_path.exists() else 0
        if n:
            console.print(f"  {label}: {n} images")

    console.print("  identity-pack required views: " + str(len(pack_status["required_views"])))
    console.print("  identity-pack accepted views: " + str(pack_status["accepted_view_count"]))
    console.print("  refs/identity_pack:          " + str(pack_status["synced_ref_count"]))
    if pack_status["accepted_view_names"]:
        console.print("  accepted view names:         " + ", ".join(pack_status["accepted_view_names"]))
    if pack_status["missing_view_names"]:
        console.print("  missing view names:          " + ", ".join(pack_status["missing_view_names"]))
    console.print(f"  expansion blocked: {pack_status['expansion_blocked']}")
    if pack_status["block_reason"]:
        console.print(f"  block reason: {pack_status['block_reason']}")

    return {
        "char_id": char_id,
        "state": state,
        "char": char,
        "pack_status": pack_status,
    }


def list_all_characters() -> list[str]:
    """List all initialized characters.

    Returns the list of character IDs found.
    """
    from automation.character_factory.character import list_characters as _list

    chars = _list()
    if not chars:
        console.print("[yellow]No characters found.[/yellow]")
        return []
    for c in chars:
        try:
            from automation.character_factory.character import load_character
            char = load_character(c)
            state = char.get("pipeline_state", "?")
            console.print(f"  {c}  ({state})")
        except Exception:
            console.print(f"  {c}")
    return chars
