"""vFactory CLI — thin dispatch layer.

All business logic lives in vfactory.core.* modules.
This file is purely CLI argument parsing and dispatch.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from vfactory import __version__

app = typer.Typer(
    name="vfactory",
    help="vFactory — face-centric synthetic identity pipeline.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


# ── Setup / Health ─────────────────────────────────────────────────────

@app.command()
def setup():
    """Run server setup script (install ComfyUI, models, Python deps)."""
    from vfactory.core.doctor import run_setup_server
    run_setup_server()


@app.command()
def doctor():
    """Full environment health check: Python, ComfyUI, models, custom nodes, scoring."""
    from vfactory.core.doctor import run_doctor
    run_doctor()


# ── Character Management ──────────────────────────────────────────────

@app.command("init-character")
def init_character(
    char_id: str = typer.Argument(...),
    description: str = typer.Option("", "--description", "-d", help="Short character description"),
    trigger_token: str = typer.Option("", "--trigger", "-t", help="LoRA trigger token"),
):
    """Initialize a new character."""
    from vfactory.core.character_ops import init_character as _init
    _init(char_id, description=description, trigger_token=trigger_token)


@app.command("ingest-blender-refs")
def ingest_blender_refs(
    char_id: str = typer.Argument(...),
    source_dir: Path = typer.Argument(..., help="Directory containing Blender-rendered angle refs"),
):
    """Copy Blender angle renders into character refs."""
    from vfactory.core.character_ops import ingest_blender_refs as _ingest
    _ingest(char_id, source_dir=source_dir)


@app.command()
def status(char_id: str = typer.Argument(...)):
    """Show current pipeline state for a character."""
    from vfactory.core.character_ops import character_status
    character_status(char_id)


@app.command("list-characters")
def list_characters():
    """List all initialized characters."""
    from vfactory.core.character_ops import list_all_characters
    list_all_characters()


# ── Stage 1: Discovery ────────────────────────────────────────────────

@app.command("run-master-discovery")
def run_master_discovery(
    char_id: str = typer.Argument(...),
    count: int = typer.Option(0, "--sample-count", "--count", "-n",
                              help="Discovery samples to generate (0 = config default)"),
    shortlist_count: int = typer.Option(0, "--shortlist-count",
                                        help="Shortlist size to keep after diversity clustering"),
    mini: bool = typer.Option(False, "--mini",
                              help="Run a small Stage 1 discovery batch in a separate mini output dir"),
    mode: str = typer.Option("", "--mode",
                             help="Discovery mode: single, diversity_first, description_first, or hybrid"),
    backend: str = typer.Option("", "--backend",
                                help="Discovery backend: stylegan_ffhq, flux_discovery, or sdxl_discovery"),
    with_preview: bool = typer.Option(False, "--with-preview",
                                      help="Render optional Stage 1B photographic previews"),
    checkpoint: str = typer.Option("", "--checkpoint",
                                   help="Override checkpoint for flux_discovery/sdxl_discovery modes"),
    compare_checkpoints: str = typer.Option("", "--compare-checkpoints",
                                            help="Comma-separated checkpoints for Stage 1 A/B"),
    seed: int = typer.Option(0, "--seed", help="Base seed for reproducible discovery runs"),
    seed_set: str = typer.Option("", "--seed-set", help="Named discovery seed set, e.g. smoke"),
    dump_comfy_payload: bool = typer.Option(False, "--dump-comfy-payload",
                                            help="Write exact Comfy /prompt payloads under logs/"),
    strict_discovery: Optional[bool] = typer.Option(None, "--strict-discovery/--relaxed-discovery",
                                                     help="Enforce discovery portrait/prompt hard gates"),
    sdxl_cfg_scale: Optional[float] = typer.Option(None, "--sdxl-cfg-scale",
                                                    help="Override SDXL discovery CFG scale"),
    flux_guidance: Optional[float] = typer.Option(None, "--flux-guidance",
                                                   help="Override FLUX discovery guidance"),
):
    """Stage 1: Generate identity-discovery candidates."""
    from vfactory.core.stage1_discovery import run_master_discovery as _run, compare_discovery_checkpoints as _compare

    if compare_checkpoints.strip():
        _compare(
            char_id,
            checkpoints=compare_checkpoints,
            count=count,
            seed=seed or 424242,
            mini_mode=mini,
        )
        console.print(f"\nNext: vfactory select-master {char_id}")
        return

    _run(
        char_id,
        num_candidates=count,
        shortlist_count=shortlist_count,
        mode_override=mode,
        backend_override=backend,
        checkpoint_override=checkpoint,
        seed_base=seed,
        seed_set=seed_set,
        mini_mode=mini,
        with_preview=with_preview,
        dump_comfy_payload=dump_comfy_payload,
        strict_discovery=strict_discovery,
        sdxl_cfg_scale_override=sdxl_cfg_scale,
        flux_guidance_override=flux_guidance,
    )
    if mini:
        console.print(f"\nNext: inspect generated/master_face_candidates_mini for '{char_id}'")
        return
    console.print(f"\nNext: vfactory select-master {char_id}")


@app.command("compare-discovery-checkpoints")
def compare_discovery_checkpoints_cmd(
    char_id: str = typer.Argument(...),
    checkpoints: str = typer.Option("", "--checkpoints",
                                    help="Comma-separated checkpoint filenames for discovery A/B testing"),
    count: int = typer.Option(0, "--sample-count", "--count", "-n",
                              help="Samples per checkpoint (0 = config default)"),
    mini: bool = typer.Option(False, "--mini",
                              help="Run a small discovery A/B batch in the mini comparison dir"),
    seed: int = typer.Option(424242, "--seed", help="Shared base seed for all checkpoint runs"),
):
    """Run master discovery A/B tests across multiple checkpoints."""
    from vfactory.core.stage1_discovery import compare_discovery_checkpoints as _compare
    _compare(char_id, checkpoints=checkpoints, count=count, seed=seed, mini_mode=mini)


@app.command("select-master")
def select_master(
    char_id: str = typer.Argument(...),
    filename: str = typer.Option("", "--file", "-f", help="Filename to select"),
):
    """Select the master face from generated candidates. (Human checkpoint)"""
    from vfactory.core.stage1_discovery import select_master as _select
    _select(char_id, filename=filename)
    console.print(f"\nNext: vfactory build-identity-pack {char_id}")


# ── Stage 2: Identity Pack ────────────────────────────────────────────

@app.command("build-identity-pack")
def build_identity_pack(char_id: str = typer.Argument(...)):
    """Stage 2: Generate multi-angle identity reference pack."""
    from vfactory.core.stage2_identity import run_identity_pack
    run_identity_pack(char_id)
    console.print(f"\nNext: vfactory run-dataset-expansion {char_id}")


@app.command("compare-identity-backends")
def compare_identity_backends(
    char_id: str = typer.Argument(...),
    backends: Optional[str] = typer.Option(None, "--backends", "-b", help="Comma-separated backend IDs to test (default: all from compare_lab config)"),
    angles: Optional[str] = typer.Option(None, "--angles", "-a", help="Comma-separated angle names to test (default: all from compare_lab config)"),
):
    """Compare Stage 2 identity backends (instantid_sdxl / pulid_flux / infiniteyou).

    Writes outputs to generated/identity_pack_compare/{backend}/{angle}/.
    Does not modify canonical refs or affect Stage 3.
    """
    from vfactory.core.stage2_identity import run_identity_pack_compare
    backend_list = [b.strip() for b in backends.split(",")] if backends else None
    angle_list = [a.strip() for a in angles.split(",")] if angles else None
    run_identity_pack_compare(char_id, backend_overrides=backend_list, angle_overrides=angle_list)


@app.command("set-checkpoint")
def set_checkpoint(
    char_id: str = typer.Argument(...),
    checkpoint: str = typer.Argument(..., help="Checkpoint filename under models/checkpoints"),
):
    """Set the active checkpoint for a character."""
    from vfactory.character import load_character, save_character
    from vfactory.config import checkpoint_inventory, resolve_checkpoint_name
    from vfactory.core._helpers import _comfy, _require_comfy, _load_char, _validate_checkpoint_available

    char = _load_char(char_id)
    client = _comfy()
    _require_comfy(client)
    _validate_checkpoint_available(client, checkpoint)
    resolved_checkpoint = resolve_checkpoint_name(checkpoint)
    char["checkpoint"] = resolved_checkpoint
    save_character(char)
    console.print(f"[green]Checkpoint for '{char_id}' set to {resolved_checkpoint}[/green]")
    policy = checkpoint_inventory()
    if resolved_checkpoint == policy["compatibility"]["name"]:
        console.print("[yellow]Character is pinned to the compatibility checkpoint.[/yellow]")
    elif resolved_checkpoint == policy["recommended"]["name"]:
        console.print("[green]Character is pinned to the recommended production checkpoint.[/green]")


@app.command("use-compat-checkpoint")
def use_compat_checkpoint(char_id: str = typer.Argument(...)):
    """Set a character to the configured compatibility checkpoint."""
    from vfactory.config import checkpoint_settings
    compatibility = checkpoint_settings()["compatibility_checkpoint"]
    set_checkpoint(char_id, compatibility)


# ── Stage 3: Dataset Expansion ────────────────────────────────────────

@app.command("run-dataset-expansion")
def run_dataset_expansion(
    char_id: str = typer.Argument(...),
    mini: bool = typer.Option(False, "--mini", help="Run a small expansion batch for recipe debugging"),
    max_samples: Optional[int] = typer.Option(None, "--max-samples", min=1,
                                               help="Limit planned/generated samples"),
    profiles: Optional[str] = typer.Option(None, "--profiles",
                                           help="Comma-separated profile names to include"),
    seed_set: Optional[str] = typer.Option(None, "--seed-set", help="Named seed set, e.g. smoke"),
    preset: Optional[str] = typer.Option(None, "--preset", help="Expansion recipe preset"),
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint",
                                              help="Override checkpoint for recipe comparisons"),
):
    """Stage 3: Generate training images across all buckets."""
    from vfactory.core.stage3_expansion import run_dataset_expansion as _run
    _run(
        char_id,
        mini=mini,
        max_samples=max_samples,
        profiles=profiles,
        seed_set=seed_set,
        preset=preset,
        checkpoint_override=checkpoint,
    )
    console.print(f"\nNext: vfactory score {char_id}")


@app.command()
def score(char_id: str = typer.Argument(...)):
    """Score generated images for quality and face visibility."""
    from vfactory.core.stage3_expansion import run_scoring
    run_scoring(char_id)
    console.print(f"\nNext: vfactory review {char_id}")


@app.command()
def review(
    char_id: str = typer.Argument(...),
    auto: bool = typer.Option(False, "--auto", help="Auto-approve all non-rejected"),
):
    """Review scored images and record pass/reject decisions. (Human checkpoint)"""
    from vfactory.character import character_dir, set_state
    from vfactory.core._helpers import _load_char

    char = _load_char(char_id)
    cdir = character_dir(char_id)
    scorecards_dir = cdir / "review" / "scorecards"
    decisions_path = cdir / "review" / "decisions.json"

    all_items: list[dict] = []
    for sc_file in sorted(scorecards_dir.glob("*.json")):
        with open(sc_file) as f:
            sc = json.load(f)
        if isinstance(sc, list):
            all_items.extend(sc)

    if not all_items:
        console.print("[yellow]No scorecards found. Run score first.[/yellow]")
        raise typer.Exit(1)

    decisions: list[dict] = []
    if auto:
        for item in all_items:
            d = item.get("decision", "reject")
            final = "pass" if d in ("pass", "review") else "reject"
            decisions.append({**item, "decision": final})
        passed = sum(1 for d in decisions if d["decision"] == "pass")
        console.print(f"[yellow]Auto-approved {passed}/{len(decisions)} images.[/yellow]")
    else:
        console.print(f"\n{len(all_items)} images — [p]ass / [r]eject / [s]kip")
        for item in all_items:
            path = item.get("path", "?")
            pre = item.get("decision", "?")
            blur = item.get("blur_score", 0.0)
            face = item.get("face_visibility_score", 0.0)
            photo = item.get("photographic_score", 0.0)
            identity = item.get("identity_score")
            reason = item.get("decision_reason", "")
            identity_text = "None" if identity is None else f"{identity:.2f}"
            console.print(
                f"\n  {Path(path).name}  pre={pre}  blur={blur:.2f} face={face:.2f} "
                f"photo={photo:.2f} id={identity_text} reason={reason}"
            )
            default = "p" if pre == "pass" else "r"
            choice = typer.prompt("  [p/r/s]", default=default)
            if choice.lower() == "s":
                decisions.append({**item})
            else:
                final = "pass" if choice.lower() == "p" else "reject"
                decisions.append({**item, "decision": final})

    with open(decisions_path, "w") as f:
        json.dump(decisions, f, indent=2)

    passed = sum(1 for d in decisions if d.get("decision") == "pass")
    console.print(f"\n[green]Review done: {passed} approved.[/green]")
    set_state(char, "reviewed")
    console.print(f"\nNext: vfactory export-dataset {char_id}")


@app.command("export-dataset")
def export_dataset(char_id: str = typer.Argument(...)):
    """Assemble final train/val dataset with captions and manifest."""
    from vfactory.core.stage3_expansion import run_export
    run_export(char_id)
    console.print(f"\nNext: vfactory validate {char_id}")


@app.command("assess-export")
def assess_export(char_id: str = typer.Argument(...)):
    """Write a training-readiness report for the current exported dataset."""
    from vfactory.core.stage3_expansion import run_assess_export
    run_assess_export(char_id)


@app.command("compare-exports")
def compare_exports(
    left: Path = typer.Argument(..., help="Left dataset dir or manifest/export report path"),
    right: Path = typer.Argument(..., help="Right dataset dir or manifest/export report path"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir",
                                               help="Optional comparison output directory"),
):
    """Compare two exported datasets before training."""
    from vfactory.core.stage3_expansion import run_compare_exports
    run_compare_exports(left, right, output_dir)


@app.command("init-ab-eval")
def init_ab_eval(
    char_id: str = typer.Argument(...),
    seeds: str = typer.Option("101,202,303", "--seeds", help="Comma-separated seed grid"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir",
                                               help="Optional evaluation scaffold directory"),
):
    """Write a standard prompt grid, rubric, and results template for A/B LoRA evaluation."""
    from vfactory.core.stage3_expansion import run_init_ab_eval
    run_init_ab_eval(char_id, seeds, output_dir)


@app.command("recommend-calibration")
def recommend_calibration(
    char_id: str = typer.Argument(...),
    results_path: Path = typer.Argument(..., help="Filled A/B evaluation results JSON"),
    comparison_path: Optional[Path] = typer.Option(None, "--comparison",
                                                    help="Optional export_comparison.json path"),
):
    """Turn A/B evaluation results into threshold and dataset tuning suggestions."""
    from vfactory.core.stage3_expansion import run_recommend_calibration
    run_recommend_calibration(char_id, results_path, comparison_path)


@app.command()
def validate(char_id: str = typer.Argument(...)):
    """Run fixed-seed validation renders to check identity consistency."""
    from vfactory.core.stage3_expansion import run_validation
    run_validation(char_id)


@app.command()
def test(
    smoke: bool = typer.Option(False, "--smoke", help="Run the fast smoke subset only."),
):
    """Run unit tests for the current checkout."""
    from vfactory.core.character_ops import run_tests
    run_tests(smoke=smoke)


# ── Full Pipeline ─────────────────────────────────────────────────────

@app.command()
def autopipeline(
    char_id: str = typer.Argument(...),
    auto_review: bool = typer.Option(
        False, "--auto-review",
        help="Auto-approve review stage instead of prompting",
    ),
):
    """Run pipeline automatically, resuming from current state.

    Stops before human checkpoints (select-master, review) unless
    --auto-review is passed for the review stage.
    Select-master always requires human input.
    """
    from vfactory.character import (
        PIPELINE_STATES, load_character, character_dir, set_state,
    )
    from vfactory.core._helpers import _load_char, _require_scoring_runtime
    from vfactory.core.stage1_discovery import run_master_discovery
    from vfactory.core.stage2_identity import run_identity_pack
    from vfactory.core.stage3_expansion import (
        run_dataset_expansion, run_scoring, run_export, run_validation,
    )

    _require_scoring_runtime("vfactory autopipeline")
    char = _load_char(char_id)
    state = char.get("pipeline_state", "created")

    console.print(f"[bold]Autopipeline '{char_id}'[/bold] — current state: [cyan]{state}[/cyan]")

    def _already_done(target_state: str) -> bool:
        try:
            return PIPELINE_STATES.index(state) >= PIPELINE_STATES.index(target_state)
        except ValueError:
            return False

    # Stage 1: master discovery
    if not _already_done("master_discovery_done"):
        if not _already_done("refs_ingested"):
            console.print("\n[yellow]No Blender refs ingested — skipping to txt2img discovery.[/yellow]")
        run_master_discovery(char_id)
        char = load_character(char_id)
        state = char["pipeline_state"]

    # Human checkpoint: select-master
    if not _already_done("master_selected"):
        console.print(f"\n[bold yellow]STOP: Human checkpoint — select master face.[/bold yellow]")
        console.print(f"  vfactory select-master {char_id}")
        console.print(f"  Then re-run: vfactory autopipeline {char_id}")
        raise typer.Exit(0)

    # Stage 2: identity pack
    if not _already_done("identity_pack_complete"):
        run_identity_pack(char_id)
        char = load_character(char_id)
        state = char["pipeline_state"]

    # Stage 3: dataset expansion
    if not _already_done("dataset_expanded"):
        run_dataset_expansion(char_id)
        char = load_character(char_id)
        state = char["pipeline_state"]

    # Score
    if not _already_done("scored"):
        run_scoring(char_id)
        char = load_character(char_id)
        state = char["pipeline_state"]

    # Review — human unless --auto-review
    if not _already_done("reviewed"):
        if not auto_review:
            console.print(f"\n[bold yellow]STOP: Human checkpoint — review scored images.[/bold yellow]")
            console.print(f"  vfactory review {char_id}")
            console.print(f"  Or run with --auto-review to skip:")
            console.print(f"  vfactory autopipeline {char_id} --auto-review")
            raise typer.Exit(0)
        else:
            cdir = character_dir(char_id)
            scorecards_dir = cdir / "review" / "scorecards"
            decisions_path = cdir / "review" / "decisions.json"
            all_items: list[dict] = []
            for sc_file in sorted(scorecards_dir.glob("*.json")):
                with open(sc_file) as f:
                    sc = json.load(f)
                if isinstance(sc, list):
                    all_items.extend(sc)
            decisions = []
            for item in all_items:
                d = item.get("decision", "reject")
                final = "pass" if d in ("pass", "review") else "reject"
                decisions.append({**item, "decision": final})
            with open(decisions_path, "w") as f:
                json.dump(decisions, f, indent=2)
            passed = sum(1 for d in decisions if d["decision"] == "pass")
            console.print(f"[yellow]Auto-approved {passed}/{len(decisions)} images.[/yellow]")
            char = load_character(char_id)
            set_state(char, "reviewed")
            state = "reviewed"

    # Export
    if not _already_done("exported"):
        run_export(char_id)
        char = load_character(char_id)
        state = char["pipeline_state"]

    # Validate
    if not _already_done("validated"):
        run_validation(char_id)

    console.print(f"\n[bold green]Pipeline complete for '{char_id}'.[/bold green]")


# ── Version ───────────────────────────────────────────────────────────

@app.command()
def version():
    """Print the vFactory version."""
    console.print(f"vFactory v{__version__}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
