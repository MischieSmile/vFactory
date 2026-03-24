"""Stage 3 dataset expansion logic.

Extracted from the monolithic ``automation.character_factory.cli`` module.
This module contains expansion prompt helpers, the main dataset expansion
entry-point, scoring, export, assessment, comparison, A/B evaluation
scaffolding, calibration recommendation, and validation operations that
orchestrate Stage 3 of the character-factory pipeline.

Upstream helper modules (character, config, dataset_expansion,
dataset_curation, exporter, dataset_evaluation, runner, scoring) are still
imported from ``automation.character_factory.*`` until they are migrated
into the new package layout.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from vfactory.core._helpers import (
    _as_prompt_list,
    _checkpoint_label,
    _checkpoint_policy,
    _comfy,
    _join_prompt_parts,
    _load_char,
    _pick_prompt_value,
    _project_root,
    _require_comfy,
    _require_scoring_runtime,
    _validate_checkpoint_available,
)
from vfactory.core.stage2_identity import (
    _print_checkpoint_fallback,
    _resolve_checkpoint_for_stage,
    _validated_identity_refs,
    _write_contact_sheet,
)

console = Console()


# ── Expansion prompt helpers ──────────────────────────────────────────────


def _compose_expansion_prompt(char: dict, gen_cfg: dict, bucket: dict) -> str:
    parts = [
        _pick_prompt_value(bucket.get("capture_styles") or gen_cfg.get("capture_styles")),
        char.get("description", ""),
        bucket.get("framing", ""),
        _pick_prompt_value(bucket.get("camera_angles")),
        _pick_prompt_value(bucket.get("lens_profiles")),
        _pick_prompt_value(bucket.get("lighting_profiles")),
        _pick_prompt_value(bucket.get("scene_profiles")),
        _pick_prompt_value(bucket.get("outfit_profiles")),
        _pick_prompt_value(bucket.get("posture_profiles")),
        _pick_prompt_value(bucket.get("expression_profiles")),
    ]
    parts.extend(_as_prompt_list(bucket.get("prompt_tags") or gen_cfg.get("prompt_tags")))
    return _join_prompt_parts(parts)


def _compose_expansion_negative_prompt(char: dict, gen_cfg: dict, bucket: dict) -> str:
    parts = [
        char.get("negative_prompt", "ugly, deformed"),
        _join_prompt_parts(_as_prompt_list(gen_cfg.get("negative_prompt_additions"))),
        _join_prompt_parts(_as_prompt_list(bucket.get("negative_prompt_additions"))),
    ]
    return _join_prompt_parts(parts)


def _choose_expansion_ref(
    bucket: dict,
    master_imgs: list[Path],
    id_pack_imgs: list[Path],
) -> Path:
    strategy = bucket.get("ref_pool", "mixed")
    mixed = id_pack_imgs + master_imgs

    if strategy == "master_only" and master_imgs:
        return random.choice(master_imgs)
    if strategy == "identity_pack_only" and id_pack_imgs:
        return random.choice(id_pack_imgs)
    if strategy == "master_priority" and master_imgs:
        if not id_pack_imgs or random.random() < 0.7:
            return random.choice(master_imgs)
    if mixed:
        return random.choice(mixed)
    raise ValueError("No identity refs available for dataset expansion")


# ── Pipeline operations ───────────────────────────────────────────────────


def run_dataset_expansion(
    char_id: str,
    *,
    mini: bool = False,
    max_samples: Optional[int] = None,
    profiles: Optional[str] = None,
    seed_set: Optional[str] = None,
    preset: Optional[str] = None,
    checkpoint_override: Optional[str] = None,
) -> None:
    from automation.character_factory.character import character_dir, collect_image_files, set_state
    from automation.character_factory.dataset_expansion import identity_pack_preflight, load_dataset_expansion_settings, run_dataset_expansion as _run_dataset_expansion
    from automation.character_factory.config import global_config

    char = _load_char(char_id)
    client = _comfy()
    _require_comfy(client)

    cdir = character_dir(char_id)
    glob_cfg = global_config()
    defaults = glob_cfg.get("defaults", {})

    # Prefer identity pack refs, fall back to master face.
    # Stage 2 exports canonical flat files to refs/identity_pack/<angle>.png.
    # Read from that flat directory (no recursion) — the generated/identity_pack/
    # sub-tree uses angle-named subdirectories which are pruned as non_image_file
    # by collect_image_files and should not be scanned directly.
    id_pack_dir = cdir / "refs" / "identity_pack"
    settings = load_dataset_expansion_settings()
    preflight = identity_pack_preflight(cdir, settings)
    if preflight.get("excluded_refs"):
        for report in preflight["excluded_refs"]:
            console.print(f"[yellow]Excluded identity-pack artifact {Path(report['path']).name}: {report['reason']}[/yellow]")
    if settings.preconditions.require_identity_pack_complete and not preflight["complete"]:
        console.print("[red]Dataset expansion blocked: identity pack is incomplete.[/red]")
        for view_name, reason in sorted(preflight["incomplete_views"].items()):
            console.print(f"  - {view_name}: {reason}")
        raise typer.Exit(1)

    raw_id_pack_imgs, excluded_id_pack = collect_image_files(id_pack_dir, recursive=False)
    raw_master_imgs, excluded_master = collect_image_files(cdir / "refs" / "master_face", recursive=False)
    for report in excluded_id_pack + excluded_master:
        console.print(f"[yellow]Excluded reference {Path(report['path']).name}: {report['reason']}[/yellow]")
    id_pack_imgs, invalid_id_pack_reports = _validated_identity_refs(raw_id_pack_imgs, min_face_visibility=0.10)
    master_imgs, invalid_master_reports = _validated_identity_refs(raw_master_imgs, min_face_visibility=0.10)
    for report in invalid_id_pack_reports + invalid_master_reports:
        if report["valid"]:
            continue
        console.print(f"[yellow]Skipping invalid ref {Path(report['path']).name}: {report['reason']}[/yellow]")
    if not (id_pack_imgs or master_imgs):
        console.print("[red]No identity refs found. Build identity pack first.[/red]")
        raise typer.Exit(1)

    output_dir = cdir / "generated" / ("dataset_expansion_mini" if mini else "dataset_expansion")
    profile_names = [item.strip() for item in str(profiles or "").split(",") if item.strip()]
    from automation.character_factory.config import resolve_stage_checkpoint

    expansion_checkpoint = resolve_stage_checkpoint("dataset_expansion", checkpoint_override or None)
    resolved_checkpoint = str(expansion_checkpoint["checkpoint"])
    manifest = _run_dataset_expansion(
        char_id=char_id,
        char=char,
        checkpoint=resolved_checkpoint,
        client=client,
        output_root=output_dir,
        master_images=master_imgs,
        identity_pack_images=id_pack_imgs,
        recipe_preset=preset,
        mini=mini,
        max_samples=max_samples,
        profile_names=profile_names,
        seed_set=seed_set,
    )
    generated_total = sum(len(sample.get("outputs", [])) for sample in manifest.get("generated_samples", []))
    backend_runtime = dict((manifest.get("planning_report") or {}).get("backend_runtime") or {})
    runtime_options = dict((manifest.get("planning_report") or {}).get("runtime_options") or {})
    if backend_runtime:
        console.print(
            f"  Backend: {backend_runtime.get('backend_name')} | VAE: {backend_runtime.get('vae_name')} | "
            f"decode: {backend_runtime.get('decode_mode')} | latent: {backend_runtime.get('latent_source')}"
        )
        warning = str(backend_runtime.get("warning") or "").strip()
        if warning:
            console.print(f"  [yellow]{warning}[/yellow]")
    if runtime_options:
        console.print(
            f"  Recipe: {runtime_options.get('preset')} | mini: {runtime_options.get('mini_mode')} | "
            f"planned: {runtime_options.get('planned_sample_count')}"
        )
        preset_warning = str(runtime_options.get("preset_warning") or "").strip()
        if preset_warning:
            console.print(f"  [yellow]{preset_warning}[/yellow]")
    console.print(f"  Checkpoint: {resolved_checkpoint} ({expansion_checkpoint['source']})")
    console.print(
        f"Dataset expansion planned {manifest.get('planned_sample_count', 0)} structured samples "
        f"using {len(id_pack_imgs) + len(master_imgs)} identity refs"
    )
    for profile_name, count in sorted((manifest.get("distributions", {}).get("profile") or {}).items()):
        console.print(f"  {profile_name}: [green]{count}[/green] planned")
    console.print(f"[green]Expansion complete: {generated_total} images[/green]")
    console.print(f"  {output_dir / 'expansion_manifest.json'}")
    if runtime_options.get("mini_mode") and (manifest.get("planning_report") or {}).get("mini_report"):
        console.print(f"  {(manifest.get('planning_report') or {}).get('mini_report')}")
    if not runtime_options.get("mini_mode"):
        set_state(char, "dataset_expanded")


def run_scoring(char_id: str) -> None:
    from automation.character_factory.character import character_dir, set_state
    from automation.character_factory.dataset_curation import curate_dataset

    _require_scoring_runtime("vfactory score")
    char = _load_char(char_id)
    cdir = character_dir(char_id)
    report = curate_dataset(char_id)
    summary = report.get("summary", {})
    passed = int(summary.get("pass", 0))
    review_n = int(summary.get("review", 0))
    rejected = int(summary.get("reject", 0))
    selected = int(summary.get("selected", 0))
    not_selected = int(summary.get("not_selected", 0))
    total = int(summary.get("total_generated", 0))

    console.print(f"Scored {total} images:")
    console.print(f"  [green]Pass: {passed}[/green]  [yellow]Review: {review_n}[/yellow]  [red]Reject: {rejected}[/red]")
    console.print(f"  [green]Selected: {selected}[/green]  [yellow]Not selected: {not_selected}[/yellow]")
    reject_reason_counts = dict(summary.get("rejection_reasons", {}))
    if reject_reason_counts:
        top_reasons = sorted(reject_reason_counts.items(), key=lambda entry: entry[1], reverse=True)[:3]
        formatted = ", ".join(f"{reason}={count}" for reason, count in top_reasons)
        console.print(f"  Top reject reasons: {formatted}")
    calibration_counts = dict(summary.get("calibration_buckets", {}))
    if calibration_counts:
        formatted = ", ".join(f"{name}={count}" for name, count in sorted(calibration_counts.items()))
        console.print(f"  Calibration buckets: {formatted}")
    diagnostics_dir = cdir / "generated" / "dataset_expansion" / "diagnostics"
    console.print(f"  diagnostics: {diagnostics_dir / 'report.md'}")
    set_state(char, "scored")


def run_export(char_id: str) -> None:
    from automation.character_factory.exporter import export_dataset
    from automation.character_factory.character import set_state

    _load_char(char_id)  # validate exists
    try:
        manifest = export_dataset(char_id)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Dataset exported: {manifest['total']} images[/green]")
    console.print(f"  train={manifest['train']} val={manifest['val']}")
    from automation.character_factory.character import character_dir
    console.print(f"  {character_dir(char_id) / 'dataset' / 'manifest.json'}")
    console.print(f"  {character_dir(char_id) / 'dataset' / 'export_report.md'}")
    console.print(f"  {character_dir(char_id) / 'dataset' / 'readiness.md'}")
    char = _load_char(char_id)
    set_state(char, "exported")


def run_assess_export(char_id: str) -> None:
    from automation.character_factory.character import character_dir
    from automation.character_factory.dataset_evaluation import write_export_readiness

    _load_char(char_id)
    dataset_dir = character_dir(char_id) / "dataset"
    readiness = write_export_readiness(dataset_dir)
    console.print(
        f"[green]Export readiness: {readiness['score']['overall']} "
        f"({readiness['score']['bucket']})[/green]"
    )
    console.print(f"  {dataset_dir / 'readiness.md'}")


def run_compare_exports(left: Path, right: Path, output_dir: Optional[Path]) -> None:
    from automation.character_factory.dataset_evaluation import compare_exports

    report = compare_exports(left, right, output_dir=output_dir)
    out_dir = Path(output_dir).expanduser() if output_dir else Path(report["right"]["path"]) / "comparisons"
    console.print("[green]Export comparison written[/green]")
    console.print(f"  {out_dir / 'export_comparison.md'}")


def run_init_ab_eval(char_id: str, seeds: str, output_dir: Optional[Path]) -> None:
    from automation.character_factory.character import character_dir
    from automation.character_factory.dataset_evaluation import write_ab_evaluation_scaffold

    char = _load_char(char_id)
    parsed_seeds = [int(part.strip()) for part in seeds.split(",") if part.strip()] if seeds.strip() else [101, 202, 303]
    destination = output_dir or (character_dir(char_id) / "evaluation" / "ab_lora")
    scaffold = write_ab_evaluation_scaffold(
        character_id=char_id,
        trigger_token=str(char.get("trigger_token") or char_id),
        output_dir=destination,
        seeds=parsed_seeds,
    )
    console.print("[green]A/B evaluation scaffold written[/green]")
    console.print(f"  {scaffold['prompt_grid_path']}")
    console.print(f"  {scaffold['results_template_path']}")
    console.print(f"  {scaffold['rubric_path']}")


def run_recommend_calibration(char_id: str, results_path: Path, comparison_path: Optional[Path]) -> None:
    from automation.character_factory.character import character_dir
    from automation.character_factory.dataset_evaluation import (
        generate_calibration_recommendations,
        resolve_export_bundle,
        summarize_ab_results,
        write_calibration_recommendations,
    )

    _load_char(char_id)
    dataset_dir = character_dir(char_id) / "dataset"
    readiness_bundle = resolve_export_bundle(dataset_dir)
    readiness = readiness_bundle.get("readiness") or {}
    if not readiness:
        from automation.character_factory.dataset_evaluation import write_export_readiness
        readiness = write_export_readiness(dataset_dir)
    ab_summary = summarize_ab_results(results_path)
    comparison = {}
    if comparison_path and comparison_path.exists():
        comparison = json.loads(comparison_path.read_text())
    output_dir = results_path.parent
    payload = write_calibration_recommendations(
        output_dir=output_dir,
        readiness=readiness,
        ab_summary=ab_summary,
        comparison=comparison or None,
    )
    console.print(f"[green]Calibration recommendations written ({len(payload['recommendations'])} items)[/green]")
    console.print(f"  {output_dir / 'calibration_recommendations.md'}")


def run_validation(char_id: str) -> None:
    from automation.character_factory.character import character_dir, set_state
    from automation.character_factory.runner import run_workflow
    from automation.character_factory.config import global_config, resolve_checkpoint_name, validation_config

    char = _load_char(char_id)
    client = _comfy()
    _require_comfy(client)

    cdir = character_dir(char_id)
    val_cfg = validation_config()
    glob_cfg = global_config()
    defaults = glob_cfg.get("defaults", {})
    prompts = val_cfg.get("prompts", [])
    settings = val_cfg.get("settings", {})

    master_imgs = (
        list((cdir / "refs" / "master_face").glob("*.png"))
        + list((cdir / "refs" / "master_face").glob("*.jpg"))
    )
    ref_path = str(master_imgs[0]) if master_imgs else None

    output_dir = cdir / "generated" / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"Validation: {len(prompts)} fixed prompts...")
    results = []
    for pcfg in prompts:
        name = pcfg["name"]
        seed = pcfg.get("seed", 42)
        imgs_per = settings.get("images_per_prompt", 2)
        params = {
            "checkpoint": resolve_checkpoint_name(
                char.get("checkpoint") or _checkpoint_policy()["effective_default"]["name"]
            ),
            "width": settings.get("width", 1024),
            "height": settings.get("height", 1024),
            "steps": settings.get("steps", 30),
            "cfg_scale": settings.get("cfg_scale", 7.0),
            "sampler": defaults.get("sampler", "euler"),
            "scheduler": defaults.get("scheduler", "normal"),
            "positive_prompt": f"{char.get('description', '')}, {pcfg['prompt']}",
            "negative_prompt": char.get("negative_prompt", "ugly, deformed"),
            "output_prefix": f"{char_id}_val_{name}",
            "seed": seed,
        }
        imgs = run_workflow(
            client, "04",
            params=params,
            output_dir=output_dir / name,
            ref_image_path=ref_path,
            identity_weight=0.8,
            count=imgs_per,
        )
        results.extend(imgs)
        console.print(f"  {name}: [green]done[/green]")

    console.print(f"[green]Validation complete: {len(results)} images[/green]")
    set_state(char, "validated")
