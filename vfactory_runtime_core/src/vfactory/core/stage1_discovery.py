"""Stage 1 master-face discovery logic.

Extracted from the monolithic ``automation.character_factory.cli`` module.
This module contains the discovery operation functions that orchestrate
master-face candidate generation, checkpoint comparison A/B testing, and
master-face selection for the character-factory pipeline.

Upstream helper modules (discovery, character, config, comfy, scoring,
discovery_backends) are still imported from ``automation.character_factory.*``
until they are migrated into the new package layout.
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console

from automation.character_factory.discovery import (
    build_discovery_manifest as _build_discovery_manifest,
    build_discovery_negative_prompt as _compose_discovery_negative_prompt,
    build_discovery_prompt as _compose_discovery_prompt,
    cluster_discovery_candidates as _cluster_discovery_candidates,
    discovery_mode as _discovery_mode,
    discovery_candidate_paths as _discovery_candidate_paths,
    discovery_checkpoint_summary as _discovery_checkpoint_summary,
    discovery_generation_backend as _discovery_generation_backend,
    discovery_identity_backend as _discovery_identity_backend,
    load_discovery_stage_config as _load_discovery_stage_config,
    resolve_discovery_backend as _resolve_discovery_backend,
    resolve_discovery_generation_plan as _resolve_discovery_generation_plan,
    score_discovery_candidates as _score_discovery_candidates,
    write_discovery_progress as _write_discovery_progress,
    write_preview_manifest as _write_preview_manifest,
)

from vfactory.core._helpers import (
    _checkpoint_label,
    _checkpoint_policy,
    _comfy,
    _load_char,
    _project_root,
    _require_comfy,
    _require_scoring_runtime,
    _validate_checkpoint_available,
)
from vfactory.core.stage2_identity import (
    _print_checkpoint_fallback,
    _resolve_checkpoint_for_stage,
    _write_contact_sheet,
)

console = Console()


# ── Helpers (stage-1 local) ───────────────────────────────────────────────

def _blender_ref_images(cdir: Path) -> tuple[list[Path], str]:
    from automation.character_factory.config import global_identity_refs_dir
    from automation.character_factory.character import collect_image_files

    local_refs, _excluded_local = collect_image_files(cdir / "refs" / "blender_angles", recursive=False)
    if local_refs:
        return local_refs, "character"

    global_dir = global_identity_refs_dir()
    if not global_dir.exists():
        return [], "missing"

    global_refs, _excluded_global = collect_image_files(global_dir, recursive=False)
    if global_refs:
        return global_refs, "global"
    return [], "missing"


# ── Pipeline operation functions ──────────────────────────────────────────

def run_master_discovery(
    char_id: str,
    num_candidates: int = 0,
    shortlist_count: int = 0,
    mode_override: str = "",
    backend_override: str = "",
    checkpoint_override: str = "",
    output_dir_override: Optional[Path] = None,
    seed_base: int = 0,
    seed_set: str = "",
    update_state: bool = True,
    mini_mode: bool = False,
    with_preview: bool = False,
    dump_comfy_payload: bool = False,
    strict_discovery: Optional[bool] = None,
    sdxl_cfg_scale_override: Optional[float] = None,
    flux_guidance_override: Optional[float] = None,
) -> None:
    from automation.character_factory.character import character_dir, set_state
    from automation.character_factory.config import generation_config
    from automation.character_factory.discovery_backends.base import DiscoveryGenerationRequest, DiscoveryPreviewRequest

    char = _load_char(char_id)

    cdir = character_dir(char_id)
    stage_cfg = _load_discovery_stage_config(generation_config().get("master_face_discovery", {}))
    if shortlist_count:
        stage_cfg = stage_cfg.__class__(**{**stage_cfg.__dict__, "shortlist_count": max(1, int(shortlist_count))})
    n = num_candidates or (stage_cfg.mini_candidate_count if mini_mode else stage_cfg.sample_count)
    output_dir = output_dir_override or (
        cdir / ("generated/master_face_candidates_mini" if mini_mode else "generated/master_face_candidates")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_mode, backend_plan, backend_notes = _resolve_discovery_generation_plan(
        stage_cfg,
        mode_override=mode_override,
        backend_override=backend_override,
    )
    requested_backend_name = (
        str(backend_override).strip().lower()
        if backend_override
        else "+".join(
            [
                stage_cfg.backend if resolved_mode != "description_first" else stage_cfg.description_backend,
                stage_cfg.description_backend if resolved_mode == "hybrid" else "",
            ]
        ).strip("+")
    )
    fallback_note = "; ".join(note for note in backend_notes if note)
    effective_backend_name = "+".join(entry["effective_backend"] for entry in backend_plan)
    effective_runtime_target = ", ".join(str(entry["availability_reason"]) for entry in backend_plan)
    blender_refs, blender_ref_source = _blender_ref_images(cdir)
    checkpoint_override = str(checkpoint_override or "").strip()
    resolved_seed_set = str(seed_set or "").strip().lower()
    if resolved_seed_set == "smoke" and not seed_base:
        base_seed = 101
    else:
        base_seed = seed_base or random.randint(0, 2**32 - 1)
    effective_strict_discovery = bool(strict_discovery) if strict_discovery is not None else (resolved_mode == "hybrid")
    stage_cfg = stage_cfg.__class__(**{**stage_cfg.__dict__, "strict_discovery": effective_strict_discovery})
    run_label = "mini discovery" if mini_mode else "master face discovery"
    console.print(f"Generating {n} {run_label} candidates for '{char_id}'...")
    console.print(f"  Discovery mode: {resolved_mode}")
    console.print(f"  Requested backend: {requested_backend_name or stage_cfg.backend}")
    console.print(f"  Effective backend: {effective_backend_name}")
    console.print(f"  Effective runtime target: {effective_runtime_target}")
    console.print(f"  Identity backend: {_discovery_identity_backend(stage_cfg)}")
    console.print(f"  Strict discovery: {effective_strict_discovery}")
    if resolved_seed_set:
        console.print(f"  Seed set: {resolved_seed_set}")
    if dump_comfy_payload:
        console.print(f"  Dumping Comfy payloads: {_project_root() / 'logs' / 'comfy_payloads'}")
    if fallback_note:
        console.print(f"[yellow]Backend fallback: {fallback_note}[/yellow]")
    if blender_refs:
        console.print(
            f"  Blender refs detected: {len(blender_refs)} from {blender_ref_source} refs "
            f"(stage 1 does not use them for identity or pose conditioning)"
        )
    else:
        console.print("  [dim]Stage 1 discovery does not require Blender refs or identity conditioning.[/dim]")
    if mini_mode:
        console.print(f"  Mini output dir: {output_dir}")
    if len(backend_plan) == 1:
        sample_counts = [int(n)]
    elif resolved_mode == "hybrid":
        raw_weights = [
            float(
                stage_cfg.hybrid_allocation.get(str(entry["requested_backend"]), 0.0)
                or stage_cfg.hybrid_allocation.get(str(entry["effective_backend"]), 0.0)
                or 1.0
            )
            for entry in backend_plan
        ]
        total_weight = sum(raw_weights) or float(len(raw_weights))
        sample_counts = [int((int(n) * weight) // total_weight) for weight in raw_weights]
        while sum(sample_counts) < int(n):
            best_index = max(
                range(len(sample_counts)),
                key=lambda index: ((raw_weights[index] / total_weight) * int(n)) - sample_counts[index],
            )
            sample_counts[best_index] += 1
    else:
        sample_counts = [int(n) // len(backend_plan)] * len(backend_plan)
        for index in range(int(n) % len(backend_plan)):
            sample_counts[index % len(sample_counts)] += 1
    for entry, sample_count_for_backend in zip(backend_plan, sample_counts):
        console.print(
            f"  Allocation: {entry['effective_backend']} <- {entry['requested_backend']} = {sample_count_for_backend}"
        )
    candidates = []
    for plan_index, (plan_entry, sample_count_for_backend) in enumerate(zip(backend_plan, sample_counts)):
        if int(sample_count_for_backend) <= 0:
            continue
        backend = plan_entry["backend"]
        backend_name = str(plan_entry["effective_backend"])
        effective_checkpoint_override = checkpoint_override
        if effective_checkpoint_override and not getattr(backend, "supports_checkpoint_override", False):
            console.print(
                f"[yellow]Checkpoint override ignored for backend '{backend_name}'; "
                "checkpoint overrides only apply to flux_discovery/sdxl_discovery backends.[/yellow]"
            )
            effective_checkpoint_override = ""
        generated = backend.generate_candidates(
            DiscoveryGenerationRequest(
                char_id=char_id,
                char=char,
                output_dir=output_dir,
                sample_count=int(sample_count_for_backend),
                seed_base=base_seed + (plan_index * 50_000),
                stage_cfg=stage_cfg.__class__(**{**stage_cfg.__dict__, "discovery_mode": resolved_mode}),
                checkpoint_override=effective_checkpoint_override,
                dump_comfy_payload=dump_comfy_payload,
                sdxl_cfg_scale_override=sdxl_cfg_scale_override,
                flux_guidance_override=flux_guidance_override,
            )
        )
        for candidate in generated:
            candidate.metadata.setdefault("requested_backend", str(plan_entry["requested_backend"]))
            candidate.metadata.setdefault("effective_backend", backend_name)
            candidate.metadata.setdefault("fallback_used", bool(plan_entry["fallback_used"]))
            candidate.metadata.setdefault("fallback_reason", str(plan_entry["fallback_reason"]))
            candidate.metadata.setdefault("discovery_mode", resolved_mode)
        candidates.extend(generated)
    _write_discovery_progress(output_dir, candidates)
    scores = _score_discovery_candidates(output_dir, stage_cfg.__class__(**{**stage_cfg.__dict__, "discovery_mode": resolved_mode}), char=char)
    score_path = output_dir / "discovery_scores.json"
    with open(score_path, "w") as f:
        json.dump(scores, f, indent=2)
    preview_manifest_path: Optional[Path] = None
    preview_count = 0
    effective_preview_backend_name = ""
    preview_fallback_note = ""
    if with_preview and stage_cfg.enable_preview_render:
        shortlisted_candidates = [item for item in scores if item.get("diversity_shortlist")]
        if not shortlisted_candidates:
            console.print("[yellow]Preview skipped: no shortlisted discovery candidates available.[/yellow]")
        else:
            try:
                preview_backend, preview_backend_name, preview_fallback = _resolve_discovery_backend(
                    stage_cfg,
                    backend_override=stage_cfg.preview_backend,
                    preview=True,
                )
                effective_preview_backend_name = preview_backend_name
                preview_fallback_note = preview_fallback
                if preview_fallback:
                    console.print(f"[yellow]Preview backend fallback: {preview_fallback}[/yellow]")
                preview_output_dir = output_dir / "preview"
                previews = preview_backend.render_preview(
                    DiscoveryPreviewRequest(
                        char_id=char_id,
                        char=char,
                        output_dir=preview_output_dir,
                        shortlisted_candidates=shortlisted_candidates,
                        preview_count_per_candidate=stage_cfg.preview_count_per_candidate,
                        seed_base=base_seed + 900_000,
                        stage_cfg=stage_cfg.__class__(**{**stage_cfg.__dict__, "backend": preview_backend_name}),
                        dump_comfy_payload=dump_comfy_payload,
                        sdxl_cfg_scale_override=sdxl_cfg_scale_override,
                        flux_guidance_override=flux_guidance_override,
                    )
                )
                preview_manifest_path = _write_preview_manifest(
                    output_dir=preview_output_dir,
                    backend_name=preview_backend_name,
                    previews=previews,
                    requested_backend=stage_cfg.preview_backend,
                    fallback_reason=preview_fallback,
                )
                preview_count = len(previews)
            except Exception as exc:
                console.print(f"[yellow]Preview skipped: {exc}[/yellow]")
    manifest = _build_discovery_manifest(
        char_id=char_id,
        output_dir=output_dir,
        checkpoint_resolution={
            "checkpoint": effective_runtime_target,
            "checkpoint_role": "master_discovery",
            "source": "backend_runtime",
            "stage": "master_discovery",
        },
        raw_cfg=stage_cfg.__class__(**{**stage_cfg.__dict__, "discovery_mode": resolved_mode}),
        scores=scores,
        requested_count=n,
        mini_mode=mini_mode,
        requested_backend_name=requested_backend_name,
        effective_backend_name=effective_backend_name,
        fallback_note=fallback_note,
        preview_requested=with_preview,
        requested_preview_backend_name=str(stage_cfg.preview_backend or "").strip().lower(),
        effective_preview_backend_name=effective_preview_backend_name,
        preview_fallback_note=preview_fallback_note,
        preview_manifest_path=str(preview_manifest_path) if preview_manifest_path else "",
        preview_count=preview_count,
    )
    manifest_path = output_dir / "discovery_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    results = [candidate.image_path for candidate in candidates]
    valid_paths = [Path(item["path"]) for item in scores if not item.get("hard_rejected")]
    sheet_path = _write_contact_sheet(
        valid_paths or results,
        output_dir / "contact_sheet.jpg",
        cols=stage_cfg.contact_sheet_cols,
    )
    hard_rejected = sum(1 for item in scores if item.get("hard_rejected"))
    valid = sum(1 for item in scores if not item.get("hard_rejected"))
    clusters = len({item.get("cluster_id") for item in scores if item.get("cluster_id") is not None})
    shortlisted = sum(1 for item in scores if item.get("diversity_shortlist"))
    if not results:
        console.print("[red]Master discovery produced no candidates.[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Generated {len(results)} candidates → {output_dir}[/green]")
    if sheet_path:
        console.print(f"[green]Contact sheet → {sheet_path}[/green]")
    console.print(f"[green]Discovery manifest → {manifest_path}[/green]")
    if preview_manifest_path:
        console.print(f"[green]Preview manifest → {preview_manifest_path}[/green]")
    console.print(
        f"[green]Discovery summary:[/green] generated={len(scores)} hard_rejected={hard_rejected} "
        f"valid={valid} diversity_clusters={clusters} shortlisted={shortlisted}"
    )
    for item in scores:
        if item.get("hard_rejected"):
            console.print(
                f"  [yellow]reject[/yellow] {Path(item['path']).name}  reason={item.get('hard_reject_reason') or 'unknown'}"
            )
    for item in scores:
        if item.get("diversity_shortlist"):
            console.print(
                f"  [green]shortlist[/green] {Path(item['path']).name}  cluster={item.get('diversity_cluster_id')}  "
                f"distance={float(item.get('diversity_distance_to_cluster_center', 0.0)):.3f}  "
                f"concept={float(item.get('concept_match_score', 0.0)):.3f}  "
                f"score={float(item.get('final_discovery_score', item.get('quality_score', 0.0))):.3f}"
            )
    if valid == 0:
        console.print("[red]All discovery candidates failed catastrophic checks.[/red]")
        raise typer.Exit(1)
    if update_state and not mini_mode:
        set_state(char, "master_discovery_done")


def compare_discovery_checkpoints(
    char_id: str,
    *,
    checkpoints: str,
    count: int,
    seed: int,
    mini_mode: bool = False,
) -> None:
    from automation.character_factory.character import character_dir
    from automation.character_factory.config import generation_config, global_config, checkpoint_inventory

    _require_scoring_runtime("vfactory compare-discovery-checkpoints")
    checkpoint_policy = checkpoint_inventory()
    stage_cfg = _load_discovery_stage_config(generation_config().get("master_face_discovery", {}))
    cdir = character_dir(char_id)
    base_dir = cdir / (
        "generated/master_face_candidates/ab_tests_mini"
        if mini_mode
        else "generated/master_face_candidates/ab_tests"
    )
    base_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_list = [item.strip() for item in checkpoints.split(",") if item.strip()]
    if not checkpoint_list:
        checkpoint_list = global_config().get("checkpoints", {}).get("discovery_ab_test", [])
    if len(checkpoint_list) < 2:
        console.print("[red]Provide at least two checkpoints via --checkpoints.[/red]")
        raise typer.Exit(1)
    if not checkpoint_policy["recommended"]["exists"]:
        console.print(
            f"[yellow]Recommended checkpoint {checkpoint_policy['recommended']['name']} is missing at {checkpoint_policy['recommended']['path']}.[/yellow]"
        )
        console.print(
            f"[yellow]Running comparison in compatibility mode with fallback checkpoint {checkpoint_policy['compatibility']['name']} available.[/yellow]"
        )

    summary: list[dict[str, Any]] = []
    effective_count = count or (stage_cfg.mini_candidate_count if mini_mode else stage_cfg.sample_count)
    for checkpoint_name in checkpoint_list:
        label = _checkpoint_label(checkpoint_name)
        output_dir = base_dir / label
        run_master_discovery(
            char_id,
            num_candidates=effective_count,
            backend_override="sdxl_discovery",
            checkpoint_override=checkpoint_name,
            output_dir_override=output_dir,
            seed_base=seed,
            update_state=False,
            mini_mode=mini_mode,
        )
        item = _discovery_checkpoint_summary(checkpoint_name, output_dir)
        item.update({
            "label": label,
            "environment_checkpoint_mode": checkpoint_policy["mode"],
            "recommended_checkpoint": checkpoint_policy["recommended"]["name"],
            "recommended_checkpoint_available": checkpoint_policy["recommended"]["exists"],
        })
        summary.append(item)

    ranked = sorted(
        summary,
        key=lambda item: (
            item["valid_count"],
            item["diversity_cluster_count"],
            item["shortlist_cluster_coverage_ratio"],
            item["average_pairwise_face_embedding_distance"],
            item["average_quality_score"],
        ),
        reverse=True,
    )
    summary_path = base_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(ranked, f, indent=2)

    summary_md = base_dir / "summary.md"
    lines = [
        "# Discovery Checkpoint Comparison",
        "",
        "| checkpoint | generated | hard reject | valid | shortlist | clusters | shortlist coverage | avg quality | avg pairwise dist |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in ranked:
        lines.append(
            f"| {item['checkpoint']} | {item['generated_count']} | {item['hard_reject_count']} | "
            f"{item['valid_count']} | {item['shortlist_count']} | {item['diversity_cluster_count']} | "
            f"{item['shortlist_cluster_coverage_count']}/{item['diversity_cluster_count'] or 0} "
            f"({item['shortlist_cluster_coverage_ratio']:.2f}) | {item['average_quality_score']:.3f} | "
            f"{item['average_pairwise_face_embedding_distance']:.3f} |"
        )
    for item in ranked:
        lines.extend(
            [
                "",
                f"## {item['checkpoint']}",
                "",
                f"- Generated count: {item['generated_count']}",
                f"- Hard reject count: {item['hard_reject_count']}",
                f"- Valid count: {item['valid_count']}",
                f"- Shortlist count: {item['shortlist_count']}",
                f"- Diversity cluster count: {item['diversity_cluster_count']}",
                f"- Shortlist cluster coverage: {item['shortlist_cluster_coverage_count']}/{item['diversity_cluster_count'] or 0} ({item['shortlist_cluster_coverage_ratio']:.2f})",
                f"- Average quality score: {item['average_quality_score']:.3f}",
                f"- Average pairwise face-embedding distance: {item['average_pairwise_face_embedding_distance']:.3f}",
                f"- Photographic reject reasons: `{json.dumps(item['photographic_reject_reasons'], sort_keys=True)}`",
                f"- Accessory distribution: `{json.dumps(item['accessory_distribution'], sort_keys=True)}`",
                f"- Hair variation distribution: `{json.dumps(item['hair_variation_distribution'], sort_keys=True)}`",
            ]
        )
    summary_md.write_text("\n".join(lines) + "\n")

    console.print(f"[green]Discovery checkpoint comparison written to {summary_path}[/green]")
    console.print(f"  {summary_md}")
    for item in ranked:
        console.print(
            f"  {item['checkpoint']}: valid={item['valid_count']} "
            f"clusters={item['diversity_cluster_count']} shortlist={item['shortlist_count']} "
            f"coverage={item['shortlist_cluster_coverage_ratio']:.2f} "
            f"quality={item['average_quality_score']:.3f} dist={item['average_pairwise_face_embedding_distance']:.3f}"
        )


def select_master(
    char_id: str,
    filename: str = "",
) -> None:
    """Select the master face from generated candidates.

    This is extracted from the ``select-master`` CLI command.  When *filename*
    is provided the candidate is selected non-interactively; otherwise the
    function prints the candidate list and prompts the user for a choice.
    """
    from automation.character_factory.character import character_dir, set_state

    char = _load_char(char_id)
    cdir = character_dir(char_id)
    candidates_dir = cdir / "generated" / "master_face_candidates"
    master_dir = cdir / "refs" / "master_face"
    master_dir.mkdir(parents=True, exist_ok=True)

    candidates, score_by_name = _discovery_candidate_paths(candidates_dir)
    if not candidates:
        console.print(f"[red]No valid discovery candidates in {candidates_dir}[/red]")
        console.print(f"  Re-run: vfactory run-master-discovery {char_id}")
        raise typer.Exit(1)

    if filename:
        selected = candidates_dir / filename
        if not selected.exists():
            console.print(f"[red]File not found: {selected}[/red]")
            raise typer.Exit(1)
        if selected not in candidates:
            console.print(f"[red]File is not in the generated master discovery candidates: {selected.name}[/red]")
            raise typer.Exit(1)
    else:
        console.print(f"\nCandidates ({len(candidates)}):")
        for i, c in enumerate(candidates):
            score = score_by_name.get(c.name, {})
            shortlist = "shortlist" if score.get("diversity_shortlist") else "valid"
            cluster_text = score.get("diversity_cluster_id")
            quality_text = float(score.get("quality_score", 0.0))
            console.print(
                f"  [{i}] {c.name}  [{shortlist}]  cluster={cluster_text}  quality={quality_text:.3f}"
            )
        default_index = 0
        for i, c in enumerate(candidates):
            if score_by_name.get(c.name, {}).get("diversity_shortlist"):
                default_index = i
                break
        choice = typer.prompt("Select index or filename", default=str(default_index))
        try:
            selected = candidates[int(choice)]
        except (ValueError, IndexError):
            selected = candidates_dir / choice
            if not selected.exists():
                console.print(f"[red]Invalid: {choice}[/red]")
                raise typer.Exit(1)

    dest = master_dir / selected.name
    shutil.copy2(selected, dest)
    char["master_face"] = selected.name
    set_state(char, "master_selected")
    console.print(f"[green]Master face selected: {selected.name}[/green]")
    console.print(f"\nNext: vfactory build-identity-pack {char_id}")
