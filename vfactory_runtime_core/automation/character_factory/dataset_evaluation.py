"""Phase 2 ownership: Category B.

Orchestration ownership declared in ``src/vfactory/``.
Physical move to ``src/vfactory/`` deferred to Phase 3.
Do NOT add new public API here; extend via ``src/vfactory/core/`` modules.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any, Optional


def _safe_read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def _write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def _distribution_from_entries(entries: list[dict], axis_name: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for entry in entries:
        value = (entry.get("axes") or {}).get(axis_name)
        if value:
            counts[str(value)] += 1
    return dict(counts)


def _max_share(distribution: dict[str, int]) -> float:
    total = sum(distribution.values())
    if total <= 0:
        return 0.0
    return max(distribution.values()) / float(total)


def _caption_metrics(entries: list[dict]) -> dict[str, Any]:
    captions = [str(entry.get("caption", "")).strip() for entry in entries if str(entry.get("caption", "")).strip()]
    counter = Counter(captions)
    tag_counts = []
    variable_coverage: Counter[str] = Counter()
    for entry in entries:
        caption = str(entry.get("caption", "")).strip()
        if caption:
            tag_counts.append(len([part for part in caption.split(",") if part.strip()]))
        blueprint = entry.get("caption_blueprint") or {}
        variable_axis_values = blueprint.get("variable_axis_values") or {}
        if isinstance(variable_axis_values, dict):
            for axis_name, value in variable_axis_values.items():
                if value:
                    variable_coverage[axis_name] += 1
    unique_count = len(counter)
    return {
        "count": len(captions),
        "unique_count": unique_count,
        "unique_ratio": round((unique_count / len(captions)), 4) if captions else 0.0,
        "average_tag_count": round(float(fmean(tag_counts)), 2) if tag_counts else 0.0,
        "field_coverage": dict(variable_coverage),
        "top_repeated": dict(counter.most_common(5)),
    }


def _coverage_summary(entries: list[dict]) -> dict[str, Any]:
    axes = ["framing", "lighting", "environment", "wardrobe", "camera", "quality_regime"]
    distributions = {axis: _distribution_from_entries(entries, axis) for axis in axes}
    warnings: list[str] = []
    for axis_name, distribution in distributions.items():
        if not distribution:
            continue
        share = _max_share(distribution)
        if share > 0.45:
            warnings.append(f"{axis_name} is concentrated in a single value")
    return {
        "distributions": distributions,
        "overrepresentation_warnings": warnings,
    }


def _score_bucket(score: float) -> str:
    if score >= 80:
        return "ready"
    if score >= 62:
        return "review_recommended"
    return "not_ready"


def _normalize_score(value: float) -> int:
    return max(0, min(100, int(round(value))))


def resolve_export_bundle(pathish: str | Path) -> dict[str, Any]:
    raw = Path(pathish).expanduser()
    path = raw.resolve() if raw.exists() else raw
    dataset_dir: Optional[Path] = None
    manifest_path: Optional[Path] = None
    export_report_path: Optional[Path] = None
    readiness_path: Optional[Path] = None

    if path.is_dir():
        dataset_dir = path
    elif path.name == "manifest.json":
        manifest_path = path
        dataset_dir = path.parent
    elif path.name == "export_report.json":
        export_report_path = path
        dataset_dir = path.parent
    elif path.name == "readiness.json":
        readiness_path = path
        dataset_dir = path.parent

    if dataset_dir is None:
        raise ValueError(f"Could not resolve export bundle from {pathish}")

    manifest_path = manifest_path or (dataset_dir / "manifest.json")
    export_report_path = export_report_path or (dataset_dir / "export_report.json")
    readiness_path = readiness_path or (dataset_dir / "readiness.json")

    manifest = _safe_read_json(manifest_path) if manifest_path.exists() else {}
    export_report = _safe_read_json(export_report_path) if export_report_path.exists() else {}
    readiness = _safe_read_json(readiness_path) if readiness_path.exists() else {}
    return {
        "dataset_dir": dataset_dir,
        "manifest_path": manifest_path,
        "export_report_path": export_report_path,
        "readiness_path": readiness_path,
        "manifest": manifest,
        "export_report": export_report,
        "readiness": readiness,
    }


def build_export_readiness(bundle: dict[str, Any]) -> dict[str, Any]:
    manifest = dict(bundle.get("manifest") or {})
    export_report = dict(bundle.get("export_report") or {})
    entries = list(manifest.get("entries") or [])
    split_report = dict(manifest.get("split_report") or export_report.get("split_report") or {})
    source_summary = dict(manifest.get("source_summary") or export_report.get("source_summary") or {})
    counts = {
        "exported_total": int(manifest.get("total") or len(entries)),
        "train": int(manifest.get("train") or 0),
        "val": int(manifest.get("val") or 0),
        "accepted_count": int((source_summary.get("yield_summary") or {}).get("accepted_count") or manifest.get("total") or len(entries)),
        "selected_count": int((source_summary.get("yield_summary") or {}).get("accepted_count") or manifest.get("total") or len(entries)),
        "target_dataset_size": int((source_summary.get("yield_summary") or {}).get("target_dataset_size") or len(entries) or 0),
    }
    split_entries = {
        "train": [entry for entry in entries if entry.get("split") == "train"],
        "val": [entry for entry in entries if entry.get("split") == "val"],
    }
    coverage = _coverage_summary(entries)
    captions = _caption_metrics(entries)
    caption_field_coverage = source_summary.get("caption_completeness_stats", {}).get("selected", {}).get("field_coverage") or captions["field_coverage"]
    scarcity_report = dict(source_summary.get("scarcity_report") or {})
    training_risk_notes = list(export_report.get("training_risk_notes") or manifest.get("training_risk_notes") or [])
    heuristic_effects = dict(source_summary.get("heuristic_effects") or {})
    reference_anchor_stats = dict(source_summary.get("reference_anchor_stats") or {})
    identity_stats = dict((source_summary.get("identity_similarity_stats") or {}).get("selected") or {})
    split_unmet = dict(split_report.get("unmet_constraints") or {})
    small_dataset_mode = bool(split_report.get("small_dataset_mode")) or counts["exported_total"] <= 48
    planning_snapshot = dict(export_report.get("planning_report") or {})

    yield_score = 100.0
    target_size = max(1, counts["target_dataset_size"])
    yield_ratio = counts["exported_total"] / float(target_size)
    if counts["exported_total"] < target_size:
        yield_score = 60.0 + (40.0 * min(1.0, yield_ratio))
    if small_dataset_mode and counts["exported_total"] >= min(32, target_size):
        yield_score = max(yield_score, 72.0)

    missing_special = len(list((scarcity_report.get("missing_regimes") or {}).get("special") or []))
    missing_axis = sum(len(values) for values in ((scarcity_report.get("missing_regimes") or {}).get("axis_values") or {}).values())
    overrep_penalty = len(coverage["overrepresentation_warnings"]) * 6.0
    coverage_score = 100.0 - min(50.0, (missing_special * 8.0) + (missing_axis * 2.5) + overrep_penalty)

    caption_score = (
        (captions["unique_ratio"] * 55.0)
        + (min(1.0, len(caption_field_coverage) / 6.0) * 25.0)
        + (min(1.0, captions["average_tag_count"] / 8.0) * 20.0)
    )

    unmet_count = sum(len(values) for values in split_unmet.values())
    split_score = 100.0 - min(55.0, unmet_count * (6.0 if not small_dataset_mode else 3.0))
    if counts["val"] <= 0:
        split_score = min(split_score, 30.0)
    if small_dataset_mode and counts["val"] <= 4:
        split_score = max(split_score, 68.0)

    approved_refs = int(reference_anchor_stats.get("approved_identity_pack_refs") or 0)
    total_refs = max(1, int(reference_anchor_stats.get("identity_pack_refs") or 0))
    anchor_ratio = approved_refs / float(total_refs) if total_refs else 0.0
    identity_avg = float(identity_stats.get("avg") or 0.0)
    anchor_score = (anchor_ratio * 55.0) + (min(1.0, identity_avg / 0.7) * 45.0)
    if not reference_anchor_stats:
        anchor_score = 65.0

    heuristic_selected = 0
    heuristic_affected = 0
    for stats in heuristic_effects.values():
        heuristic_selected += int(stats.get("selected") or 0)
        heuristic_affected += int(stats.get("affected") or 0)
    heuristic_ratio = (heuristic_selected / float(max(1, counts["exported_total"]))) if counts["exported_total"] else 0.0
    heuristic_score = 100.0 - min(35.0, heuristic_ratio * 100.0)

    subscores = {
        "yield": _normalize_score(yield_score),
        "coverage": _normalize_score(coverage_score),
        "captions": _normalize_score(caption_score),
        "split_quality": _normalize_score(split_score),
        "identity_anchor": _normalize_score(anchor_score),
        "heuristic_pressure": _normalize_score(heuristic_score),
    }
    overall = _normalize_score(
        (subscores["yield"] * 0.18)
        + (subscores["coverage"] * 0.23)
        + (subscores["captions"] * 0.16)
        + (subscores["split_quality"] * 0.16)
        + (subscores["identity_anchor"] * 0.17)
        + (subscores["heuristic_pressure"] * 0.10)
    )

    warnings = list(training_risk_notes)
    warnings.extend(coverage["overrepresentation_warnings"])
    if counts["exported_total"] < counts["target_dataset_size"]:
        warnings.append("exported count is below the configured target size")
    if small_dataset_mode:
        warnings.append("small-dataset mode: split and quota symmetry are approximate")
    if any(
        info.get("unfillable") for info in (planning_snapshot.get("quota_status") or {}).values()
    ):
        warnings.append("planner adapted at least one quota because the requested target was infeasible")
    if unmet_count > 0:
        warnings.append("train/val split could not satisfy all regime targets")

    readiness = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "character_id": manifest.get("character_id"),
        "note": "Practical operator aid for SDXL subject LoRA readiness, not ground truth.",
        "score": {
            "overall": overall,
            "bucket": _score_bucket(overall),
            "subscores": subscores,
        },
        "counts": counts,
        "coverage": {
            **coverage,
            "scarcity_report": scarcity_report,
            "small_dataset_mode": small_dataset_mode,
            "planning_snapshot": planning_snapshot,
        },
        "captions": {
            **captions,
            "field_coverage": caption_field_coverage,
        },
        "split_quality": split_report,
        "identity_anchor_quality": {
            "reference_anchor_stats": reference_anchor_stats,
            "identity_similarity_selected": identity_stats,
        },
        "heuristic_impact": {
            "effects": heuristic_effects,
            "selected_ratio": round(heuristic_ratio, 4),
            "affected_total": heuristic_affected,
        },
        "training_risk_notes": warnings,
    }
    return readiness


def write_export_readiness(bundle_path: str | Path) -> dict[str, Any]:
    bundle = resolve_export_bundle(bundle_path)
    readiness = build_export_readiness(bundle)
    readiness_path = bundle["dataset_dir"] / "readiness.json"
    readiness_md_path = bundle["dataset_dir"] / "readiness.md"
    _write_json(readiness_path, readiness)
    lines = [
        f"# Export Readiness: {readiness.get('character_id') or 'dataset'}",
        "",
        f"- Overall score: {readiness['score']['overall']} ({readiness['score']['bucket']})",
        f"- Subscores: {json.dumps(readiness['score']['subscores'], sort_keys=True)}",
        f"- Counts: {json.dumps(readiness['counts'], sort_keys=True)}",
        "",
        "## Warnings",
        *[f"- {note}" for note in readiness["training_risk_notes"]],
        "",
        "## Coverage",
        f"- Coverage: {json.dumps(readiness['coverage'], sort_keys=True)}",
        "",
        "## Captions",
        f"- Captions: {json.dumps(readiness['captions'], sort_keys=True)}",
        "",
        "## Split Quality",
        f"- Split: {json.dumps(readiness['split_quality'], sort_keys=True)}",
        "",
        "## Identity Anchor",
        f"- Anchor quality: {json.dumps(readiness['identity_anchor_quality'], sort_keys=True)}",
        "",
        "## Heuristic Impact",
        f"- Heuristic impact: {json.dumps(readiness['heuristic_impact'], sort_keys=True)}",
    ]
    _write_markdown(readiness_md_path, lines)
    return readiness


def compare_exports(left_path: str | Path, right_path: str | Path, output_dir: Optional[str | Path] = None) -> dict[str, Any]:
    left_bundle = resolve_export_bundle(left_path)
    right_bundle = resolve_export_bundle(right_path)
    left_readiness = left_bundle["readiness"] or write_export_readiness(left_bundle["dataset_dir"])
    right_readiness = right_bundle["readiness"] or write_export_readiness(right_bundle["dataset_dir"])
    left_manifest = left_bundle["manifest"]
    right_manifest = right_bundle["manifest"]

    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "left": {
            "path": str(left_bundle["dataset_dir"]),
            "character_id": left_manifest.get("character_id"),
            "score": left_readiness.get("score"),
            "counts": left_readiness.get("counts"),
        },
        "right": {
            "path": str(right_bundle["dataset_dir"]),
            "character_id": right_manifest.get("character_id"),
            "score": right_readiness.get("score"),
            "counts": right_readiness.get("counts"),
        },
        "diff": {
            "overall_score_delta": int(right_readiness.get("score", {}).get("overall", 0)) - int(left_readiness.get("score", {}).get("overall", 0)),
            "subscore_delta": {
                key: int(right_readiness.get("score", {}).get("subscores", {}).get(key, 0)) - int(left_readiness.get("score", {}).get("subscores", {}).get(key, 0))
                for key in sorted(set((left_readiness.get("score", {}).get("subscores", {}) or {}).keys()) | set((right_readiness.get("score", {}).get("subscores", {}) or {}).keys()))
            },
            "counts_delta": {
                key: int((right_readiness.get("counts") or {}).get(key, 0)) - int((left_readiness.get("counts") or {}).get(key, 0))
                for key in sorted(set((left_readiness.get("counts") or {}).keys()) | set((right_readiness.get("counts") or {}).keys()))
            },
            "caption_delta": {
                "unique_ratio": round(float((right_readiness.get("captions") or {}).get("unique_ratio", 0.0)) - float((left_readiness.get("captions") or {}).get("unique_ratio", 0.0)), 4),
                "average_tag_count": round(float((right_readiness.get("captions") or {}).get("average_tag_count", 0.0)) - float((left_readiness.get("captions") or {}).get("average_tag_count", 0.0)), 4),
            },
            "training_risk_notes": {
                "left_only": sorted(set(left_readiness.get("training_risk_notes") or []) - set(right_readiness.get("training_risk_notes") or [])),
                "right_only": sorted(set(right_readiness.get("training_risk_notes") or []) - set(left_readiness.get("training_risk_notes") or [])),
            },
            "coverage": {
                "left": left_readiness.get("coverage", {}),
                "right": right_readiness.get("coverage", {}),
            },
            "split_quality": {
                "left": left_readiness.get("split_quality", {}),
                "right": right_readiness.get("split_quality", {}),
            },
        },
        "recommendation": "Treat the readiness score as directional. Prefer the export with better identity-anchor, coverage, and split subscores unless training A/B disproves it.",
    }
    out_dir = Path(output_dir).expanduser() if output_dir else right_bundle["dataset_dir"] / "comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "export_comparison.json", comparison)
    _write_markdown(
        out_dir / "export_comparison.md",
        [
            "# Export Comparison",
            "",
            f"- Left: {comparison['left']['path']}",
            f"- Right: {comparison['right']['path']}",
            f"- Overall score delta: {comparison['diff']['overall_score_delta']}",
            f"- Subscore delta: {json.dumps(comparison['diff']['subscore_delta'], sort_keys=True)}",
            f"- Count delta: {json.dumps(comparison['diff']['counts_delta'], sort_keys=True)}",
            f"- Caption delta: {json.dumps(comparison['diff']['caption_delta'], sort_keys=True)}",
            "",
            "## Risk Note Changes",
            *[f"- Left only: {note}" for note in comparison["diff"]["training_risk_notes"]["left_only"]],
            *[f"- Right only: {note}" for note in comparison["diff"]["training_risk_notes"]["right_only"]],
            "",
            f"- Guidance: {comparison['recommendation']}",
        ],
    )
    return comparison


def default_prompt_grid(*, character_id: str, trigger_token: str, seeds: Optional[list[int]] = None) -> dict[str, Any]:
    seed_grid = list(seeds or [101, 202, 303])
    prompts = [
        ("close_portrait_clean", f"{trigger_token}, close portrait, natural skin, looking at camera"),
        ("selfie_phone", f"{trigger_token}, phone selfie, indoor casual snapshot"),
        ("low_light_evening", f"{trigger_token}, low-light evening portrait, available light"),
        ("phone_like_candid", f"{trigger_token}, candid phone camera photo, slight compression"),
        ("indoor_candid", f"{trigger_token}, indoor candid portrait, mid-thought expression"),
        ("environmental_portrait", f"{trigger_token}, environmental portrait, wider framing"),
        ("full_body", f"{trigger_token}, full body portrait, subject fully visible"),
        ("side_angle_pose", f"{trigger_token}, three-quarter angle portrait, looking away"),
    ]
    return {
        "format_version": 1,
        "character_id": character_id,
        "trigger_token": trigger_token,
        "note": "Use the same checkpoint, sampler, steps, CFG, VAE, and seeds when comparing LoRA A vs LoRA B.",
        "prompts": [
            {
                "id": prompt_id,
                "prompt": prompt_text,
                "negative_prompt": "deformed face, bad anatomy, plastic skin, duplicate person, broken glasses",
                "seeds": seed_grid,
                "size": {"width": 1024, "height": 1024},
            }
            for prompt_id, prompt_text in prompts
        ],
        "criteria": [
            "identity_retention",
            "glasses_stability",
            "promptability",
            "low_light_robustness",
            "full_body_fidelity",
            "environment_recall",
            "image_diversity",
            "overfit_symptoms",
        ],
    }


def write_ab_evaluation_scaffold(
    *,
    character_id: str,
    trigger_token: str,
    output_dir: str | Path,
    seeds: Optional[list[int]] = None,
) -> dict[str, Any]:
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_grid = default_prompt_grid(character_id=character_id, trigger_token=trigger_token, seeds=seeds)
    results_template = {
        "format_version": 1,
        "character_id": character_id,
        "model_a": {"name": "baseline", "notes": ""},
        "model_b": {"name": "candidate", "notes": ""},
        "criteria": prompt_grid["criteria"],
        "results": [
            {
                "prompt_id": prompt["id"],
                "seed": seed,
                "ratings": {
                    criterion: {"a": None, "b": None}
                    for criterion in prompt_grid["criteria"]
                },
                "notes": "",
            }
            for prompt in prompt_grid["prompts"]
            for seed in prompt["seeds"]
        ],
        "overall_notes": "",
    }
    rubric_lines = [
        f"# A/B LoRA Evaluation Rubric: {character_id}",
        "",
        "- Keep checkpoint, size, steps, sampler, CFG, negative prompt, and seeds fixed.",
        "- Rate each image pair 1-5 for each criterion.",
        "- Prefer notes that describe concrete failure modes rather than aesthetics alone.",
        "",
        "## Criteria",
        "- `identity_retention`: same person across regimes and seeds",
        "- `glasses_stability`: frame shape and presence stay stable",
        "- `promptability`: requested regime appears without identity collapse",
        "- `low_light_robustness`: low-light prompts remain plausible and stable",
        "- `full_body_fidelity`: broader framing keeps identity and anatomy coherent",
        "- `environment_recall`: scene changes without collapsing back to clean close portraits",
        "- `image_diversity`: outputs vary naturally across seeds",
        "- `overfit_symptoms`: repeated pose, same background, or same clean portrait look",
    ]
    workflow_lines = [
        f"# A/B Evaluation Workflow: {character_id}",
        "",
        "- Render LoRA A and LoRA B with the same prompt grid and identical seeds.",
        "- Fill `results_template.json` after manual review.",
        "- Run the calibration recommendation step to map outcomes back to dataset knobs.",
    ]
    _write_json(out_dir / "prompt_grid.json", prompt_grid)
    _write_json(out_dir / "results_template.json", results_template)
    _write_markdown(out_dir / "rubric.md", rubric_lines)
    _write_markdown(out_dir / "workflow.md", workflow_lines)
    return {
        "prompt_grid_path": str(out_dir / "prompt_grid.json"),
        "results_template_path": str(out_dir / "results_template.json"),
        "rubric_path": str(out_dir / "rubric.md"),
        "workflow_path": str(out_dir / "workflow.md"),
    }


def summarize_ab_results(results_path: str | Path) -> dict[str, Any]:
    payload = _safe_read_json(Path(results_path).expanduser())
    criteria = list(payload.get("criteria") or [])
    per_criterion: dict[str, dict[str, float]] = {}
    for criterion in criteria:
        a_scores = []
        b_scores = []
        for result in payload.get("results", []):
            ratings = (result.get("ratings") or {}).get(criterion) or {}
            if ratings.get("a") is not None:
                a_scores.append(float(ratings["a"]))
            if ratings.get("b") is not None:
                b_scores.append(float(ratings["b"]))
        per_criterion[criterion] = {
            "a_avg": round(float(fmean(a_scores)), 3) if a_scores else 0.0,
            "b_avg": round(float(fmean(b_scores)), 3) if b_scores else 0.0,
            "delta_b_minus_a": round((float(fmean(b_scores)) if b_scores else 0.0) - (float(fmean(a_scores)) if a_scores else 0.0), 3),
        }
    return {
        "character_id": payload.get("character_id"),
        "model_a": payload.get("model_a", {}),
        "model_b": payload.get("model_b", {}),
        "per_criterion": per_criterion,
        "overall_notes": payload.get("overall_notes", ""),
    }


def generate_calibration_recommendations(
    *,
    readiness: dict[str, Any],
    ab_summary: Optional[dict[str, Any]] = None,
    comparison: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    notes: list[dict[str, Any]] = []
    readiness_warnings = set(readiness.get("training_risk_notes") or [])
    captions = dict(readiness.get("captions") or {})
    split_quality = dict(readiness.get("split_quality") or {})

    def _add(signal: str, recommendation: str, knobs: list[str], confidence: str = "medium") -> None:
        notes.append({
            "signal": signal,
            "recommendation": recommendation,
            "inspect_knobs": knobs,
            "confidence": confidence,
        })

    if any("close portraits" in warning for warning in readiness_warnings):
        _add(
            "close_portrait_concentration",
            "The export still leans heavily toward close portraits. Increase broader framing targets or tighten close-portrait dominance.",
            ["planning.regime_targets.full_body_ratio", "balancing.special_mins.full_body_ratio", "balancing.special_caps.close_portrait_ratio"],
        )
    if any("low-light" in warning for warning in readiness_warnings):
        _add(
            "low_light_scarcity",
            "Low-light coverage looks thin. Check whether low-light samples are being underplanned or over-penalized.",
            ["planning.regime_targets.low_light_ratio", "balancing.special_mins.low_light_ratio", "validation.heuristics.low_light_contrast_relaxation", "validation.heuristics.low_light_texture_relaxation"],
        )
    if any("phone-like" in warning for warning in readiness_warnings):
        _add(
            "phone_like_scarcity",
            "Phone-like samples are scarce. Add more phone/selfie planning pressure and reduce phone-specific over-penalization if needed.",
            ["planning.regime_targets.selfie_ratio", "planning.cross_axis_quotas", "validation.heuristics.phone_contrast_relaxation", "validation.heuristics.phone_texture_relaxation"],
        )
    if float(captions.get("unique_ratio", 0.0)) < 0.75:
        _add(
            "caption_repetition",
            "Caption uniqueness is low enough to risk weak conditioning variety.",
            ["captions.variable_axes", "captions.max_tags", "prompt block / caption blueprint coverage"],
            confidence="low",
        )
    if sum(len(values) for values in (split_quality.get("unmet_constraints") or {}).values()) > 0:
        _add(
            "split_constraint_drift",
            "Train/val split could not preserve all regime targets. This matters more on medium builds than tiny ones.",
            ["balancing.split_axes", "dataset split ratio", "small-dataset val size"],
            confidence="medium",
        )

    if ab_summary:
        criterion = ab_summary.get("per_criterion") or {}
        if criterion.get("full_body_fidelity", {}).get("delta_b_minus_a", 0.0) < -0.25:
            _add(
                "ab_full_body_regression",
                "Candidate LoRA underperforms on full-body prompts.",
                ["planning.regime_targets.full_body_ratio", "balancing.special_mins.full_body_ratio", "review_minimum thresholds for broader framings"],
            )
        if criterion.get("low_light_robustness", {}).get("delta_b_minus_a", 0.0) < -0.25:
            _add(
                "ab_low_light_regression",
                "Candidate LoRA underperforms in low light.",
                ["planning.regime_targets.low_light_ratio", "validation.heuristics.low_light_*", "soft penalties on contrast and texture"],
            )
        if criterion.get("glasses_stability", {}).get("delta_b_minus_a", 0.0) < -0.25:
            _add(
                "ab_glasses_instability",
                "Candidate LoRA weakens glasses consistency.",
                ["identity anchor reference selection", "validation.hard_reject.glasses_consistency_min", "validation.review_minimum.glasses_consistency_min"],
            )
        if criterion.get("overfit_symptoms", {}).get("delta_b_minus_a", 0.0) < -0.25:
            _add(
                "ab_overfit_regression",
                "Candidate LoRA shows stronger overfit symptoms.",
                ["balancing.special_caps.clean_portrait_ratio", "balancing.special_caps.close_portrait_ratio", "planning.regime_targets for broader regimes", "controlled imperfections / phone-like coverage"],
            )
        if criterion.get("promptability", {}).get("delta_b_minus_a", 0.0) < -0.25:
            _add(
                "ab_promptability_regression",
                "Candidate LoRA is less controllable across requested regimes.",
                ["planning.cross_axis_quotas", "captions.variable_axes", "caption field coverage", "balancing minimums"],
            )

    if comparison and int((comparison.get("diff") or {}).get("overall_score_delta", 0)) < 0:
        _add(
            "readiness_regression",
            "The newer export scores lower on readiness than the older one, so training improvement is less likely without a compensating calibration reason.",
            ["readiness subscores", "training risk notes", "split quality report"],
            confidence="low",
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": "Recommendation logic is directional and should be paired with manual review.",
        "recommendations": notes,
    }


def write_calibration_recommendations(
    *,
    output_dir: str | Path,
    readiness: dict[str, Any],
    ab_summary: Optional[dict[str, Any]] = None,
    comparison: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    payload = generate_calibration_recommendations(
        readiness=readiness,
        ab_summary=ab_summary,
        comparison=comparison,
    )
    out_dir = Path(output_dir).expanduser()
    _write_json(out_dir / "calibration_recommendations.json", payload)
    _write_markdown(
        out_dir / "calibration_recommendations.md",
        [
            "# Calibration Recommendations",
            "",
            f"- Note: {payload['note']}",
            "",
            *[
                f"- {item['signal']}: {item['recommendation']} (inspect: {', '.join(item['inspect_knobs'])}; confidence={item['confidence']})"
                for item in payload["recommendations"]
            ],
        ],
    )
    return payload
