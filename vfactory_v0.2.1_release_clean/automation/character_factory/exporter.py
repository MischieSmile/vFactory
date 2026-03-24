"""Phase 2 ownership: Category B.

Orchestration ownership declared in ``src/vfactory/``.
Physical move to ``src/vfactory/`` deferred to Phase 3.
Do NOT add new public API here; extend via ``src/vfactory/core/`` modules.
"""
from __future__ import annotations
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .character import character_dir, load_character
from .config import dataset_config
from .dataset_curation import (
    balance_candidates,
    build_caption_for_item,
    split_balance_report,
    split_balanced_candidates,
)
from .dataset_evaluation import write_export_readiness
from .dataset_expansion import load_dataset_expansion_settings, load_expansion_manifest


def export_dataset(char_id: str) -> dict:
    """
    Collect approved images (from decisions.json or scorecards),
    split into train/val, write caption sidecars, write manifest.json.
    Returns the manifest dict.
    """
    char = load_character(char_id)
    cdir = character_dir(char_id)
    cfg = dataset_config()

    expansion_settings = load_dataset_expansion_settings()
    expansion_manifest = load_expansion_manifest(cdir / "generated" / "dataset_expansion" / "expansion_manifest.json") or {}

    # --- Collect approved items ---
    decisions_path = cdir / "review" / "decisions.json"
    curation_manifest_path = cdir / "review" / "curation_manifest.json"
    curation_summary = {}
    if decisions_path.exists():
        with open(decisions_path) as f:
            decisions = json.load(f)
        approved = [d for d in decisions if d.get("selected_for_dataset") or d.get("decision") in ("pass", "approved")]
    elif curation_manifest_path.exists():
        with open(curation_manifest_path) as f:
            curated = json.load(f)
        curation_summary = dict(curated.get("summary") or {})
        approved = [
            item for item in curated.get("items", [])
            if item.get("selected_for_dataset") or item.get("decision") == "pass"
        ]
    else:
        # Fall back to scorecard pass items
        approved = []
        scorecards_dir = cdir / "review" / "scorecards"
        for sc_file in sorted(scorecards_dir.glob("*.json")):
            with open(sc_file) as f:
                sc = json.load(f)
            items = sc if isinstance(sc, list) else [sc]
            approved.extend(item for item in items if item.get("decision") == "pass")

    if not approved:
        raise ValueError(
            f"No approved images for '{char_id}'. "
            "Run score + review first, or run score and check scorecards."
        )

    export_target = min(len(approved), int(expansion_settings.target_dataset_size))
    balanced_approved, excluded = balance_candidates(
        [dict(item) for item in approved],
        expansion_settings,
        target_size=export_target,
    )
    approved = balanced_approved

    # --- Split ---
    split_cfg = cfg.get("split", {})
    train_ratio = split_cfg.get("train_ratio", 0.85)
    train_set, val_set = split_balanced_candidates(
        approved,
        expansion_settings,
        train_ratio=float(train_ratio),
    )
    split_report = split_balance_report(
        source_items=approved,
        train_items=train_set,
        val_items=val_set,
        settings=expansion_settings,
        train_ratio=float(train_ratio),
    )

    # --- Copy + caption ---
    train_dir = cdir / "dataset" / "train"
    val_dir = cdir / "dataset" / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    trigger = char.get("trigger_token", char_id)
    captions_cfg = cfg.get("captions", {})
    include_trigger = captions_cfg.get("include_trigger", True)
    caption_ext = captions_cfg.get("extension", ".txt")

    manifest_entries: list[dict] = []

    def _export_items(items: list[dict], dest_dir: Path, split_name: str) -> None:
        for item in items:
            src = Path(item["path"])
            if not src.exists():
                continue
            dest = dest_dir / src.name
            shutil.copy2(src, dest)

            caption = str(item.get("caption", "")).strip()
            if not caption:
                caption = build_caption_for_item(char=char, settings=expansion_settings, item=item)
            if not include_trigger and caption.startswith(trigger):
                parts = [part.strip() for part in caption.split(",") if part.strip()]
                parts = [part for part in parts if part != trigger]
                caption = ", ".join(parts)
            (dest_dir / f"{src.stem}{caption_ext}").write_text(caption)

            manifest_entries.append({
                "filename": src.name,
                "split": split_name,
                "path": str(dest),
                "caption": caption,
                "profile": item.get("profile"),
                "axes": item.get("axes", {}),
                "flags": item.get("flags", {}),
                "caption_blueprint": item.get("caption_blueprint", {}),
                "cluster_key": item.get("cluster_key"),
                "scores": {
                    k: item.get(k)
                    for k in (
                        "blur_score",
                        "face_visibility_score",
                        "identity_score",
                        "photographic_score",
                        "contrast_score",
                        "skin_texture_score",
                        "glasses_consistency_score",
                        "face_geometry_score",
                        "ai_artifact_score",
                        "composite_score",
                    )
                },
            })

    _export_items(train_set, train_dir, "train")
    _export_items(val_set, val_dir, "val")

    def _split_distribution(split_name: str) -> dict[str, dict[str, int]]:
        split_entries = [entry for entry in manifest_entries if entry["split"] == split_name]
        distributions: dict[str, dict[str, int]] = {}
        distributions["profile"] = {}
        for entry in split_entries:
            profile = str(entry.get("profile") or "legacy")
            distributions["profile"][profile] = distributions["profile"].get(profile, 0) + 1
        for axis_name in expansion_settings.balancing.split_axes:
            if axis_name == "profile":
                continue
            counts: dict[str, int] = {}
            for entry in split_entries:
                value = (entry.get("axes") or {}).get(axis_name)
                if not value:
                    continue
                counts[str(value)] = counts.get(str(value), 0) + 1
            distributions[axis_name] = counts
        return distributions

    manifest = {
        "character_id": char_id,
        "trigger_token": trigger,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "total": len(manifest_entries),
        "train": sum(1 for e in manifest_entries if e["split"] == "train"),
        "val": sum(1 for e in manifest_entries if e["split"] == "val"),
        "excluded_by_balance": excluded,
        "split_distribution": {
            "train": _split_distribution("train"),
            "val": _split_distribution("val"),
        },
        "split_report": split_report,
        "source_summary": {
            "yield_summary": dict(curation_summary.get("yield_summary") or {}),
            "scarcity_report": dict(curation_summary.get("scarcity_report") or {}),
            "caption_completeness_stats": dict(curation_summary.get("caption_completeness_stats") or {}),
            "reference_anchor_stats": dict(curation_summary.get("reference_anchor_stats") or {}),
            "heuristic_effects": dict(curation_summary.get("heuristic_effects") or {}),
            "identity_similarity_stats": dict(curation_summary.get("identity_similarity_stats") or {}),
        },
        "training_risk_notes": list(curation_summary.get("training_risk_notes") or []),
        "entries": manifest_entries,
    }
    manifest_path = cdir / "dataset" / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    export_report = {
        "manifest_path": str(manifest_path),
        "split_report": split_report,
        "planning_report": dict(expansion_manifest.get("planning_report") or {}),
        "source_summary": manifest["source_summary"],
        "training_risk_notes": list(curation_summary.get("training_risk_notes") or []),
        "excluded_by_balance": excluded,
    }
    export_report_path = cdir / "dataset" / "export_report.json"
    export_report_path.write_text(json.dumps(export_report, indent=2))
    export_report_md = cdir / "dataset" / "export_report.md"
    export_report_md.write_text(
        "\n".join([
            f"# Export Report: {char_id}",
            "",
            f"- Total exported: {manifest['total']}",
            f"- Train/val: {manifest['train']}/{manifest['val']}",
            f"- Split report: {json.dumps(split_report, sort_keys=True)}",
            *[f"- Training risk: {note}" for note in export_report["training_risk_notes"]],
        ])
    )
    readiness = write_export_readiness(cdir / "dataset")
    manifest["readiness"] = readiness.get("score", {})
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest
