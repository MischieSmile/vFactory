"""Bootstrap / baseline readiness service.

Computes per-stage readiness from installed model state + ComfyUI reachability.
Purely derived from model_service + system_service — no runtime calls.
"""
from typing import Any, Dict, List

from .model_service import (
    get_model_status,
    PRIORITY_REQUIRED_STAGE1,
    PRIORITY_REQUIRED_STAGE2,
    PRIORITY_REQUIRED_STAGE3,
    PRIORITY_REQUIRED_SCORING,
)
from .system_service import check_comfyui


def _blocker(name: str, reason: str, install_hint: str = "") -> Dict[str, Any]:
    return {"name": name, "reason": reason, "install_hint": install_hint}


def get_bootstrap_status() -> Dict[str, Any]:
    """Return baseline readiness per stage and list of blocking/optional assets."""
    model_data = get_model_status()
    entries = model_data["entries"]
    comfy_up = check_comfyui()

    # Build lookup: role → installed
    by_priority: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        by_priority.setdefault(e["priority"], []).append(e)

    required_s1 = by_priority.get(PRIORITY_REQUIRED_STAGE1, [])
    required_s2 = by_priority.get(PRIORITY_REQUIRED_STAGE2, [])
    required_s3 = by_priority.get(PRIORITY_REQUIRED_STAGE3, [])
    required_sc = by_priority.get(PRIORITY_REQUIRED_SCORING, [])

    missing_s1 = [e for e in required_s1 if not e["installed"]]
    missing_s2 = [e for e in required_s2 if not e["installed"]]
    missing_s3 = [e for e in required_s3 if not e["installed"]]
    missing_sc = [e for e in required_sc if not e["installed"]]

    # Stage 1 baseline: checkpoints + VAE + ComfyUI
    s1_blockers: List[Dict[str, Any]] = []
    if not comfy_up:
        s1_blockers.append(_blocker(
            "ComfyUI", "ComfyUI not reachable",
            "bash install/start.sh  (or bash install/setup_server.sh if first time)",
        ))
    for e in missing_s1:
        s1_blockers.append(_blocker(
            e["name"], f"Missing {e['category']} required for Stage 1",
            "bash install/install_models.sh",
        ))

    # Scoring blockers (separate track — affects candidate shortlisting)
    scoring_blockers = [
        _blocker(e["name"], "Missing face analysis model (antelopev2)",
                 "bash install/install_models.sh")
        for e in missing_sc
    ]

    # Stage 2 baseline: Stage 1 + identity assets
    s2_blockers = list(s1_blockers)
    for e in missing_s2:
        hint = "bash install/install_models.sh"
        s2_blockers.append(_blocker(e["name"], f"Missing {e['category']} required for Stage 2", hint))

    # Stage 3 baseline: same dependencies as Stage 2 in practice
    s3_blockers = list(s2_blockers)
    for e in missing_s3:
        s3_blockers.append(_blocker(e["name"], f"Missing {e['category']} required for Stage 3",
                                    "bash install/install_models.sh"))

    stage1_ready = len(s1_blockers) == 0
    stage2_ready = len(s2_blockers) == 0
    stage3_ready = len(s3_blockers) == 0
    scoring_ready = len(scoring_blockers) == 0

    # Collect optional/research entries that are missing (informational)
    optional_missing = [
        e for e in entries
        if not e["installed"] and e["priority"] in ("optional", "research")
        and "unconfigured" not in e["tags"]
    ]

    # Suggested next action
    if not comfy_up and not stage1_ready:
        next_action = "setup-server"
        next_hint = "Run setup-server to install ComfyUI + Python deps, then visit the Models page to install required checkpoints."
    elif missing_s1 or missing_s2 or missing_sc:
        next_action = "doctor"
        next_hint = "Required model checkpoints are missing — visit the Models page to install them."
    elif not comfy_up:
        next_action = "healthcheck"
        next_hint = "Start ComfyUI (bash install/start.sh) then run doctor to verify."
    elif not stage2_ready:
        next_action = "doctor"
        next_hint = "Stage 2 identity assets are missing — visit the Models page to install them."
    else:
        next_action = "doctor"
        next_hint = "Runtime appears ready. Run doctor for a full environment health check."

    return {
        "comfyui_reachable": comfy_up,
        "stage1": {"ready": stage1_ready, "blockers": s1_blockers},
        "stage2": {"ready": stage2_ready, "blockers": s2_blockers},
        "stage3": {"ready": stage3_ready, "blockers": s3_blockers},
        "scoring": {"ready": scoring_ready, "blockers": scoring_blockers},
        "optional_missing": optional_missing,
        "next_action": next_action,
        "next_hint": next_hint,
        "model_summary": {
            "total": model_data["total"],
            "installed": model_data["installed"],
            "missing": model_data["missing"],
            "models_dir": model_data["models_dir"],
            "models_dir_exists": model_data["models_dir_exists"],
        },
    }
