"""System inspection service — reads runtime state without mutating anything."""
import logging
import re
import httpx
import yaml
from pathlib import Path
from typing import Any, Dict, List

from ..config import settings
from ..utils import ttl_cache

logger = logging.getLogger(__name__)

# ── Doctor output parser ──────────────────────────────────────────────────────

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PANEL_HDR = re.compile(r"^={3,}|^-{3,}|^\[vFactory")  # job runner header lines

# Rich renders [green]✓[/green] → ✓, [yellow]![/yellow] → !, [red]✗[/red] → ✗
# These markers appear with 2-space indent when not a TTY.


def parse_doctor_output(raw: str) -> List[Dict[str, Any]]:
    """Parse captured doctor output into sections + check items."""
    text = _ANSI_RE.sub("", raw)
    lines = text.splitlines()

    sections: List[Dict[str, Any]] = []
    current: Dict[str, Any] | None = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Skip panel runner header lines
        if _PANEL_HDR.match(stripped):
            continue
        # Skip the overall title line
        if "Health Check" in stripped and "—" in stripped or "Health Check" in stripped and "-" in stripped:
            continue

        # Check item lines (2-space indent + marker)
        if "✓" in stripped:
            if current is not None:
                current["items"].append({"status": "ok", "text": re.sub(r"[✓]", "", stripped).strip()})
            continue
        if "✗" in stripped:
            if current is not None:
                current["items"].append({"status": "fail", "text": re.sub(r"[✗]", "", stripped).strip()})
            continue
        # warn marker: line starts with ! but not a hint (hints are indented further)
        if stripped.startswith("! ") or (stripped == "!" and current):
            if current is not None:
                current["items"].append({"status": "warn", "text": stripped.lstrip("!").strip()})
            continue
        # Summary line
        if stripped.startswith("Summary:") or "OK " in stripped and "warn" in stripped:
            if current is not None:
                current["summary_line"] = stripped
            continue

        # Hint lines (extra indented — starts with original >4 spaces)
        if line.startswith("    ") or line.startswith("\t"):
            # Attach hint to last item in current section
            if current and current["items"]:
                last = current["items"][-1]
                last["hint"] = last.get("hint", "") + stripped + " "
            continue

        # Otherwise: section header (non-indented, non-empty)
        if not line.startswith(" ") and stripped:
            current = {"name": stripped, "items": [], "summary_line": None}
            sections.append(current)

    return sections


def check_comfyui() -> bool:
    try:
        resp = httpx.get(f"{settings.comfyui_url}/system_stats", timeout=2.0)
        return resp.status_code == 200
    except Exception:
        logger.warning("Failed to reach ComfyUI at %s", settings.comfyui_url)
        return False


@ttl_cache(seconds=60)
def get_checkpoint_inventory() -> List[Dict[str, str]]:
    config_path = settings.configs_path / "global.yaml"
    if not config_path.exists():
        return []
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
        checkpoints = cfg.get("checkpoints", {})
        result: List[Dict[str, str]] = []
        if isinstance(checkpoints, dict):
            for role, value in checkpoints.items():
                if isinstance(value, str):
                    result.append({"role": role, "name": value})
                elif isinstance(value, list):
                    for item in value:
                        result.append({"role": role, "name": str(item)})
        return result
    except Exception:
        logger.warning("Failed to read checkpoint inventory from %s", config_path)
        return []


@ttl_cache(seconds=60)
def get_generation_config() -> Dict[str, Any]:
    config_path = settings.configs_path / "generation.yaml"
    if not config_path.exists():
        return {}
    try:
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        logger.warning("Failed to read generation config from %s", config_path)
        return {}


def count_characters() -> int:
    chars_path = settings.chars_path
    if not chars_path.exists():
        return 0
    return sum(
        1
        for p in chars_path.iterdir()
        if p.is_dir() and (p / "character.yaml").exists()
    )


def get_system_status(active_job_count: int = 0) -> Dict[str, Any]:
    return {
        "comfyui_reachable": check_comfyui(),
        "runtime_root_exists": settings.runtime_path.exists(),
        "characters_dir_exists": settings.chars_path.exists(),
        "character_count": count_characters(),
        "active_jobs": active_job_count,
    }
