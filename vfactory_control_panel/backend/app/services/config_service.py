"""Safe read/write for whitelisted runtime config files."""
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import settings

# Only these files can be inspected/edited via the panel
ALLOWED_CONFIGS: Dict[str, str] = {
    "global": "global.yaml",
    "generation": "generation.yaml",
    "defaults": "defaults.yaml",
    "scoring": "scoring.yaml",
    "dataset_expansion": "dataset_expansion.yaml",
}


def list_configs() -> List[Dict[str, Any]]:
    """Return metadata for all allowed config files."""
    result = []
    for name, filename in ALLOWED_CONFIGS.items():
        path = settings.configs_path / filename
        exists = path.exists()
        result.append({
            "name": name,
            "filename": filename,
            "exists": exists,
            "size_bytes": path.stat().st_size if exists else 0,
        })
    return result


def _resolve(name: str) -> Optional[Path]:
    filename = ALLOWED_CONFIGS.get(name)
    if not filename:
        return None
    path = (settings.configs_path / filename).resolve()
    # Prevent traversal
    try:
        path.relative_to(settings.configs_path.resolve())
    except ValueError:
        return None
    return path


def read_raw(name: str) -> Optional[str]:
    path = _resolve(name)
    if not path or not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def read_parsed(name: str) -> Optional[Dict[str, Any]]:
    raw = read_raw(name)
    if raw is None:
        return None
    try:
        return yaml.safe_load(raw) or {}
    except Exception:
        return None


def write_raw(name: str, content: str) -> Tuple[bool, str]:
    """Validate content is valid YAML then write atomically."""
    path = _resolve(name)
    if not path:
        return False, f"Config '{name}' is not in the allowed list"
    try:
        yaml.safe_load(content)
    except yaml.YAMLError as exc:
        return False, f"Invalid YAML: {exc}"
    tmp = path.with_suffix(".yaml.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
        return True, ""
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return False, str(exc)
