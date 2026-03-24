"""Routing and access helpers shared across core stage modules.

SCOPE RULE — This module must contain ONLY:
  - Functions that return a config/client/path value with no business logic
  - Guard functions that raise SystemExit on a precondition failure
  - Pure data-formatting functions with no domain knowledge

Do NOT add to this file:
  - Stage-specific logic (checkpoint routing, retry orchestration)
  - Artifact generation (contact sheets, manifests)
  - Scoring thresholds or identity-validation logic
  - Any function that calls run_workflow() or score_image()
  - Any function that reads generation.yaml section keys by name

If a function does not clearly fit the above scope, it belongs in its
stage module, not here. When in doubt, keep it in the stage module.
"""
from __future__ import annotations

import random
from pathlib import Path

import typer
from rich.console import Console

console = Console()


def _comfy():
    """Return a ComfyClient instance built from config. No logic."""
    from automation.character_factory.comfy import ComfyClient
    return ComfyClient.from_config()


def _require_comfy(client) -> None:
    """Guard: exit with an operator error if ComfyUI is not running."""
    if not client.is_running():
        console.print("[red]ERROR: ComfyUI is not running.[/red]")
        console.print("  Start with: bash install/start.sh")
        raise typer.Exit(1)


def _load_char(char_id: str) -> dict:
    """Load and return a character dict. Exit with an error if not found."""
    from vfactory.character import CharacterConfigError, load_character
    try:
        return load_character(char_id)
    except FileNotFoundError:
        console.print(f"[red]Character '{char_id}' not found.[/red]")
        console.print(f"  Create with: vfactory init-character {char_id}")
        raise typer.Exit(1)
    except CharacterConfigError as exc:
        console.print(f"[red]{exc.message}[/red]")
        console.print("  Repair the file and retry the command.")
        raise typer.Exit(1)


def _project_root() -> Path:
    """Return the project root Path. No logic."""
    from vfactory.config import project_root
    return project_root()


def _checkpoint_policy() -> dict:
    """Return the checkpoint inventory dict. No logic."""
    from vfactory.config import checkpoint_inventory
    return checkpoint_inventory()


def _require_scoring_runtime(command_name: str) -> None:
    """Guard: exit with an error if the GPU scoring runtime is unavailable."""
    from automation.character_factory.runtime_validation import collect_scoring_runtime_report

    report = collect_scoring_runtime_report()
    if report["ready"]:
        return

    console.print(f"[red]{command_name} requires a valid GPU scoring runtime.[/red]")
    for reason in report["failures"]:
        console.print(f"  - {reason}")
    console.print("  Run: bash install/install_onnxruntime.sh")
    console.print("  Then: vfactory doctor")
    raise typer.Exit(1)


def _validate_checkpoint_available(client, checkpoint_name: str) -> None:
    """Guard: exit if the checkpoint file is missing or not registered in ComfyUI."""
    from vfactory.config import models_dir, resolve_checkpoint_name

    resolved_checkpoint_name = resolve_checkpoint_name(checkpoint_name)
    if resolved_checkpoint_name != checkpoint_name:
        console.print(
            f"[yellow]Checkpoint '{checkpoint_name}' resolved to installed checkpoint {resolved_checkpoint_name}[/yellow]"
        )
    checkpoint_name = resolved_checkpoint_name
    compatibility = _checkpoint_policy()["compatibility"]["name"]
    model_path = models_dir() / "checkpoints" / checkpoint_name
    if not model_path.exists():
        console.print(f"[red]Checkpoint file not found: {model_path}[/red]")
        if checkpoint_name != compatibility:
            console.print(f"  Installed compatibility checkpoint: {compatibility}")
            console.print(f"  Use: vfactory set-checkpoint <id> {compatibility}")
        raise typer.Exit(1)

    try:
        available = client.get_available_checkpoints()
    except Exception as e:
        console.print(f"[yellow]Could not query ComfyUI checkpoint list: {e}[/yellow]")
        return

    if available and checkpoint_name not in available:
        console.print(f"[red]Checkpoint '{checkpoint_name}' is not registered in ComfyUI.[/red]")
        console.print(f"  Available: {', '.join(available)}")
        console.print("  Restart ComfyUI after adding or linking the checkpoint.")
        raise typer.Exit(1)


# ── Pure formatting helpers ────────────────────────────────────────────────


def _as_prompt_list(value: object) -> list[str]:
    """Normalise a config value (str, list, or None) to a list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _pick_prompt_value(value: object) -> str:
    """Pick a random element from a prompt value (list or scalar). Returns '' for empty."""
    options = _as_prompt_list(value)
    return random.choice(options) if options else ""


def _join_prompt_parts(parts: list[str]) -> str:
    """Join non-empty prompt parts with ', '."""
    return ", ".join(part.strip() for part in parts if part and part.strip())


def _checkpoint_label(checkpoint_name: str) -> str:
    """Return a filesystem-safe label derived from a checkpoint filename stem."""
    stem = Path(checkpoint_name).stem.lower()
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem).strip("_")
