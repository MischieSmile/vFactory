"""Doctor and server-setup operations.

Extracted from the monolithic ``automation.character_factory.cli`` module.
This module contains the full environment health-check (``run_doctor``) and
the server bootstrap helper (``run_setup_server``).

Upstream helper modules (config, comfy, runtime_validation) are still
imported from ``automation.character_factory.*`` until they are migrated
into the new package layout.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import typer
from rich.console import Console

from vfactory.core._helpers import (
    _checkpoint_policy,
    _comfy,
    _project_root,
    _require_comfy,
)

console = Console()


# ── Public API ─────────────────────────────────────────────────────────────


def run_setup_server() -> None:
    """Run server setup script (install ComfyUI, models, Python deps)."""
    script = _project_root() / "install" / "setup_server.sh"
    subprocess.run(["bash", str(script)], check=True)


def run_doctor() -> None:
    """
    Full environment health check: Python, ComfyUI, models, custom nodes,
    required node classes, and identity scoring readiness.
    """
    import platform
    from automation.character_factory.config import checkpoint_inventory, global_config, project_root, resolve_stage_backend, workflows_dir
    from automation.character_factory.comfy import collect_model_visibility_report, inspect_custom_node_repos
    from automation.character_factory.runtime_validation import (
        collect_discovery_backend_report,
        collect_scoring_runtime_report,
        format_runtime_report,
    )

    cfg = global_config()
    models_dir = project_root() / cfg.get("paths", {}).get("models_dir", "models")
    checkpoint_policy = checkpoint_inventory()
    comfyui_dir = Path(
        __import__("os").environ.get("COMFYUI_DIR", str(project_root() / "ComfyUI"))
    )

    ok_count = 0
    warn_count = 0
    fail_count = 0

    def _ok(msg: str) -> None:
        nonlocal ok_count; ok_count += 1
        console.print(f"  [green]\u2713[/green] {msg}")

    def _warn(msg: str, hint: str = "") -> None:
        nonlocal warn_count; warn_count += 1
        console.print(f"  [yellow]![/yellow] {msg}")
        if hint:
            console.print(f"      [dim]{hint}[/dim]")

    def _fail(msg: str, hint: str = "") -> None:
        nonlocal fail_count; fail_count += 1
        console.print(f"  [red]\u2717[/red] {msg}")
        if hint:
            console.print(f"      [dim]{hint}[/dim]")

    def _check_file(path: Path, label: str, min_mb: float = 0.0) -> bool:
        """Check file exists and optionally exceeds a minimum size."""
        if not path.exists():
            _warn(f"{label}: not found", f"expected at {path}")
            return False
        if min_mb > 0:
            size_mb = path.stat().st_size / (1024 * 1024)
            if size_mb < min_mb:
                _fail(f"{label}: found but suspiciously small ({size_mb:.1f} MB, expected >{min_mb:.0f} MB)")
                return False
        _ok(f"{label}")
        return True

    console.print("[bold]Character Factory \u2014 Health Check[/bold]\n")

    # ── Python ─────────────────────────────────────────────────────────────
    console.print("[bold]Python[/bold]")
    py_ver = platform.python_version()
    py_ok = tuple(int(x) for x in py_ver.split(".")) >= (3, 11)
    if py_ok:
        _ok(f"Python {py_ver}")
    else:
        _fail(f"Python {py_ver} \u2014 need 3.11+")

    # ── ComfyUI process ────────────────────────────────────────────────────
    console.print("\n[bold]ComfyUI[/bold]")
    client = _comfy()
    running = client.is_running()
    if running:
        _ok(f"API responding at {client.base_url}")
        try:
            stats = client.system_stats()
            devices = stats.get("devices", [])
            if devices:
                d = devices[0]
                vram_total = d.get("vram_total", 0)
                vram_free  = d.get("vram_free",  0)
                name = d.get("name", "GPU")
                vram_gb = vram_total / (1024**3) if vram_total else 0
                free_gb = vram_free  / (1024**3) if vram_free  else 0
                if vram_gb >= 12:
                    _ok(f"{name}: {vram_gb:.1f} GB VRAM ({free_gb:.1f} GB free)")
                else:
                    _warn(f"{name}: {vram_gb:.1f} GB VRAM \u2014 recommend 12 GB+")
        except Exception as e:
            _warn(f"Could not read system stats: {e}")
    else:
        _fail(
            f"ComfyUI not responding at {client.base_url}",
            "bash install/start.sh",
        )

    # ── ComfyUI directory + custom nodes ───────────────────────────────────
    console.print("\n[bold]Custom nodes[/bold]")
    for report in inspect_custom_node_repos(comfyui_dir):
        node_name = report["name"]
        if not report["exists"]:
            _fail(f"{node_name}: not installed", "bash install/install_comfyui.sh")
            continue

        installed = report["installed_commit"] or "?"
        expected = report["expected_commit"] or "?"
        if report["remote_ok"]:
            _ok(f"{node_name} origin matches {report['repo']}")
        else:
            _fail(
                f"{node_name} origin mismatch",
                f"expected {report['repo']}, found {report['remote_url'] or '?'}",
            )

        if report["commit_ok"]:
            _ok(f"{node_name} @ {installed[:7]}")
        else:
            _fail(
                f"{node_name} @ {installed[:7]} (expected {expected[:7]})",
                f"cd {report['path']} && git checkout {expected}",
            )

    # ── Required ComfyUI node classes ─────────────────────────────────────
    console.print("\n[bold]Required node classes[/bold]")
    required_classes: list[str] = cfg.get("required_comfyui_nodes", [])
    if running and required_classes:
        try:
            import requests as _req
            r = _req.get(f"{client.base_url}/object_info", timeout=10)
            r.raise_for_status()
            registered: set[str] = set(r.json().keys())
            for cls in required_classes:
                if cls in registered:
                    _ok(f"{cls}")
                else:
                    _fail(
                        f"{cls}: NOT registered in ComfyUI",
                        "Check ComfyUI_IPAdapter_plus is installed and ComfyUI was restarted",
                    )
        except Exception as e:
            _warn(f"Could not query /object_info: {e}")
    elif not running:
        _warn(
            f"Skipping node class check (ComfyUI not running)",
            f"Start ComfyUI then re-run doctor",
        )
    else:
        _warn("No required_comfyui_nodes defined in global.yaml")

    if running:
        console.print("\n[bold]ComfyUI model visibility[/bold]")
        try:
            visibility = collect_model_visibility_report(client)
            if visibility["vae_file_exists"]:
                _ok(f"configured VAE file present ({visibility['configured_vae']})")
            else:
                _fail("configured VAE file missing", f"expected models/vae/{visibility['configured_vae']}")
            if visibility["vae_visible"]:
                _ok(f"VAELoader enumerates {visibility['configured_vae']}")
            else:
                _fail(
                    f"VAELoader missing {visibility['configured_vae']}",
                    f"available: {', '.join(visibility['available_vaes']) or 'none'}",
                )

            if visibility["instantid_adapter_exists"]:
                _ok(f"configured InstantID adapter present ({visibility['configured_instantid_model']})")
            else:
                _fail(
                    "configured InstantID adapter missing",
                    f"expected instantid/{visibility['configured_instantid_model']}",
                )
            if visibility["instantid_model_visible"]:
                _ok(f"InstantIDModelLoader enumerates {visibility['configured_instantid_model']}")
            else:
                _fail(
                    f"InstantIDModelLoader missing {visibility['configured_instantid_model']}",
                    f"available: {', '.join(visibility['available_instantid_models']) or 'none'}",
                )

            if visibility["instantid_controlnet_exists"]:
                _ok(f"InstantID ControlNet bundle present ({visibility['configured_controlnet']})")
            else:
                _fail(
                    "InstantID ControlNet bundle missing",
                    "expected models/instantid/ControlNetModel/{config.json,diffusion_pytorch_model.safetensors}",
                )
            if visibility["controlnet_visible"]:
                _ok(f"ControlNetLoader enumerates {visibility['configured_controlnet']}")
            else:
                _fail(
                    f"ControlNetLoader missing {visibility['configured_controlnet']}",
                    f"available: {', '.join(visibility['available_controlnets']) or 'none'}",
                )
        except Exception as e:
            _warn(f"Could not query ComfyUI model visibility: {e}")

    # ── Model files ────────────────────────────────────────────────────────
    console.print("\n[bold]Model files[/bold]")
    checkpoint_policy = _checkpoint_policy()
    compatibility_checkpoint = checkpoint_policy["compatibility"]["name"]
    recommended_checkpoint = checkpoint_policy["recommended"]["name"]
    discovery_backend_report = collect_discovery_backend_report()
    stylegan_diag = discovery_backend_report["stylegan"]

    # Recommended production checkpoint — must be >2 GB
    ckpt_path = models_dir / "checkpoints" / recommended_checkpoint
    recommended_ready = _check_file(ckpt_path, f"recommended checkpoint/{recommended_checkpoint}", min_mb=2000)
    if compatibility_checkpoint != recommended_checkpoint:
        compat_path = models_dir / "checkpoints" / compatibility_checkpoint
        if compat_path.exists():
            _ok(f"compatibility checkpoint/{compatibility_checkpoint}")
        else:
            _warn(f"compatibility checkpoint/{compatibility_checkpoint}: not present")
    alias = checkpoint_policy.get("recommended_alias")
    if alias and alias["exists"]:
        alias_kind = "symlink" if alias["is_symlink"] else "file"
        _ok(f"compatibility alias/{alias['name']} -> {alias['target']} ({alias_kind})")
    if recommended_ready:
        _ok(f"checkpoint mode: production-ready ({recommended_checkpoint})")
    elif (models_dir / "checkpoints" / compatibility_checkpoint).exists():
        _warn(
            f"checkpoint mode: compatibility fallback ({compatibility_checkpoint})",
            f"Recommended checkpoint missing at {ckpt_path}",
        )
    else:
        _fail(
            "checkpoint mode: no usable default checkpoint",
            f"Expected {ckpt_path} or {models_dir / 'checkpoints' / compatibility_checkpoint}",
        )
    console.print(
        f"  [dim]effective default checkpoint: {checkpoint_policy['effective_default']['name']}[/dim]"
    )

    # IPAdapter FaceID — must be >200 MB
    _check_file(
        models_dir / "insightface" / "ip-adapter-faceid-plusv2_sdxl.bin",
        "insightface/ip-adapter-faceid-plusv2_sdxl.bin",
        min_mb=200,
    )

    _check_file(
        models_dir / "vae" / "sdxl.vae.safetensors",
        "vae/sdxl.vae.safetensors",
        min_mb=100,
    )
    _check_file(
        models_dir / "instantid" / "ip-adapter.bin",
        "instantid/ip-adapter.bin",
        min_mb=100,
    )
    _check_file(
        models_dir / "instantid" / "ControlNetModel" / "config.json",
        "instantid/ControlNetModel/config.json",
    )

    # InstantID ControlNet — must be >1 GB
    _check_file(
        models_dir / "controlnet" / "instant_id_controlnet.safetensors",
        "controlnet/instant_id_controlnet.safetensors",
        min_mb=1000,
    )

    scoring_report = collect_scoring_runtime_report()
    antelope = scoring_report["antelopev2"]
    if not antelope["dir_exists"]:
        _fail(
            "insightface/models/antelopev2/: directory missing",
            "Download from https://huggingface.co/MonsterMMORPG/tools",
        )
    else:
        if antelope["missing"]:
            _fail(
                f"antelopev2: missing {', '.join(antelope['missing'])}",
                f"Place .onnx files in {antelope['dir']}",
            )
        elif antelope["empty"]:
            _fail(
                f"antelopev2: empty files {', '.join(antelope['empty'])}",
                f"Re-download the invalid files into {antelope['dir']}",
            )
        else:
            _ok("antelopev2: all 5 .onnx files present and non-empty")

    stylegan_model_path = Path(str(stylegan_diag.get("model_path") or ""))
    if stylegan_model_path:
        if stylegan_model_path.exists():
            _ok(f"StyleGAN3 FFHQ weights present ({stylegan_model_path.name})")
        else:
            _warn(
                "StyleGAN3 FFHQ weights missing",
                f"Run: bash install/install_stylegan3.sh (expected {stylegan_model_path})",
            )
    stylegan_script_path = Path(str(stylegan_diag.get("script_path") or ""))
    if stylegan_script_path.exists():
        _ok(f"StyleGAN3 inference script present ({stylegan_script_path})")
    else:
        _warn(
            "StyleGAN3 inference script missing",
            f"Run: bash install/install_stylegan3.sh (expected {stylegan_script_path})",
        )

    # ── Stage backend policy ───────────────────────────────────────────────
    console.print("\n[bold]Stage Backend Policy[/bold]")
    master_policy = resolve_stage_backend("master_discovery")
    preview_policy = resolve_stage_backend("master_discovery", preview=True)
    identity_policy = resolve_stage_backend("identity_pack")
    expansion_policy = resolve_stage_backend("dataset_expansion")
    _ok(f"master_discovery backend policy: {master_policy['backend']}")
    console.print(f"  [dim]master_discovery mode: {discovery_backend_report['discovery_mode']}[/dim]")
    _ok(f"master_discovery preview backend policy: {preview_policy['backend']}")
    _ok(f"identity_pack backend policy: {identity_policy['backend']}")
    _ok(f"dataset_expansion backend policy: {expansion_policy['backend']}")

    console.print("\n[bold]Discovery Backends[/bold]")
    requested_backend_report = discovery_backend_report["requested_backend_report"]
    description_backend_report = discovery_backend_report["description_backend_report"]
    fallback_backend_report = discovery_backend_report["fallback_backend_report"]
    if requested_backend_report["available"]:
        _ok(
            f"master_discovery backend ready ({requested_backend_report['backend']}: "
            f"{requested_backend_report['reason'] or 'ready'})"
        )
    elif fallback_backend_report["available"]:
        _warn(
            f"master_discovery requested backend unavailable ({requested_backend_report['backend']})",
            f"fallback {fallback_backend_report['backend']} is ready; reason: {requested_backend_report['reason']}",
        )
    else:
        _fail(
            f"master_discovery backend unavailable ({requested_backend_report['backend']})",
            requested_backend_report["reason"] or "No configured fallback backend is ready",
        )

    if stylegan_diag["ready"]:
        _ok("StyleGAN3 discovery backend ready")
    elif fallback_backend_report["available"]:
        _warn(
            "StyleGAN3 discovery backend not ready",
            "; ".join(stylegan_diag["issues"]) or "run bash install/install_stylegan3.sh",
        )
    else:
        _fail(
            "StyleGAN3 discovery backend not ready",
            "; ".join(stylegan_diag["issues"]) or "run bash install/install_stylegan3.sh",
        )

    if description_backend_report["available"]:
        _ok(
            f"description-first backend ready ({description_backend_report['backend']}: "
            f"{description_backend_report['reason'] or 'ready'})"
        )
    else:
        _warn(
            f"description-first backend unavailable ({description_backend_report['backend']})",
            description_backend_report["reason"] or "run ComfyUI-backed discovery setup",
        )

    if fallback_backend_report["available"]:
        _ok(
            f"SDXL discovery fallback ready ({fallback_backend_report['backend']}: "
            f"{fallback_backend_report['reason'] or 'ready'})"
        )
    else:
        _warn(
            f"SDXL discovery fallback unavailable ({fallback_backend_report['backend']})",
            fallback_backend_report["reason"] or "fallback discovery backend unavailable",
        )

    preview_backend_report = discovery_backend_report["preview_backend_report"]
    if discovery_backend_report["preview_enabled"]:
        if preview_backend_report["available"]:
            _ok(
                f"preview backend ready ({preview_backend_report['backend']}: "
                f"{preview_backend_report['reason'] or 'ready'})"
            )
        else:
            _warn(
                f"preview backend unavailable ({preview_backend_report['backend']})",
                preview_backend_report["reason"] or "Preview renders will be skipped",
            )

    # ── Workflow templates ─────────────────────────────────────────────────
    console.print("\n[bold]Workflow templates[/bold]")
    wdir = workflows_dir()
    for wf in [
        "01_master_face_discovery.json",
        "02_identity_pack.json",
        "03_dataset_expansion.json",
        "04_validation.json",
    ]:
        if (wdir / wf).exists():
            _ok(f"workflows/{wf}")
        else:
            _fail(f"workflows/{wf}: MISSING")

    # ── Identity scoring readiness ─────────────────────────────────────────
    console.print("\n[bold]Identity scoring[/bold]")
    for line in format_runtime_report(scoring_report):
        console.print(f"  [dim]{line}[/dim]")

    torch_diag = scoring_report["torch"]
    ort_diag = scoring_report["onnxruntime"]
    face_diag = scoring_report["face_analysis"]

    if torch_diag["installed"]:
        _ok(f"torch {torch_diag['version']}")
        if torch_diag["cuda_available"]:
            _ok(f"torch CUDA ready ({torch_diag['cuda_version'] or 'unknown'})")
        else:
            _fail("torch cuda availability: False", "Install a CUDA-enabled PyTorch build")
    else:
        _fail(
            "torch not installed",
            torch_diag["error"] or "Install a CUDA-enabled PyTorch build",
        )

    if ort_diag["packages"]["onnxruntime-gpu"]["installed"]:
        _ok(f"onnxruntime-gpu installed ({ort_diag['packages']['onnxruntime-gpu']['version']})")
    else:
        _fail(
            "onnxruntime-gpu not installed",
            "Run: bash install/install_onnxruntime.sh",
        )

    if ort_diag["packages"]["onnxruntime"]["installed"]:
        _fail(
            "package conflict: onnxruntime CPU package is installed",
            "Run: bash install/install_onnxruntime.sh",
        )
    else:
        _ok("onnxruntime CPU package absent")

    if ort_diag["package_conflict"]:
        _fail(
            "package conflict: both onnxruntime and onnxruntime-gpu are installed",
            "Run: bash install/install_onnxruntime.sh",
        )

    if not ort_diag["imported"]:
        _fail(
            f"onnxruntime import failed: {ort_diag['error']}",
            "Run: bash install/install_onnxruntime.sh",
        )
    elif ort_diag["cuda_provider_available"]:
        _ok("CUDAExecutionProvider exposed by onnxruntime")
    else:
        providers = ", ".join(ort_diag["providers"]) if ort_diag["providers"] else "none"
        _fail(
            f"CUDAExecutionProvider missing from onnxruntime providers ({providers})",
            "Run: bash install/install_onnxruntime.sh",
        )
    if ort_diag["imported"] and ort_diag["cuda_provider_loadable"]:
        _ok("CUDAExecutionProvider loadable at runtime")
    elif ort_diag["imported"]:
        _fail(
            f"CUDAExecutionProvider not loadable ({ort_diag['error'] or 'runtime probe failed'})",
            "Run: bash install/install_onnxruntime.sh",
        )
    if ort_diag["missing_cuda_libs"]:
        _fail(
            f"Missing CUDA runtime libs ({', '.join(ort_diag['missing_cuda_libs'])})",
            "Source install/activate_cuda_runtime.sh before GPU runtime checks",
        )
    else:
        _ok("Expected CUDA runtime libs visible to ONNX Runtime")

    if face_diag["insightface_installed"]:
        _ok("insightface Python package installed")
    else:
        _fail(
            f"insightface import failed: {face_diag['error']}",
            "pip install insightface",
        )

    if face_diag["ready"]:
        _ok("FaceAnalysis(antelopev2): loaded successfully")
    else:
        _fail(
            f"FaceAnalysis(antelopev2): {face_diag['error'] or 'not ready'}",
            "Ensure antelopev2 files are present and CUDAExecutionProvider is available",
        )
    if face_diag["ready"] and face_diag["gpu_ready"]:
        _ok("FaceAnalysis(antelopev2) using CUDAExecutionProvider")
    elif face_diag["ready"]:
        _fail(
            f"FaceAnalysis(antelopev2) fell back to {face_diag['provider'] or 'CPU'}",
            "Production discovery/scoring should not run on InsightFace CPU fallback",
        )
    if face_diag["ready"] and face_diag.get("age_model_ready"):
        _ok("FaceAnalysis age-estimation model ready")
    elif face_diag["ready"]:
        _fail(
            "FaceAnalysis age-estimation model missing",
            "Ensure antelopev2/genderage.onnx is present for Stage 1 age gating",
        )

    # ── Summary ────────────────────────────────────────────────────────────
    console.print()
    console.print(
        f"[bold]Summary:[/bold] "
        f"[green]{ok_count} OK[/green]  "
        f"[yellow]{warn_count} warn[/yellow]  "
        f"[red]{fail_count} fail[/red]"
    )
    if fail_count:
        console.print(
            "[red]Some pipeline stages will not run until all failures are resolved.[/red]"
        )
        raise typer.Exit(1)
    elif warn_count:
        console.print(
            "[yellow]Pipeline can run but some optional features are unavailable.[/yellow]"
        )
