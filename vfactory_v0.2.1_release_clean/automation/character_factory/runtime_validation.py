"""Phase 2 ownership: Category B.

Orchestration ownership declared in ``src/vfactory/``.
Physical move to ``src/vfactory/`` deferred to Phase 3.
Do NOT add new public API here; extend via ``src/vfactory/core/`` modules.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.metadata as metadata
import importlib
import os
import sys
from pathlib import Path

EXPECTED_ANTELOPE_FILES = [
    "1k3d68.onnx",
    "2d106det.onnx",
    "genderage.onnx",
    "glintr100.onnx",
    "scrfd_10g_bnkps.onnx",
]

EXPECTED_CUDA_LIBS = [
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libnvrtc.so.12",
    "libcufft.so.11",
    "libcudart.so.12",
]


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _models_dir_path() -> Path:
    try:
        from .config import models_dir
    except Exception:
        return _project_root() / "models"
    return models_dir()


def _insightface_root() -> Path:
    try:
        from .config import global_config, project_root
    except Exception:
        return _models_dir_path() / "insightface"

    cfg = global_config()
    return (
        project_root()
        / cfg.get("paths", {}).get("models_dir", "models")
        / "insightface"
    )


def _dist_info(name: str) -> dict:
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return {"installed": False, "version": None, "location": None}

    return {
        "installed": True,
        "version": dist.version,
        "location": str(Path(dist.locate_file("")).resolve()),
    }


def get_torch_diagnostics() -> dict:
    try:
        import torch
    except Exception as exc:
        return {
            "installed": False,
            "version": None,
            "cuda_version": None,
            "cuda_available": False,
            "error": str(exc),
        }

    return {
        "installed": True,
        "version": getattr(torch, "__version__", "unknown"),
        "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "error": "",
    }


def get_onnxruntime_diagnostics() -> dict:
    packages = {
        "onnxruntime": _dist_info("onnxruntime"),
        "onnxruntime-gpu": _dist_info("onnxruntime-gpu"),
    }
    result = {
        "packages": packages,
        "imported": False,
        "version": None,
        "path": None,
        "providers": [],
        "cuda_provider_available": False,
        "cuda_provider_loadable": False,
        "cuda_session_provider": None,
        "missing_cuda_libs": [],
        "visible_cuda_lib_dirs": [],
        "error": "",
        "package_conflict": packages["onnxruntime"]["installed"] and packages["onnxruntime-gpu"]["installed"],
    }

    try:
        import onnxruntime as ort
    except Exception as exc:
        result["error"] = str(exc)
        return result

    result["imported"] = True
    result["version"] = getattr(ort, "__version__", "unknown")
    result["path"] = getattr(ort, "__file__", None)

    try:
        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload()
    except Exception:
        pass

    try:
        result["providers"] = list(ort.get_available_providers())
    except Exception as exc:
        result["error"] = str(exc)
        return result

    result["cuda_provider_available"] = "CUDAExecutionProvider" in result["providers"]
    result["visible_cuda_lib_dirs"] = _cuda_library_dirs()
    result["missing_cuda_libs"] = _missing_cuda_libs()
    if result["cuda_provider_available"]:
        loadable, session_provider, load_error = _probe_ort_cuda_session(ort)
        result["cuda_provider_loadable"] = loadable
        result["cuda_session_provider"] = session_provider
        if load_error:
            result["error"] = load_error
    return result


def _cuda_library_dirs() -> list[str]:
    paths = [item for item in str(os.environ.get("LD_LIBRARY_PATH", "")).split(":") if item]
    return sorted(dict.fromkeys(paths))


def _missing_cuda_libs() -> list[str]:
    missing: list[str] = []
    for lib in EXPECTED_CUDA_LIBS:
        try:
            ctypes.CDLL(lib)
        except OSError:
            missing.append(lib)
    return missing


def _probe_ort_cuda_session(ort) -> tuple[bool, str | None, str]:
    try:
        ort_path = Path(getattr(ort, "__file__", "")).resolve()
        provider_lib = ort_path.parent / "capi" / "libonnxruntime_providers_cuda.so"
        if not provider_lib.exists():
            return False, None, f"missing provider library: {provider_lib}"
        ctypes.CDLL(str(provider_lib))
        return True, "CUDAExecutionProvider", ""
    except Exception as exc:
        return False, None, str(exc)


def get_antelopev2_diagnostics() -> dict:
    ante_dir = _models_dir_path() / "insightface" / "models" / "antelopev2"
    files: list[dict] = []
    missing: list[str] = []
    empty: list[str] = []

    for name in EXPECTED_ANTELOPE_FILES:
        path = ante_dir / name
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        files.append(
            {
                "name": name,
                "path": str(path),
                "exists": exists,
                "size_bytes": size,
            }
        )
        if not exists:
            missing.append(name)
        elif size <= 0:
            empty.append(name)

    return {
        "dir": str(ante_dir),
        "dir_exists": ante_dir.exists(),
        "files": files,
        "missing": missing,
        "empty": empty,
        "ready": ante_dir.exists() and not missing and not empty,
    }


def get_face_analysis_diagnostics() -> dict:
    models = get_antelopev2_diagnostics()
    result = {
        "insightface_installed": False,
        "root": None,
        "ready": False,
        "gpu_ready": False,
        "provider": None,
        "error": "",
        "models_ready": models["ready"],
    }

    try:
        from insightface.app import FaceAnalysis
    except Exception as exc:
        result["error"] = str(exc)
        return result

    result["insightface_installed"] = True
    insightface_root = _insightface_root()
    result["root"] = str(insightface_root)

    if not models["ready"]:
        result["error"] = "antelopev2 model files missing or empty"
        return result

    try:
        app = FaceAnalysis(
            name="antelopev2",
            root=str(insightface_root),
            allowed_modules=["detection", "recognition", "genderage"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0, det_size=(640, 640))
    except Exception as exc:
        result["error"] = str(exc)
        return result

    result["ready"] = True
    providers = getattr(getattr(app, "models", {}), "values", lambda: [])()
    provider_name = None
    for model in providers:
        session = getattr(model, "session", None)
        if session is not None:
            current = next(iter(session.get_providers() or []), None)
            if current:
                provider_name = current
                break
    result["provider"] = provider_name
    result["gpu_ready"] = provider_name == "CUDAExecutionProvider"
    try:
        app_models = getattr(app, "models", {}) or {}
        result["age_model_ready"] = "genderage" in app_models
    except Exception:
        result["age_model_ready"] = False
    return result


def probe_stylegan3_custom_ops(repo_dir: Path) -> tuple[bool, str]:
    repo_dir = Path(repo_dir).expanduser().resolve()
    if not repo_dir.exists():
        return False, f"StyleGAN3 repo missing ({repo_dir})"

    custom_ops_path = repo_dir / "torch_utils" / "custom_ops.py"
    if not custom_ops_path.exists():
        return False, f"StyleGAN3 custom ops missing ({custom_ops_path})"

    try:
        import torch
    except Exception as exc:
        return False, f"PyTorch unavailable for StyleGAN3 custom-op probe ({exc})"

    if not bool(torch.cuda.is_available()):
        return False, "torch.cuda.is_available() is False for StyleGAN3 custom-op probe"

    repo_str = str(repo_dir)
    inserted = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        inserted = True

    try:
        for module_name in ("bias_act", "upfirdn2d", "filtered_lrelu"):
            module = importlib.import_module(f"torch_utils.ops.{module_name}")
            init = getattr(module, "_init", None)
            if callable(init):
                init()
        return True, ""
    except Exception as exc:
        return False, str(exc)
    finally:
        if inserted:
            try:
                sys.path.remove(repo_str)
            except ValueError:
                pass


def get_stylegan3_diagnostics() -> dict:
    try:
        from .config import resolve_stage_backend, stylegan3_runtime_settings
    except Exception as exc:
        return {
            "configured_backend": "stylegan_ffhq",
            "repo_dir": None,
            "script_path": None,
            "model_path": None,
            "device": None,
            "noise_mode": None,
            "truncation_psi": None,
            "repo_exists": False,
            "script_exists": False,
            "model_exists": False,
            "device_supported": False,
            "torch_cuda_available": False,
            "ready": False,
            "issues": [str(exc)],
        }

    runtime = stylegan3_runtime_settings()
    repo_dir = Path(runtime["repo_dir"]).expanduser()
    script_path = Path(runtime["script_path"]).expanduser()
    model_path = Path(runtime["model_path"]).expanduser()
    device = str(runtime["device"] or "cuda").strip().lower()
    noise_mode = str(runtime["noise_mode"] or "const").strip().lower()
    issues: list[str] = []
    repo_exists = repo_dir.exists()
    script_exists = script_path.exists()
    model_exists = model_path.exists()
    device_supported = device == "cuda" or device.startswith("cuda:")
    torch_cuda_available = False
    custom_ops_ready = False
    custom_ops_error = ""

    try:
        import torch

        torch_cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:
        issues.append(f"torch unavailable for StyleGAN3 ({exc})")

    if not repo_exists:
        issues.append(f"StyleGAN3 repo missing ({repo_dir})")
    if not script_exists:
        issues.append(f"StyleGAN3 gen_images.py missing ({script_path})")
    if not model_exists:
        issues.append(f"StyleGAN3 FFHQ weights missing ({model_path})")
    if not device_supported:
        issues.append(f"StyleGAN3 device unsupported ({device})")
    elif not torch_cuda_available:
        issues.append("StyleGAN3 requires CUDA but torch.cuda.is_available() is False")
    if noise_mode not in {"const", "random", "none"}:
        issues.append(f"StyleGAN3 noise mode invalid ({noise_mode})")
    if repo_exists and script_exists and model_exists and device_supported and torch_cuda_available:
        custom_ops_ready, custom_ops_error = probe_stylegan3_custom_ops(repo_dir)
        if not custom_ops_ready and custom_ops_error:
            issues.append(f"StyleGAN3 custom CUDA ops unavailable ({custom_ops_error})")

    return {
        "configured_backend": resolve_stage_backend("master_discovery")["backend"],
        "repo_dir": str(repo_dir),
        "script_path": str(script_path),
        "model_path": str(model_path),
        "device": device,
        "noise_mode": runtime["noise_mode"],
        "truncation_psi": runtime["truncation_psi"],
        "repo_exists": repo_exists,
        "script_exists": script_exists,
        "model_exists": model_exists,
        "device_supported": device_supported,
        "torch_cuda_available": torch_cuda_available,
        "custom_ops_ready": custom_ops_ready,
        "custom_ops_error": custom_ops_error,
        "ready": not issues,
        "issues": issues,
    }


def _discovery_backend_availability(name: str, stage_cfg: object) -> dict:
    try:
        from .discovery_backends import get_discovery_backend
    except Exception as exc:
        return {"backend": name, "available": False, "reason": str(exc)}

    try:
        backend = get_discovery_backend(name)
        availability = backend.availability(stage_cfg)
        return {
            "backend": name,
            "available": bool(availability.available),
            "reason": str(availability.reason or ""),
        }
    except Exception as exc:
        return {"backend": name, "available": False, "reason": str(exc)}


def collect_discovery_backend_report() -> dict:
    from .config import resolve_stage_backend, stage_backend_settings, generation_config
    from .discovery import discovery_mode, load_discovery_stage_config, normalize_discovery_backend_name

    stage_cfg = load_discovery_stage_config(generation_config().get("master_face_discovery", {}))
    stage_policy = stage_backend_settings()
    requested_backend = resolve_stage_backend("master_discovery")
    preview_backend = resolve_stage_backend("master_discovery", preview=True)
    requested_report = _discovery_backend_availability(normalize_discovery_backend_name(requested_backend["backend"]), stage_cfg)
    description_report = _discovery_backend_availability(normalize_discovery_backend_name(stage_cfg.description_backend), stage_cfg)
    fallback_report = _discovery_backend_availability(normalize_discovery_backend_name(stage_cfg.fallback_backend), stage_cfg)
    preview_report = (
        _discovery_backend_availability(normalize_discovery_backend_name(preview_backend["backend"]), stage_cfg)
        if stage_cfg.enable_preview_render
        else {"backend": preview_backend["backend"], "available": False, "reason": "preview disabled"}
    )

    effective_backend = requested_report["backend"] if requested_report["available"] else ""
    fallback_used = False
    fallback_reason = ""
    mode = discovery_mode(stage_cfg)
    if mode == "description_first":
        effective_backend = description_report["backend"] if description_report["available"] else ""
        if not effective_backend and fallback_report["available"]:
            effective_backend = fallback_report["backend"]
            fallback_used = True
            fallback_reason = description_report["reason"]
    elif mode == "hybrid":
        active = []
        if requested_report["available"]:
            active.append(requested_report["backend"])
        if description_report["available"]:
            active.append(description_report["backend"])
        elif fallback_report["available"]:
            active.append(fallback_report["backend"])
            fallback_used = True
            fallback_reason = description_report["reason"]
        effective_backend = "+".join(active)
    elif not effective_backend and fallback_report["available"]:
        effective_backend = fallback_report["backend"]
        fallback_used = True
        fallback_reason = requested_report["reason"]

    return {
        "stage_policy": stage_policy,
        "discovery_mode": mode,
        "requested_backend": requested_report["backend"],
        "description_backend": description_report["backend"],
        "effective_backend": effective_backend,
        "fallback_backend": stage_cfg.fallback_backend,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "requested_backend_report": requested_report,
        "description_backend_report": description_report,
        "fallback_backend_report": fallback_report,
        "preview_enabled": bool(stage_cfg.enable_preview_render),
        "preview_backend": preview_report["backend"],
        "preview_backend_report": preview_report,
        "stylegan": get_stylegan3_diagnostics(),
    }


def collect_scoring_runtime_report() -> dict:
    torch_diag = get_torch_diagnostics()
    ort_diag = get_onnxruntime_diagnostics()
    antelope_diag = get_antelopev2_diagnostics()
    face_diag = get_face_analysis_diagnostics()

    failures: list[str] = []
    if not torch_diag["installed"]:
        failures.append(f"PyTorch not installed ({torch_diag['error']})")
    elif not torch_diag["cuda_available"]:
        failures.append("torch.cuda.is_available() is False")

    if ort_diag["package_conflict"]:
        failures.append("package conflict: both onnxruntime and onnxruntime-gpu are installed")
    if not ort_diag["packages"]["onnxruntime-gpu"]["installed"]:
        failures.append("onnxruntime-gpu is not installed")
    if ort_diag["packages"]["onnxruntime"]["installed"]:
        failures.append("onnxruntime CPU package is installed and may shadow GPU runtime")
    if not ort_diag["imported"]:
        failures.append(f"onnxruntime import failed ({ort_diag['error']})")
    elif not ort_diag["cuda_provider_available"]:
        providers = ", ".join(ort_diag["providers"]) if ort_diag["providers"] else "none"
        failures.append(f"CUDAExecutionProvider missing from onnxruntime providers ({providers})")
    elif not ort_diag["cuda_provider_loadable"]:
        failures.append(f"CUDAExecutionProvider not loadable ({ort_diag['error'] or 'runtime probe failed'})")
    if ort_diag["missing_cuda_libs"]:
        failures.append(f"missing CUDA runtime libs: {', '.join(ort_diag['missing_cuda_libs'])}")

    if not antelope_diag["dir_exists"]:
        failures.append(f"antelopev2 directory missing ({antelope_diag['dir']})")
    if antelope_diag["missing"]:
        failures.append(f"antelopev2 missing files: {', '.join(antelope_diag['missing'])}")
    if antelope_diag["empty"]:
        failures.append(f"antelopev2 empty files: {', '.join(antelope_diag['empty'])}")

    if not face_diag["insightface_installed"]:
        failures.append(f"insightface import failed ({face_diag['error']})")
    elif not face_diag["ready"]:
        failures.append(f"FaceAnalysis(antelopev2) init failed ({face_diag['error']})")
    elif not face_diag["gpu_ready"]:
        failures.append(f"FaceAnalysis(antelopev2) fell back to {face_diag['provider'] or 'CPU'}")
    elif not face_diag.get("age_model_ready", False):
        failures.append("FaceAnalysis(antelopev2) missing genderage age-estimation model")

    return {
        "ready": not failures,
        "failures": failures,
        "torch": torch_diag,
        "onnxruntime": ort_diag,
        "antelopev2": antelope_diag,
        "face_analysis": face_diag,
    }


def collect_ort_provider_report() -> dict:
    ort_diag = get_onnxruntime_diagnostics()
    failures: list[str] = []

    if ort_diag["package_conflict"]:
        failures.append("package conflict: both onnxruntime and onnxruntime-gpu are installed")
    if not ort_diag["packages"]["onnxruntime-gpu"]["installed"]:
        failures.append("onnxruntime-gpu is not installed")
    if ort_diag["packages"]["onnxruntime"]["installed"]:
        failures.append("onnxruntime CPU package is installed and may shadow GPU runtime")
    if not ort_diag["imported"]:
        failures.append(f"onnxruntime import failed ({ort_diag['error']})")
    elif not ort_diag["cuda_provider_available"]:
        providers = ", ".join(ort_diag["providers"]) if ort_diag["providers"] else "none"
        failures.append(f"CUDAExecutionProvider missing from onnxruntime providers ({providers})")
    elif not ort_diag["cuda_provider_loadable"]:
        failures.append(f"CUDAExecutionProvider not loadable ({ort_diag['error'] or 'runtime probe failed'})")
    if ort_diag["missing_cuda_libs"]:
        failures.append(f"missing CUDA runtime libs: {', '.join(ort_diag['missing_cuda_libs'])}")

    return {
        "ready": not failures,
        "failures": failures,
        "onnxruntime": ort_diag,
    }


def format_runtime_report(report: dict) -> list[str]:
    ort = report["onnxruntime"]
    torch_diag = report["torch"]
    antelope = report["antelopev2"]
    face = report["face_analysis"]
    return [
        f"torch version: {torch_diag['version'] or 'not installed'}",
        f"torch CUDA version: {torch_diag['cuda_version'] or 'unknown'}",
        f"torch cuda available: {torch_diag['cuda_available']}",
        f"onnxruntime package installed: {ort['packages']['onnxruntime']['installed']} ({ort['packages']['onnxruntime']['version'] or 'n/a'})",
        f"onnxruntime-gpu package installed: {ort['packages']['onnxruntime-gpu']['installed']} ({ort['packages']['onnxruntime-gpu']['version'] or 'n/a'})",
        f"onnxruntime version: {ort['version'] or 'import failed'}",
        f"onnxruntime import path: {ort['path'] or 'n/a'}",
        f"onnxruntime providers: {', '.join(ort['providers']) if ort['providers'] else 'none'}",
        f"onnxruntime CUDA session provider: {ort['cuda_session_provider'] or 'n/a'}",
        f"missing CUDA libs: {', '.join(ort['missing_cuda_libs']) if ort['missing_cuda_libs'] else 'none'}",
        f"antelopev2 dir: {antelope['dir']}",
        f"antelopev2 files ready: {antelope['ready']}",
        f"FaceAnalysis root: {face['root'] or 'n/a'}",
        f"FaceAnalysis ready: {face['ready']}",
        f"FaceAnalysis provider: {face['provider'] or 'n/a'}",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate ORT GPU and InsightFace scoring readiness.")
    parser.add_argument(
        "--mode",
        choices=["setup", "doctor"],
        default="doctor",
        help="Controls log prefixes only.",
    )
    parser.add_argument(
        "--check",
        choices=["full", "ort"],
        default="full",
        help="Validate only ONNX Runtime provider readiness or the full scoring runtime.",
    )
    args = parser.parse_args(argv)
    prefix = "[setup]" if args.mode == "setup" else "[doctor]"

    if args.check == "ort":
        report = collect_ort_provider_report()
        ort = report["onnxruntime"]
        print(f"{prefix} ONNX Runtime diagnostics")
        print(f"{prefix} onnxruntime package installed: {ort['packages']['onnxruntime']['installed']} ({ort['packages']['onnxruntime']['version'] or 'n/a'})")
        print(f"{prefix} onnxruntime-gpu package installed: {ort['packages']['onnxruntime-gpu']['installed']} ({ort['packages']['onnxruntime-gpu']['version'] or 'n/a'})")
        print(f"{prefix} onnxruntime version: {ort['version'] or 'import failed'}")
        print(f"{prefix} onnxruntime import path: {ort['path'] or 'n/a'}")
        print(f"{prefix} onnxruntime providers: {', '.join(ort['providers']) if ort['providers'] else 'none'}")
        if report["ready"]:
            print(f"{prefix} ONNX Runtime GPU provider ready")
            return 0
        print(f"{prefix} ONNX Runtime GPU provider INVALID")
        for item in report["failures"]:
            print(f"{prefix} fail: {item}")
        print(f"{prefix} action: run bash install/install_onnxruntime.sh")
        return 1

    report = collect_scoring_runtime_report()
    print(f"{prefix} Scoring runtime diagnostics")
    for line in format_runtime_report(report):
        print(f"{prefix} {line}")

    if report["ready"]:
        print(f"{prefix} scoring runtime ready")
        return 0

    print(f"{prefix} scoring runtime INVALID")
    for item in report["failures"]:
        print(f"{prefix} fail: {item}")
    print(f"{prefix} action: run vfactory doctor for full diagnostics")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
