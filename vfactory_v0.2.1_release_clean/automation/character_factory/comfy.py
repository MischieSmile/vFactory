"""Phase 2 ownership: Category C — permanent integration boundary.

This module is the external integration layer for ComfyUI / workflow execution.
It must NOT be moved to ``src/vfactory/``.
All callers access this via ``automation.character_factory.`` — do not re-path.
"""
from __future__ import annotations
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import requests


class ComfyClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8188,
        timeout: int = 300,
        poll_interval: float = 2.0,
    ):
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.client_id = str(uuid.uuid4())

    def is_running(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/system_stats", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def system_stats(self) -> dict:
        r = requests.get(f"{self.base_url}/system_stats", timeout=5)
        r.raise_for_status()
        return r.json()

    def queue_prompt(self, workflow: dict) -> str:
        # Strip metadata keys that aren't real ComfyUI nodes
        clean = {k: v for k, v in workflow.items() if not k.startswith("_")}
        payload = {"prompt": clean, "client_id": self.client_id}
        r = requests.post(f"{self.base_url}/prompt", json=payload, timeout=30)
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise RuntimeError(f"ComfyUI rejected prompt: {data['error']}")
        return data["prompt_id"]

    def get_history(self, prompt_id: str) -> dict:
        r = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=10)
        r.raise_for_status()
        return r.json()

    def get_registered_node_classes(self) -> set[str]:
        r = requests.get(f"{self.base_url}/object_info", timeout=10)
        r.raise_for_status()
        return set(r.json().keys())

    def get_object_info(self) -> dict[str, Any]:
        r = requests.get(f"{self.base_url}/object_info", timeout=10)
        r.raise_for_status()
        return r.json()

    def get_node_input_choices(self, class_name: str, input_name: str) -> list[str]:
        info = self.get_object_info()
        try:
            options = info[class_name]["input"]["required"][input_name][0]
            if isinstance(options, list):
                return [str(item) for item in options]
        except Exception:
            pass
        return []

    def get_available_checkpoints(self) -> list[str]:
        return self.get_node_input_choices("CheckpointLoaderSimple", "ckpt_name")

    def get_available_vaes(self) -> list[str]:
        return self.get_node_input_choices("VAELoader", "vae_name")

    def get_available_instantid_models(self) -> list[str]:
        return self.get_node_input_choices("InstantIDModelLoader", "instantid_file")

    def get_available_controlnets(self) -> list[str]:
        return self.get_node_input_choices("ControlNetLoader", "control_net_name")

    def wait_for_completion(self, prompt_id: str) -> dict:
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            history = self.get_history(prompt_id)
            if prompt_id in history:
                result = history[prompt_id]
                # Check for execution errors
                status = result.get("status", {})
                if status.get("status_str") == "error":
                    msgs = status.get("messages", [])
                    raise RuntimeError(f"ComfyUI execution error: {msgs}")
                return result
            time.sleep(self.poll_interval)
        raise TimeoutError(
            f"ComfyUI job {prompt_id} did not complete within {self.timeout}s"
        )

    def get_output_images(self, job_result: dict) -> list[dict]:
        images = []
        for node_output in job_result.get("outputs", {}).values():
            images.extend(node_output.get("images", []))
        return images

    def upload_image(self, image_path: Path) -> str:
        """
        Upload a local image to ComfyUI's input directory.
        Returns the filename ComfyUI assigned (use this in LoadImage nodes).
        """
        with open(image_path, "rb") as f:
            r = requests.post(
                f"{self.base_url}/upload/image",
                files={"image": (image_path.name, f, "image/png")},
                data={"overwrite": "true"},
                timeout=30,
            )
        r.raise_for_status()
        return r.json()["name"]

    def download_image(self, image_info: dict, dest_path: Path) -> Path:
        params = {
            "filename": image_info["filename"],
            "subfolder": image_info.get("subfolder", ""),
            "type": image_info.get("type", "output"),
        }
        r = requests.get(
            f"{self.base_url}/view", params=params, timeout=60, stream=True
        )
        r.raise_for_status()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        return dest_path

    @classmethod
    def from_config(cls) -> "ComfyClient":
        from .config import global_config
        cfg = global_config().get("comfyui", {})
        return cls(
            host=cfg.get("host", "127.0.0.1"),
            port=cfg.get("port", 8188),
            timeout=cfg.get("timeout", 300),
            poll_interval=cfg.get("poll_interval", 2.0),
        )


def comfyui_dir() -> Path:
    env_dir = os.environ.get("COMFYUI_DIR")
    if env_dir:
        return Path(env_dir)
    # Try common locations relative to project root
    project_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        project_root / "ComfyUI",
        Path("/workspace/ComfyUI"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    # Fallback to project-relative path
    return project_root / "ComfyUI"


def inspect_custom_node_repos(base_dir: Optional[Path] = None) -> list[dict]:
    from .config import global_config

    cfg = global_config()
    custom_nodes_dir = (base_dir or comfyui_dir()) / "custom_nodes"
    reports: list[dict] = []

    for node_name, node_cfg in cfg.get("custom_node_pins", {}).items():
        node_dir = custom_nodes_dir / node_name
        report = {
            "name": node_name,
            "path": node_dir,
            "repo": node_cfg.get("repo", ""),
            "expected_commit": node_cfg.get("commit", ""),
            "exists": node_dir.exists(),
            "installed_commit": None,
            "remote_url": None,
            "commit_ok": False,
            "remote_ok": False,
        }
        if not node_dir.exists():
            reports.append(report)
            continue

        try:
            report["installed_commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(node_dir),
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except Exception:
            report["installed_commit"] = None

        try:
            report["remote_url"] = subprocess.check_output(
                ["git", "remote", "get-url", "origin"],
                cwd=str(node_dir),
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except Exception:
            report["remote_url"] = None

        expected_commit = report["expected_commit"]
        installed_commit = report["installed_commit"] or ""
        report["commit_ok"] = bool(expected_commit) and installed_commit.startswith(expected_commit)
        report["remote_ok"] = bool(report["repo"]) and report["remote_url"] == report["repo"]
        reports.append(report)

    return reports


def verify_runtime_requirements(
    client: Optional[ComfyClient] = None,
    base_dir: Optional[Path] = None,
) -> list[str]:
    from .config import global_config

    cfg = global_config()
    issues: list[str] = []
    repo_reports = inspect_custom_node_repos(base_dir=base_dir)
    for report in repo_reports:
        name = report["name"]
        if not report["exists"]:
            issues.append(f"{name} is missing")
            continue
        if not report["remote_ok"]:
            issues.append(f"{name} origin URL does not match {report['repo']}")
        if not report["commit_ok"]:
            issues.append(
                f"{name} is at {report['installed_commit'] or '?'} not {report['expected_commit']}"
            )

    comfy = client or ComfyClient.from_config()
    required_classes: list[str] = cfg.get("required_comfyui_nodes", [])
    if required_classes:
        registered = comfy.get_registered_node_classes()
        missing = [cls for cls in required_classes if cls not in registered]
        if missing:
            issues.append(f"missing ComfyUI node classes: {', '.join(missing)}")

    return issues


def collect_model_visibility_report(client: Optional[ComfyClient] = None) -> dict[str, Any]:
    from .config import instantid_settings, sdxl_runtime_settings
    from .model_assets import instantid_paths, sdxl_vae_paths

    comfy = client or ComfyClient.from_config()
    sdxl_cfg = sdxl_runtime_settings()
    instantid_cfg = instantid_settings()
    vae_paths = sdxl_vae_paths()
    iid_paths = instantid_paths()

    available_vaes = comfy.get_available_vaes()
    available_instantid = comfy.get_available_instantid_models()
    available_controlnets = comfy.get_available_controlnets()

    configured_vae = str(sdxl_cfg["fp16_safe_vae"] or "")
    configured_instantid = str(instantid_cfg["model_name"] or "")
    configured_controlnet = str(instantid_cfg["controlnet_name"] or "")

    return {
        "configured_vae": configured_vae,
        "configured_instantid_model": configured_instantid,
        "configured_controlnet": configured_controlnet,
        "vae_file_exists": vae_paths["official"].exists() or vae_paths["alias"].exists(),
        "instantid_adapter_exists": iid_paths["adapter_official"].exists() or iid_paths["adapter_alias"].exists(),
        "instantid_controlnet_exists": iid_paths["controlnet_weights"].exists() and iid_paths["controlnet_config"].exists(),
        "available_vaes": available_vaes,
        "available_instantid_models": available_instantid,
        "available_controlnets": available_controlnets,
        "vae_visible": configured_vae in available_vaes,
        "instantid_model_visible": configured_instantid in available_instantid,
        "controlnet_visible": configured_controlnet in available_controlnets,
    }
