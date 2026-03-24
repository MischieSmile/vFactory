from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

from .base import BackendAvailability, DiscoveryBackend, DiscoveryCandidate, DiscoveryGenerationRequest


class StyleGANFFHQDiscoveryBackend(DiscoveryBackend):
    backend_name = "stylegan_ffhq"
    supports_checkpoint_override = False
    supports_preview_render = False

    def _path_from_config(self, value: str, default_rel: str = "") -> Path | None:
        raw = str(value or "").strip()
        if not raw and not default_rel:
            return None
        path = Path(raw or default_rel).expanduser()
        if path.is_absolute():
            return path
        from ..config import project_root

        return project_root() / path

    def _repo_dir(self, stage_cfg: object) -> Path | None:
        value = str(getattr(stage_cfg, "stylegan_repo_dir", "") or "").strip()
        return self._path_from_config(value, "external/stylegan3")

    def _script_path(self, stage_cfg: object) -> Path | None:
        explicit = str(getattr(stage_cfg, "stylegan_script_path", "") or "").strip()
        if explicit:
            return self._path_from_config(explicit)
        repo_dir = self._repo_dir(stage_cfg)
        if repo_dir is None:
            return None
        return repo_dir / "gen_images.py"

    def _network_path(self, stage_cfg: object) -> Path | None:
        explicit = str(
            getattr(stage_cfg, "stylegan_model_path", "")
            or getattr(stage_cfg, "stylegan_network_pickle", "")
            or ""
        ).strip()
        return self._path_from_config(explicit, "models/stylegan3/stylegan3-r-ffhq-1024x1024.pkl")

    def _python_executable(self, stage_cfg: object) -> str:
        return str(getattr(stage_cfg, "stylegan_python_executable", "") or "python3").strip()

    def _device(self, stage_cfg: object) -> str:
        return str(getattr(stage_cfg, "stylegan_device", "") or "cuda").strip().lower()

    def _noise_mode(self, stage_cfg: object) -> str:
        return str(getattr(stage_cfg, "stylegan_noise_mode", "") or "const").strip().lower()

    def availability(self, stage_cfg: object) -> BackendAvailability:
        script_path = self._script_path(stage_cfg)
        network_path = self._network_path(stage_cfg)
        repo_dir = self._repo_dir(stage_cfg)
        device = self._device(stage_cfg)
        noise_mode = self._noise_mode(stage_cfg)
        if repo_dir is None or not repo_dir.exists():
            return BackendAvailability(False, "StyleGAN3 repo missing; run bash install/install_stylegan3.sh")
        if script_path is None or not script_path.exists():
            return BackendAvailability(False, "StyleGAN3 gen_images.py missing; run bash install/install_stylegan3.sh")
        if network_path is None or not network_path.exists():
            return BackendAvailability(False, "StyleGAN3 FFHQ model missing; run bash install/install_stylegan3.sh")
        if device not in {"cuda", "cuda:0"} and not device.startswith("cuda:"):
            return BackendAvailability(False, f"StyleGAN3 device '{device}' is unsupported; use cuda or cuda:<index>")
        if noise_mode not in {"const", "random", "none"}:
            return BackendAvailability(False, f"StyleGAN3 noise mode '{noise_mode}' is invalid")
        try:
            import torch
        except Exception as exc:
            return BackendAvailability(False, f"PyTorch unavailable for StyleGAN3 ({exc})")
        if not bool(torch.cuda.is_available()):
            return BackendAvailability(False, "torch.cuda.is_available() is False for StyleGAN3")
        from ..runtime_validation import probe_stylegan3_custom_ops

        custom_ops_ready, custom_ops_error = probe_stylegan3_custom_ops(repo_dir)
        if not custom_ops_ready:
            return BackendAvailability(
                False,
                f"StyleGAN3 custom CUDA ops are not ready ({custom_ops_error}); run bash install/install_stylegan3.sh",
            )
        return BackendAvailability(True, str(network_path))

    def generate(self, request: DiscoveryGenerationRequest) -> list[DiscoveryCandidate]:
        availability = self.availability(request.stage_cfg)
        if not availability.available:
            raise RuntimeError(availability.reason)

        script_path = self._script_path(request.stage_cfg)
        network_path = self._network_path(request.stage_cfg)
        assert script_path is not None
        assert network_path is not None
        repo_dir = self._repo_dir(request.stage_cfg)
        assert repo_dir is not None
        python_executable = self._python_executable(request.stage_cfg)
        device = self._device(request.stage_cfg)
        noise_mode = self._noise_mode(request.stage_cfg)
        truncation = float(getattr(request.stage_cfg, "stylegan_truncation_psi", 0.75))
        rng = random.Random(int(request.seed_base or random.randint(0, 2**32 - 1)))
        target_count = int(request.sample_count)
        seed_pool = sorted(rng.sample(range(1, 2**31 - 1), max(target_count * 3, target_count)))

        request.output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="stylegan_discovery_") as tmpdir:
            temp_dir = Path(tmpdir)
            by_seed = self._render_seed_batch(
                repo_dir=repo_dir,
                script_path=script_path,
                network_path=network_path,
                python_executable=python_executable,
                device=device,
                noise_mode=noise_mode,
                truncation=truncation,
                outdir=temp_dir,
                seeds=seed_pool,
            )
            filtered_seeds = self._prefilter_rendered_seeds(request, by_seed, target_count)

            if len(filtered_seeds) < target_count:
                extra_pool = sorted(rng.sample(range(1, 2**31 - 1), max(target_count * 2, target_count)))
                extra_dir = temp_dir / "top_up"
                extra_dir.mkdir(parents=True, exist_ok=True)
                extra_rendered = self._render_seed_batch(
                    repo_dir=repo_dir,
                    script_path=script_path,
                    network_path=network_path,
                    python_executable=python_executable,
                    device=device,
                    noise_mode=noise_mode,
                    truncation=truncation,
                    outdir=extra_dir,
                    seeds=extra_pool,
                )
                by_seed.update(extra_rendered)
                for seed in self._prefilter_rendered_seeds(request, extra_rendered, target_count):
                    if seed not in filtered_seeds:
                        filtered_seeds.append(seed)
                    if len(filtered_seeds) >= target_count:
                        break

            seeds = filtered_seeds[:target_count] or sorted(seed_pool[:target_count])
            candidates: list[DiscoveryCandidate] = []
            for index, seed in enumerate(seeds):
                source = by_seed.get(seed)
                if source is None:
                    continue
                dest = request.output_dir / f"{request.char_id}_stylegan_{index:04d}.png"
                shutil.copy2(source, dest)
                candidates.append(
                    DiscoveryCandidate(
                        candidate_id=f"stylegan_ffhq_{index:04d}",
                        image_path=dest,
                        discovery_backend=self.backend_name,
                        effective_checkpoint_or_backend=str(network_path),
                        latent_id=f"stylegan_seed_{seed}",
                        seed=seed,
                        metadata={
                            "seed": seed,
                            "latent_id": f"stylegan_seed_{seed}",
                            "discovery_backend": self.backend_name,
                            "effective_checkpoint_or_backend": str(network_path),
                            "stylegan_model_path": str(network_path),
                            "stylegan_device": device,
                            "stylegan_noise_mode": noise_mode,
                            "stylegan_truncation_psi": truncation,
                            "stylegan_script_path": str(script_path),
                            "stylegan_network_pickle": str(network_path),
                        },
                    )
                )
            latent_manifest = request.output_dir / "stylegan_latents.json"
            latent_manifest.write_text(
                json.dumps(
                    {
                        "discovery_backend": self.backend_name,
                        "network_pickle": str(network_path),
                        "stylegan_model_path": str(network_path),
                        "stylegan_repo_dir": str(repo_dir),
                        "stylegan_device": device,
                        "stylegan_noise_mode": noise_mode,
                        "truncation_psi": truncation,
                        "sample_count": len(candidates),
                        "candidates": [
                            {
                                "candidate_id": candidate.candidate_id,
                                "image_path": str(candidate.image_path),
                                "seed": candidate.seed,
                                "latent_id": candidate.latent_id,
                            }
                            for candidate in candidates
                        ],
                    },
                    indent=2,
                )
            )
            return candidates

    def _render_seed_batch(
        self,
        *,
        repo_dir: Path,
        script_path: Path,
        network_path: Path,
        python_executable: str,
        device: str,
        noise_mode: str,
        truncation: float,
        outdir: Path,
        seeds: list[int],
    ) -> dict[int, Path]:
        command = [
            python_executable,
            str(script_path),
            "--outdir",
            str(outdir),
            "--network",
            str(network_path),
            "--seeds",
            ",".join(str(seed) for seed in seeds),
            "--trunc",
            str(truncation),
            "--noise-mode",
            noise_mode,
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{repo_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(repo_dir)
        env.setdefault("TORCH_EXTENSIONS_DIR", str(repo_dir / ".torch_extensions"))
        if device.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, cwd=str(repo_dir), env=env)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            raise RuntimeError(f"StyleGAN3 discovery failed: {detail}") from exc
        rendered: dict[int, Path] = {}
        for image_path in sorted(outdir.glob("*.png")):
            stem = image_path.stem.lower()
            if not stem.startswith("seed"):
                continue
            try:
                rendered[int(stem.replace("seed", ""))] = image_path
            except ValueError:
                continue
        if not rendered:
            raise RuntimeError("StyleGAN discovery did not write any PNG outputs")
        return rendered

    def _prefilter_rendered_seeds(
        self,
        request: DiscoveryGenerationRequest,
        rendered: dict[int, Path],
        target_count: int,
    ) -> list[int]:
        from ..scoring import estimate_face_age

        accepted: list[int] = []
        minimum = min(int(request.stage_cfg.min_age), int(request.stage_cfg.max_age))
        maximum = max(int(request.stage_cfg.min_age), int(request.stage_cfg.max_age))
        for seed, image_path in sorted(rendered.items()):
            if not self._seed_matches_concept(request, image_path):
                continue
            age = estimate_face_age(image_path)
            if age is not None and (float(age) > float(maximum) or float(age) < float(minimum) - 3.0):
                continue
            accepted.append(seed)
            if len(accepted) >= target_count:
                break
        return accepted

    def _seed_matches_concept(self, request: DiscoveryGenerationRequest, preview_path: Path) -> bool:
        from ..discovery import _concept_source_text

        source = _concept_source_text(request.char)
        if any(token in source for token in ("dark hair", "black hair", "dark straight hair")):
            try:
                import cv2
                img_bgr = cv2.imread(str(preview_path))
                if img_bgr is None:
                    return False
                hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
                hair_band = hsv[: max(1, hsv.shape[0] // 3), :, :]
                value_mean = float(hair_band[:, :, 2].mean())
                sat_mean = float(hair_band[:, :, 1].mean())
                if value_mean > 115.0 and sat_mean > 35.0:
                    return False
            except Exception:
                return True
        return True
