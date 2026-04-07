from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Optional


def _default_runtime_root() -> str:
    """Derive runtime root relative to this package (control_panel/backend/app/)."""
    return str(Path(__file__).resolve().parent.parent.parent.parent / "vfactory_v0.2.1_release_clean")


def _default_panel_dir() -> str:
    return str(Path(__file__).resolve().parent.parent.parent)


class Settings(BaseSettings):
    runtime_root: str = ""
    characters_dir: Optional[str] = None
    db_path: str = ""
    panel_logs_dir: str = ""
    comfyui_host: str = "127.0.0.1"
    comfyui_port: int = 8188
    # Full path to the vfactory CLI binary (or "vfactory" if it's on PATH)
    # Set this to the runtime venv's binary, e.g.:
    #   /path/to/vfactory_v0.2.1_release_clean/.venv/bin/vfactory
    vfactory_cmd: str = "vfactory"
    # Comma-separated list of allowed CORS origins. Defaults to localhost only.
    # For remote/production deployments, set CORS_ORIGINS in .env explicitly.
    cors_origins: str = (
        "http://localhost:3000,http://localhost:3001,http://localhost:3050,"
        "http://127.0.0.1:3000,http://127.0.0.1:3050"
    )

    # ── Job runner configuration ──────────────────────────────────────
    #
    # Maximum number of jobs that may run concurrently. Default 1 because
    # all pipeline stages contend for the single ComfyUI GPU worker.
    # Raise to 2+ only if you have multiple GPUs, or if you run jobs that
    # don't contend for the same GPU. Override via JOB_MAX_CONCURRENCY.
    job_max_concurrency: int = 1

    # Seconds between SIGTERM and SIGKILL when terminating a timed-out or
    # shutdown job. Gives ComfyUI/ONNX children a chance to flush and
    # release resources cleanly before we force-kill.
    job_terminate_grace_seconds: int = 10

    # ── Per-job-type timeouts (seconds) ───────────────────────────────
    #
    # A 6-hour hard ceiling is applied to nominally "unlimited" job types
    # (stage1_discovery, stage3_expansion, install_*, setup_server) so a
    # hung pipeline can't pin the GPU forever. Any job_type not listed
    # here falls through to job_timeout_default. Each value is
    # env-overridable: e.g. JOB_TIMEOUT_STAGE1_DISCOVERY=43200.
    job_timeout_doctor: int = 5 * 60                      # 5 min
    job_timeout_healthcheck: int = 2 * 60                 # 2 min
    job_timeout_stage1_discovery: int = 6 * 60 * 60       # 6 h ceiling
    job_timeout_stage2_identity: int = 60 * 60            # 1 h
    job_timeout_stage2_compare: int = 30 * 60             # 30 min
    job_timeout_stage3_expansion: int = 6 * 60 * 60       # 6 h ceiling
    job_timeout_stage3_score: int = 2 * 60 * 60           # 2 h
    job_timeout_stage3_export: int = 30 * 60              # 30 min
    job_timeout_start_comfyui: int = 5 * 60               # 5 min
    job_timeout_stop_comfyui: int = 2 * 60                # 2 min
    job_timeout_verify_comfy_assets: int = 5 * 60         # 5 min
    job_timeout_install_models: int = 6 * 60 * 60         # 6 h ceiling
    job_timeout_install_python: int = 30 * 60             # 30 min
    job_timeout_install_single_model: int = 2 * 60 * 60   # 2 h — matches install_python scale
    job_timeout_install_comfyui: int = 6 * 60 * 60        # 6 h ceiling
    job_timeout_install_stylegan3: int = 6 * 60 * 60      # 6 h ceiling
    job_timeout_setup_server: int = 6 * 60 * 60           # 6 h ceiling

    # Fallback timeout (seconds) for any job_type not explicitly listed.
    job_timeout_default: int = 60 * 60                    # 1 h

    # ── HTTP Basic auth ───────────────────────────────────────────────
    #
    # When PANEL_USERNAME is set (non-empty), every /api/* route requires
    # HTTP Basic credentials matching PANEL_USERNAME / PANEL_PASSWORD.
    # Leave unset for local dev — auth is skipped entirely in that case.
    #
    # Basic auth over plain HTTP leaks credentials on the wire: only
    # safe over localhost or an SSH tunnel. Do NOT expose this panel
    # on untrusted networks without HTTPS.
    panel_username: Optional[str] = None
    panel_password: Optional[str] = None

    # Host interface to bind the backend to. Default 127.0.0.1 so the
    # panel is unreachable from the network unless explicitly opened up.
    # Set to 0.0.0.0 to expose on LAN — only do this with PANEL_USERNAME
    # set, and ideally behind HTTPS.
    panel_bind_host: str = "127.0.0.1"

    model_config = {"env_file": ".env"}

    def model_post_init(self, __context) -> None:
        if not self.runtime_root:
            self.runtime_root = _default_runtime_root()
        if not self.db_path:
            self.db_path = str(Path(_default_panel_dir()) / "panel.db")
        if not self.panel_logs_dir:
            self.panel_logs_dir = str(Path(_default_panel_dir()) / "logs")

    @property
    def runtime_path(self) -> Path:
        return Path(self.runtime_root)

    @property
    def chars_path(self) -> Path:
        if self.characters_dir:
            return Path(self.characters_dir)
        return self.runtime_path / "characters"

    @property
    def configs_path(self) -> Path:
        return self.runtime_path / "configs"

    @property
    def logs_path(self) -> Path:
        return Path(self.panel_logs_dir)

    @property
    def comfyui_url(self) -> str:
        return f"http://{self.comfyui_host}:{self.comfyui_port}"

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS_ORIGINS into a list, stripping whitespace and empties."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def job_timeout_for(self, job_type: str | None) -> int:
        """Return the configured timeout (seconds) for the given job type.

        Falls back to `job_timeout_default` for unknown or missing job_types.
        """
        if not job_type:
            return self.job_timeout_default
        attr = f"job_timeout_{job_type}"
        return getattr(self, attr, self.job_timeout_default)


settings = Settings()
