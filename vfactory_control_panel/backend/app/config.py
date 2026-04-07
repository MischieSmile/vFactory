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


settings = Settings()
