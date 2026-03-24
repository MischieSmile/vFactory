import re

from pydantic import BaseModel, field_validator
from typing import Optional, List, Any, Dict
from datetime import datetime

# Reusable patterns for input validation
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-]{0,63}$")
_SAFE_CSV_RE = re.compile(r"^[a-zA-Z0-9_\-]+(,[a-zA-Z0-9_\-]+)*$")
_SAFE_TEXT_RE = re.compile(r"^[^<>&;`$|\\]{0,1000}$")
_SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-\.]{0,127}$")


def _validate_safe_id(v: str, field_name: str) -> str:
    v = v.strip()
    if not _SAFE_ID_RE.match(v):
        raise ValueError(f"{field_name} must be alphanumeric with hyphens/underscores (1-64 chars)")
    return v


def _validate_safe_csv(v: Optional[str], field_name: str) -> Optional[str]:
    if v is None:
        return v
    v = v.strip()
    if not v:
        return None
    if not _SAFE_CSV_RE.match(v):
        raise ValueError(f"{field_name} must be comma-separated alphanumeric identifiers")
    return v


def _validate_safe_text(v: Optional[str], field_name: str) -> Optional[str]:
    if v is None:
        return v
    if len(v) > 1000:
        raise ValueError(f"{field_name} must be 1000 characters or fewer")
    if not _SAFE_TEXT_RE.match(v):
        raise ValueError(f"{field_name} contains disallowed characters")
    return v


# ── Jobs ──────────────────────────────────────────────────────────────

class JobOut(BaseModel):
    id: int
    job_type: str
    character_id: Optional[str] = None
    status: str
    command: str
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    log_path: Optional[str] = None
    output_path: Optional[str] = None
    review_status: str = "pending"
    exit_code: Optional[int] = None

    model_config = {"from_attributes": True}


# ── Reviews ───────────────────────────────────────────────────────────

class ReviewCreate(BaseModel):
    job_id: int
    reviewer: str = "operator"
    verdict: str  # promote | keep_testing | reject | blocked
    notes: Optional[str] = None
    summary: Optional[str] = None

    @field_validator("verdict")
    @classmethod
    def validate_verdict(cls, v):
        allowed = {"promote", "keep_testing", "reject", "blocked"}
        if v not in allowed:
            raise ValueError(f"verdict must be one of: {', '.join(sorted(allowed))}")
        return v


class ReviewOut(BaseModel):
    id: int
    job_id: int
    reviewer: str
    verdict: str
    notes: Optional[str] = None
    summary: Optional[str] = None
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


# ── Characters ────────────────────────────────────────────────────────

class CharacterCreate(BaseModel):
    char_id: str
    description: Optional[str] = None
    trigger_token: Optional[str] = None

    @field_validator("char_id")
    @classmethod
    def validate_char_id(cls, v):
        return _validate_safe_id(v, "char_id")

    @field_validator("description")
    @classmethod
    def validate_description(cls, v):
        return _validate_safe_text(v, "description")

    @field_validator("trigger_token")
    @classmethod
    def validate_trigger_token(cls, v):
        if v is not None and not re.match(r"^[a-zA-Z0-9_\-\s]{0,64}$", v):
            raise ValueError("trigger_token must be alphanumeric with underscores/hyphens (max 64 chars)")
        return v


class CharacterUpdate(BaseModel):
    description: Optional[str] = None
    checkpoint: Optional[str] = None
    trigger_token: Optional[str] = None

    @field_validator("description")
    @classmethod
    def validate_description(cls, v):
        return _validate_safe_text(v, "description")

    @field_validator("checkpoint")
    @classmethod
    def validate_checkpoint(cls, v):
        if v is not None and not _SAFE_FILENAME_RE.match(v):
            raise ValueError("checkpoint must be a valid filename")
        return v


# ── Stage run requests ────────────────────────────────────────────────

class Stage1RunRequest(BaseModel):
    character_id: str
    count: int = 0
    shortlist_count: int = 0
    backend: str = ""
    mode: str = ""
    checkpoint: str = ""
    seed: int = 0
    mini: bool = False
    with_preview: bool = False

    @field_validator("character_id")
    @classmethod
    def validate_character_id(cls, v):
        return _validate_safe_id(v, "character_id")

    @field_validator("backend")
    @classmethod
    def validate_backend(cls, v):
        if v and not re.match(r"^[a-zA-Z0-9_]{0,64}$", v):
            raise ValueError("backend must be alphanumeric with underscores")
        return v

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v):
        if v:
            allowed = {"single", "diversity_first", "description_first", "hybrid"}
            if v not in allowed:
                raise ValueError(f"mode must be one of: {', '.join(sorted(allowed))}")
        return v

    @field_validator("checkpoint")
    @classmethod
    def validate_checkpoint(cls, v):
        if v and not _SAFE_FILENAME_RE.match(v):
            raise ValueError("checkpoint must be a valid filename")
        return v


class Stage2RunRequest(BaseModel):
    character_id: str

    @field_validator("character_id")
    @classmethod
    def validate_character_id(cls, v):
        return _validate_safe_id(v, "character_id")


class Stage2CompareRequest(BaseModel):
    character_id: str
    backends: Optional[str] = None  # comma-separated
    angles: Optional[str] = None    # comma-separated

    @field_validator("character_id")
    @classmethod
    def validate_character_id(cls, v):
        return _validate_safe_id(v, "character_id")

    @field_validator("backends")
    @classmethod
    def validate_backends(cls, v):
        return _validate_safe_csv(v, "backends")

    @field_validator("angles")
    @classmethod
    def validate_angles(cls, v):
        return _validate_safe_csv(v, "angles")


class Stage3RunRequest(BaseModel):
    character_id: str
    mini: bool = False
    max_samples: Optional[int] = None
    profiles: Optional[str] = None
    preset: Optional[str] = None
    checkpoint: Optional[str] = None

    @field_validator("character_id")
    @classmethod
    def validate_character_id(cls, v):
        return _validate_safe_id(v, "character_id")

    @field_validator("profiles")
    @classmethod
    def validate_profiles(cls, v):
        return _validate_safe_csv(v, "profiles")

    @field_validator("preset")
    @classmethod
    def validate_preset(cls, v):
        if v and not re.match(r"^[a-zA-Z0-9_]{0,64}$", v):
            raise ValueError("preset must be alphanumeric with underscores")
        return v

    @field_validator("checkpoint")
    @classmethod
    def validate_checkpoint(cls, v):
        if v and not _SAFE_FILENAME_RE.match(v):
            raise ValueError("checkpoint must be a valid filename")
        return v

    @field_validator("max_samples")
    @classmethod
    def validate_max_samples(cls, v):
        if v is not None and (v < 1 or v > 10000):
            raise ValueError("max_samples must be between 1 and 10000")
        return v


class Stage3ScoreRequest(BaseModel):
    character_id: str

    @field_validator("character_id")
    @classmethod
    def validate_character_id(cls, v):
        return _validate_safe_id(v, "character_id")


class Stage3ExportRequest(BaseModel):
    character_id: str

    @field_validator("character_id")
    @classmethod
    def validate_character_id(cls, v):
        return _validate_safe_id(v, "character_id")


# ── System ────────────────────────────────────────────────────────────

class SystemStatus(BaseModel):
    comfyui_reachable: bool
    runtime_root_exists: bool
    characters_dir_exists: bool
    character_count: int
    active_jobs: int
