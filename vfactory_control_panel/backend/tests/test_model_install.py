"""Tests for model_install_service and POST /api/runtime/models/install.

Covers the Models page overhaul design spec:
vfactory_control_panel/docs/superpowers/specs/2026-04-07-models-page-overhaul-design.md

Organization:
  - Service-level tests (tests 1-12): no DB, no FastAPI, mocked httpx
  - Endpoint-level tests (tests 13-18): TestClient + live_db fixture

All service tests stub httpx via unittest.mock so there is no real
network traffic. Endpoint tests stub model_service.get_model_status
and job_runner.launch so no real subprocess is spawned.
"""
from __future__ import annotations


# ── Service-level tests ──────────────────────────────────────────────


def test_exception_hierarchy():
    """Every install exception must inherit from ModelInstallError."""
    from app.services.model_install_service import (
        ModelInstallError,
        InvalidPath,
        InvalidUrl,
        DownloadFailed,
        AlreadyInstalled,
    )

    assert issubclass(InvalidPath, ModelInstallError)
    assert issubclass(InvalidUrl, ModelInstallError)
    assert issubclass(DownloadFailed, ModelInstallError)
    assert issubclass(AlreadyInstalled, ModelInstallError)


# ── _resolve_dest (tests 1-4) ────────────────────────────────────────


def test_resolve_dest_rejects_absolute_path(monkeypatch, tmp_path):
    """Absolute rel_path must raise InvalidPath."""
    from app.services import model_install_service as svc
    from app.services.model_install_service import InvalidPath

    monkeypatch.setattr(svc, "_models_root", lambda: tmp_path)
    try:
        svc._resolve_dest("/etc/passwd")
    except InvalidPath as exc:
        assert "relative" in str(exc).lower() or "absolute" in str(exc).lower()
    else:
        raise AssertionError("expected InvalidPath for absolute path")


def test_resolve_dest_rejects_traversal(monkeypatch, tmp_path):
    """rel_path containing '..' must raise InvalidPath when it escapes models_root."""
    from app.services import model_install_service as svc
    from app.services.model_install_service import InvalidPath

    monkeypatch.setattr(svc, "_models_root", lambda: tmp_path)
    try:
        svc._resolve_dest("../../etc/passwd")
    except InvalidPath as exc:
        assert "escape" in str(exc).lower() or "outside" in str(exc).lower()
    else:
        raise AssertionError("expected InvalidPath for traversal")


def test_resolve_dest_rejects_empty(monkeypatch, tmp_path):
    """Empty or whitespace-only rel_path must raise InvalidPath."""
    from app.services import model_install_service as svc
    from app.services.model_install_service import InvalidPath

    monkeypatch.setattr(svc, "_models_root", lambda: tmp_path)
    for empty_value in ("", "   ", "\t"):
        try:
            svc._resolve_dest(empty_value)
        except InvalidPath:
            pass
        else:
            raise AssertionError(f"expected InvalidPath for empty value {empty_value!r}")


def test_resolve_dest_happy(monkeypatch, tmp_path):
    """A normal relative path resolves to an absolute path under models_root."""
    from app.services import model_install_service as svc

    monkeypatch.setattr(svc, "_models_root", lambda: tmp_path)
    dest = svc._resolve_dest("checkpoints/foo.safetensors")
    assert dest.is_absolute()
    # dest must be a descendant of tmp_path
    dest.relative_to(tmp_path)  # raises ValueError if not a child
    assert dest.name == "foo.safetensors"
    assert dest.parent.name == "checkpoints"
