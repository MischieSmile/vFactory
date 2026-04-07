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
