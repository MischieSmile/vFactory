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


# ── _validate_url (tests 5-7) ────────────────────────────────────────


def test_validate_url_rejects_http():
    """Plain http:// is rejected (would leak credentials / MITM risk)."""
    from app.services.model_install_service import _validate_url, InvalidUrl

    try:
        _validate_url("http://evil.example.com/foo.safetensors")
    except InvalidUrl as exc:
        assert "https" in str(exc).lower()
    else:
        raise AssertionError("expected InvalidUrl for http://")


def test_validate_url_rejects_file_scheme():
    """file:// is rejected (would expose arbitrary local files)."""
    from app.services.model_install_service import _validate_url, InvalidUrl

    for bad in ("file:///etc/passwd", "javascript:alert(1)", "data:text/plain,x", ""):
        try:
            _validate_url(bad)
        except InvalidUrl:
            pass
        else:
            raise AssertionError(f"expected InvalidUrl for {bad!r}")


def test_validate_url_accepts_https():
    """A normal https:// HuggingFace URL passes without error."""
    from app.services.model_install_service import _validate_url

    _validate_url("https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/main/RealVisXL_V5.0_fp16.safetensors")


# ── _build_headers (tests 11-12 per spec) ────────────────────────────


def test_download_attaches_hf_token_when_env_set(monkeypatch):
    """HF_TOKEN env var, when set, becomes an Authorization: Bearer header."""
    from app.services.model_install_service import _build_headers

    monkeypatch.setenv("HF_TOKEN", "hf_test_abc123")
    headers = _build_headers()
    assert headers.get("Authorization") == "Bearer hf_test_abc123"


def test_download_omits_auth_header_when_env_unset(monkeypatch):
    """With HF_TOKEN unset, the headers dict has no Authorization key."""
    from app.services.model_install_service import _build_headers

    monkeypatch.delenv("HF_TOKEN", raising=False)
    headers = _build_headers()
    assert "Authorization" not in headers


# ── download_one happy path (test 8) ─────────────────────────────────


def test_download_writes_to_part_then_renames(monkeypatch, tmp_path):
    """download_one streams to a .part file, then atomically renames to dest.

    Verified by mocking httpx.stream to yield a fixed byte payload.
    """
    from unittest.mock import patch, MagicMock
    from app.services import model_install_service as svc

    monkeypatch.setattr(svc, "_models_root", lambda: tmp_path)
    payload = b"FAKE-SAFETENSORS-CONTENT-" + b"X" * 1024

    # Mock httpx.stream to return a context manager that yields our payload.
    mock_response = MagicMock()
    mock_response.headers = {"Content-Length": str(len(payload))}
    mock_response.raise_for_status = MagicMock()
    mock_response.iter_bytes = MagicMock(return_value=iter([payload]))

    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_response)
    mock_ctx.__exit__ = MagicMock(return_value=False)

    with patch("httpx.stream", return_value=mock_ctx):
        dest = svc.download_one(
            "checkpoints/fake.safetensors",
            "https://huggingface.co/fake/resolve/main/fake.safetensors",
        )

    # After successful download:
    assert dest.exists(), "destination file should exist"
    assert dest.read_bytes() == payload, "destination content should match payload"
    # .part file must be cleaned up
    part_file = dest.with_suffix(dest.suffix + ".part")
    assert not part_file.exists(), ".part scratch file should be cleaned up"


# ── download_one failure cleanup (test 9) ────────────────────────────


def test_download_cleans_up_on_failure(monkeypatch, tmp_path):
    """If httpx.stream raises mid-download, .part is deleted and dest never created."""
    from unittest.mock import patch, MagicMock
    import httpx
    from app.services import model_install_service as svc
    from app.services.model_install_service import DownloadFailed

    monkeypatch.setattr(svc, "_models_root", lambda: tmp_path)

    # Mock httpx.stream's context manager to raise on __enter__.
    def raise_on_enter(*args, **kwargs):
        raise httpx.ConnectError("simulated network failure")

    with patch("httpx.stream", side_effect=raise_on_enter):
        try:
            svc.download_one(
                "checkpoints/fake.safetensors",
                "https://huggingface.co/fake/resolve/main/fake.safetensors",
            )
        except DownloadFailed as exc:
            assert "network" in str(exc).lower() or "simulated" in str(exc).lower()
        else:
            raise AssertionError("expected DownloadFailed")

    dest = tmp_path / "checkpoints" / "fake.safetensors"
    part = dest.with_suffix(dest.suffix + ".part")
    assert not dest.exists(), "destination file must not exist after failed download"
    assert not part.exists(), ".part scratch file must be cleaned up"


# ── Content-Length cross-check (test 10) ─────────────────────────────


def test_download_rejects_content_length_mismatch(monkeypatch, tmp_path):
    """If the streamed body is shorter than Content-Length, DownloadFailed is raised."""
    from unittest.mock import patch, MagicMock
    from app.services import model_install_service as svc
    from app.services.model_install_service import DownloadFailed

    monkeypatch.setattr(svc, "_models_root", lambda: tmp_path)
    truncated_payload = b"TRUNCATED" * 10  # 90 bytes

    mock_response = MagicMock()
    # Claim 1 MB in Content-Length but only yield 90 bytes.
    mock_response.headers = {"Content-Length": str(1024 * 1024)}
    mock_response.raise_for_status = MagicMock()
    mock_response.iter_bytes = MagicMock(return_value=iter([truncated_payload]))

    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_response)
    mock_ctx.__exit__ = MagicMock(return_value=False)

    with patch("httpx.stream", return_value=mock_ctx):
        try:
            svc.download_one(
                "checkpoints/truncated.safetensors",
                "https://huggingface.co/fake/resolve/main/truncated.safetensors",
            )
        except DownloadFailed as exc:
            msg = str(exc).lower()
            assert "content-length" in msg or "bytes" in msg
        else:
            raise AssertionError("expected DownloadFailed for truncated download")

    dest = tmp_path / "checkpoints" / "truncated.safetensors"
    part = dest.with_suffix(dest.suffix + ".part")
    assert not dest.exists()
    assert not part.exists(), ".part should be cleaned up even on mismatch"


# ── Endpoint tests — shared fixture ──────────────────────────────────

import pytest
from fastapi.testclient import TestClient


# Constants used across endpoint tests — the shape is the subset of
# ModelEntry fields that the endpoint actually reads from get_model_status.
def _fake_status(entries: list[dict]) -> dict:
    return {
        "models_dir": "/tmp/fake_models",
        "models_dir_exists": True,
        "total": len(entries),
        "installed": sum(1 for e in entries if e["installed"]),
        "missing": sum(1 for e in entries if not e["installed"]),
        "entries": entries,
    }


def _fake_entry(
    rel_path: str,
    *,
    installed: bool = False,
    source_url: str = "https://huggingface.co/fake/resolve/main/fake.safetensors",
    priority: str = "required_stage1",
    name: str = None,
    category: str = "checkpoint",
) -> dict:
    return {
        "name": name or rel_path.split("/")[-1],
        "category": category,
        "rel_path": rel_path,
        "installed": installed,
        "size_mb": None,
        "roles": [],
        "tags": [],
        "source_url": source_url,
        "note": "",
        "priority": priority,
    }


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Module-scoped TestClient backed by isolated tmp dirs.

    Mirrors the pattern in test_auth.py — the FastAPI `app` is a
    module-level singleton, so we build one TestClient for the whole
    module and per-test monkeypatches of model_service.get_model_status
    / job_runner.launch / etc. still work because those lookups happen
    at request time.
    """
    from app import db as app_db
    from app.config import settings

    tmp = tmp_path_factory.mktemp("model_install_test")
    chars_dir = tmp / "characters"
    chars_dir.mkdir()
    logs_dir = tmp / "logs"
    logs_dir.mkdir()
    db_file = tmp / "panel.db"

    mp = pytest.MonkeyPatch()
    mp.setattr(settings, "db_path", str(db_file))
    mp.setattr(settings, "characters_dir", str(chars_dir))
    mp.setattr(settings, "panel_logs_dir", str(logs_dir))
    mp.setattr(app_db, "engine", None)
    mp.setattr(app_db, "SessionLocal", None)

    from app.main import app

    with TestClient(app) as c:
        yield c

    mp.undo()


# ── Endpoint validation tests (13-16) ────────────────────────────────


def test_install_endpoint_404_on_unknown_rel_path(client, monkeypatch):
    """POST with a rel_path not in the configured model list → 404."""
    from app.services import model_service
    monkeypatch.setattr(model_service, "get_model_status", lambda: _fake_status([]))

    r = client.post("/api/runtime/models/install", json={"rel_path": "checkpoints/does-not-exist.safetensors"})

    assert r.status_code == 404, f"expected 404, got {r.status_code}: {r.text}"
    assert "not in the configured" in r.json()["detail"].lower() or "not found" in r.json()["detail"].lower()


def test_install_endpoint_409_when_already_installed(client, monkeypatch):
    """POST when the entry is already marked installed → 409."""
    from app.services import model_service
    monkeypatch.setattr(
        model_service,
        "get_model_status",
        lambda: _fake_status([_fake_entry("checkpoints/already.safetensors", installed=True)]),
    )

    r = client.post("/api/runtime/models/install", json={"rel_path": "checkpoints/already.safetensors"})

    assert r.status_code == 409, f"expected 409, got {r.status_code}: {r.text}"
    assert "already installed" in r.json()["detail"].lower()


def test_install_endpoint_400_when_no_source_url(client, monkeypatch):
    """POST when the entry has no source_url → 400."""
    from app.services import model_service
    monkeypatch.setattr(
        model_service,
        "get_model_status",
        lambda: _fake_status([_fake_entry("checkpoints/no-url.safetensors", source_url="")]),
    )

    r = client.post("/api/runtime/models/install", json={"rel_path": "checkpoints/no-url.safetensors"})

    assert r.status_code == 400, f"expected 400, got {r.status_code}: {r.text}"
    assert "source_url" in r.json()["detail"].lower()


def test_install_endpoint_400_when_research_priority(client, monkeypatch):
    """POST for a research-priority entry (e.g. StyleGAN3) → 400."""
    from app.services import model_service
    monkeypatch.setattr(
        model_service,
        "get_model_status",
        lambda: _fake_status([_fake_entry("stylegan3/weights.pkl", priority="research")]),
    )

    r = client.post("/api/runtime/models/install", json={"rel_path": "stylegan3/weights.pkl"})

    assert r.status_code == 400, f"expected 400, got {r.status_code}: {r.text}"
    assert "research" in r.json()["detail"].lower() or "stylegan" in r.json()["detail"].lower()


# ── Endpoint concurrency guard (test 17) ─────────────────────────────


def test_install_endpoint_409_when_another_install_running(client, monkeypatch):
    """With a running install_models job in the DB → 409 on new install request."""
    import datetime
    from app.services import model_service
    from app import db as app_db
    from app.models import Job

    monkeypatch.setattr(
        model_service,
        "get_model_status",
        lambda: _fake_status([_fake_entry("checkpoints/new.safetensors")]),
    )

    # Insert an in-flight install_models job row so the guard fires.
    session = app_db.get_session()
    try:
        session.add(Job(
            job_type="install_models",
            character_id=None,
            status="running",
            command="bash install/install_models.sh",
            started_at=datetime.datetime.now(datetime.UTC),
        ))
        session.commit()
    finally:
        session.close()

    # Request + assert wrapped so cleanup ALWAYS runs, even on assertion failure.
    try:
        r = client.post("/api/runtime/models/install", json={"rel_path": "checkpoints/new.safetensors"})

        assert r.status_code == 409, f"expected 409, got {r.status_code}: {r.text}"
        detail = r.json()["detail"].lower()
        assert "already running" in detail or "another install" in detail
    finally:
        # Cleanup so the next test in the module-scoped session starts clean.
        session = app_db.get_session()
        try:
            session.query(Job).filter(Job.job_type == "install_models").delete()
            session.commit()
        finally:
            session.close()


# ── Endpoint happy path (test 18) ────────────────────────────────────


def test_install_endpoint_happy_path_creates_job_row(client, monkeypatch):
    """POST with a valid, missing, non-research entry → 200 + new Job row.

    Uses a fake launch() so no real subprocess is spawned. Verifies the
    response shape AND the DB row that the endpoint created.
    """
    from app.services import model_service
    from app.jobs.runner import job_runner
    from app import db as app_db
    from app.models import Job

    monkeypatch.setattr(
        model_service,
        "get_model_status",
        lambda: _fake_status([_fake_entry(
            "checkpoints/happy.safetensors",
            source_url="https://huggingface.co/fake/resolve/main/happy.safetensors",
        )]),
    )

    # Prevent a real subprocess from starting.
    launched: list = []
    def fake_launch(**kwargs):
        launched.append(kwargs)
    monkeypatch.setattr(job_runner, "launch", fake_launch)

    r = client.post("/api/runtime/models/install", json={"rel_path": "checkpoints/happy.safetensors"})

    # Capture job_id outside the try so the finally can use it
    body = r.json()
    job_id = body.get("job_id")  # may be None if request failed

    try:
        assert r.status_code == 200, f"expected 200, got {r.status_code}: {r.text}"
        assert "job_id" in body
        assert "status" in body
        assert body["status"] in {"queued", "running"}

        # Runner.launch should have been called exactly once with the right args.
        assert len(launched) == 1
        call = launched[0]
        assert call["job_id"] == job_id
        cmd = call["command"]
        assert any("model_install_service" in part for part in cmd), f"command should invoke the service module: {cmd}"
        assert "--rel-path" in cmd
        assert "checkpoints/happy.safetensors" in cmd
        assert "--source-url" in cmd
        assert "https://huggingface.co/fake/resolve/main/happy.safetensors" in cmd

        # DB row should exist in the DB with job_type="install_single_model".
        session = app_db.get_session()
        try:
            row = session.query(Job).filter(Job.id == job_id).first()
            assert row is not None
            assert row.job_type == "install_single_model"
            assert row.status in {"queued", "running"}
        finally:
            session.close()
    finally:
        # Cleanup — runs even on assertion failure
        if job_id is not None:
            session = app_db.get_session()
            try:
                session.query(Job).filter(Job.id == job_id).delete()
                session.commit()
            finally:
                session.close()
