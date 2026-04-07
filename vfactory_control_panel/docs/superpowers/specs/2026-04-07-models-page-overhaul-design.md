# Models Page Overhaul — Design Spec

**Date:** 2026-04-07
**Status:** Approved for implementation
**Author:** Session brainstorm with Claude Opus 4.6 (1M context)

## Summary

Transform the current read-only "Model Manager" page (`frontend/app/models/page.tsx`) into the single, actionable location for installing ML weights in the vFactory control panel. The overhaul adds:

- A flat, sortable, filterable table replacing the current category-stacked layout
- A primary **"Install all missing"** bulk button that fires the existing `install_models.sh` script
- A conditional **"Install StyleGAN3"** bulk button that fires `install_stylegan3.sh` when research-priority entries are missing
- **Per-row install buttons** on non-research rows, backed by a new `POST /api/runtime/models/install` endpoint that downloads a single file via HTTPS directly
- **Inline progress** via the existing `<LogViewer>` component (same pattern as the Operations page)
- **Live status refresh** during active installs so checkmarks flip red → green as files land
- Removal of `install-models` and `install-stylegan3` from the Operations page action list, establishing a clean division: Operations = infrastructure, Models = ML weights

No schema changes. No new migrations. No new frontend components under `components/ui/`. One new backend service module, one new backend test file.

## Background

### Current state

`frontend/app/models/page.tsx` (192 lines) is a read-only dashboard:
- Fetches `GET /api/runtime/models/status` once on mount
- Renders 4 stat cards (models dir / total / installed / missing)
- Renders 6 category sections (Checkpoints, VAE, InstantID, InsightFace, StyleGAN, Flux ×3) each with its own table
- Offers a refresh button but no install actions

Installing models is currently done from `/operations` via a whitelisted action (`install-models`). The same endpoint can also run `install-stylegan3`. This scatters ML-weight installation across two pages with mismatched visibility (the operations page doesn't show which specific models are missing, and the models page doesn't expose how to install them).

### Existing backend machinery being reused

1. `GET /api/runtime/models/status` — `backend/app/api/runtime.py:50`, returns a `ModelStatus` containing a full list of configured `ModelEntry` items with `installed`, `source_url`, `priority`, `rel_path`, `category`, `tags`, `size_mb`, and `note` fields.
2. `POST /api/operations/actions/install-models` — fires `install/install_models.sh` as a tracked job. Script is idempotent (checks file existence, skips already-installed items).
3. `POST /api/operations/actions/install-stylegan3` — fires `install/install_stylegan3.sh` as a tracked job.
4. `job_runner` (ThreadPoolExecutor, `max_workers=1` default) with timeout enforcement and the `_on_finished` cancellation race fix from the earlier runner PR.
5. `<LogViewer>` React component — polls `/api/jobs/{id}/logs` every 2 seconds, already used on Operations, Runtime, and Jobs pages.
6. `GET /api/jobs/active` — returns running/queued jobs plus recently-finished ones; used for page-mount recovery.

### Problem being solved

- **Two places to install the same thing** (operations page and — after this change — models page) causes confusion. The overhaul removes the operations-page entry to establish a single location.
- **All-or-nothing bulk install** makes it tedious to download a single missing model. Running the bulk script for a single missing item still takes seconds of config parsing; a direct per-file endpoint is faster and cleaner.
- **No visibility into progress on the models page** — the user has to navigate to the jobs page or operations page to see an install running. Inline log viewer fixes this.
- **Flat list is easier to scan than 6 stacked tables** when the operator's question is "what do I still need to run the pipeline?"

## Decisions

The design was settled across six clarifying questions during the brainstorming session:

| # | Question | Decision |
|---|---|---|
| Q1 | Scope of "improve" | **Full overhaul** — rework layout + add actions, not just buttons |
| Q2 | Per-row install mechanics | **Hybrid** — bulk button fires existing script; per-row uses new single-model endpoint |
| Q3 | Operations-page coexistence | **Remove** `install-models` and `install-stylegan3` from `_ACTIONS`; models page becomes single location |
| Q4 | Progress UX | **Inline `<LogViewer>`** (same pattern as Operations) + 5 s background refresh of models status during active job |
| Q5 | Layout | **Flat sortable table + filter pills** (`All · Required · Optional · Research · Missing only · Installed only`), default filter = **Missing only** |
| Q6 | Concurrency | **Soft-disable all install buttons** while any install job is active + **409 guard** in the new per-model endpoint (leave existing Operations bulk flow alone) |

Implementation approach: **Approach 3** — split the backend download logic into a new service module (for testability and isolation of security-sensitive code), keep the frontend as a single monolithic page file (matching the existing convention in `operations/page.tsx`, `runtime/page.tsx`, etc.).

## Architecture

Eleven touchpoints total. Five pre-existing pieces are reused as-is; six are new or modified:

### Reused as-is (no changes)
1. **`GET /api/runtime/models/status`** — source of truth for what's configured and what's installed
2. **`install_models.sh`** (558 lines, idempotent bulk installer)
3. **`install_stylegan3.sh`** (separate idempotent installer for the StyleGAN3 research backend)
4. **`<LogViewer>`** React component
5. **`job_runner`** with its existing timeout / concurrency / cancellation behavior

### New or modified
6. **`backend/app/services/model_install_service.py`** — **new file**. Exposes `download_one(rel_path, source_url)` for streaming a single HTTPS resource to a validated destination inside the models directory. Pytest-tested in isolation.
7. **`POST /api/runtime/models/install`** — new endpoint added to `backend/app/api/runtime.py`. Thin wrapper: validate → 409-check → launch job via `create_and_launch_job(job_type="install_single_model", ...)`.
8. **`backend/app/api/operations.py`** — remove two entries from the `_ACTIONS` dict: `install-models` and `install-stylegan3`.
9. **`backend/app/config.py`** — one new setting: `job_timeout_install_single_model: int = 2 * 60 * 60` (2 hours, matches `install_python`).
10. **`frontend/app/models/page.tsx`** — rewritten. Single file, file-local components. Approximately 192 → 500 lines.
11. **`frontend/lib/api.ts`** — one new method: `runtime.installModel(relPath)`.

### Key architectural decisions visible at this level

- **Two bulk buttons, not one.** Primary "Install N missing" fires `install_models.sh`. Secondary conditional "Install StyleGAN3" fires `install_stylegan3.sh` when research entries are missing. Simpler than combining them; mirrors the two shell scripts.
- **Per-row install is non-research only.** StyleGAN3 installation is more than a file download (clones a repo, installs dependencies), so those rows use the bulk button instead. Research rows render a small hint in place of the per-row button.
- **No schema change.** `install_single_model` is a new string value for `Job.job_type` — the convention already used for every other job type.
- **No new frontend components.** All new UI pieces live as file-local helpers in `models/page.tsx`, matching the single-file pattern already used by `operations/page.tsx`, `runtime/page.tsx`, `stage1/page.tsx`, etc.
- **Subprocess, not in-process.** The new service module has a `__main__` block so it runs as `.venv/bin/python -m app.services.model_install_service --rel-path X --source-url Y`. This lets the existing job runner handle logging, timeout, concurrency, and cancellation identically to the shell-script-based jobs. An in-process thread would bypass all of this.

## Files touched

| File | Status | Purpose |
|---|---|---|
| `backend/app/services/model_install_service.py` | **new** | Download logic isolated for testability |
| `backend/app/api/runtime.py` | modified | Add `POST /api/runtime/models/install` (~40 lines) |
| `backend/app/api/operations.py` | modified | Delete two dict entries from `_ACTIONS` |
| `backend/app/config.py` | modified | One new timeout setting |
| `backend/tests/test_model_install.py` | **new** | 18 pytest tests covering service + endpoint |
| `frontend/app/models/page.tsx` | rewritten | ~192 → ~500 lines, single file with file-local components |
| `frontend/lib/api.ts` | modified | Add `runtime.installModel(relPath)` method |
| `frontend/lib/types.ts` | no change | Existing `ModelEntry` / `ModelStatus` / `OpsJob` types sufficient |

**Total: 2 new files, 5 modified.** No migration, no schema change.

## Component structure

### `model_install_service.py` — internal structure

Public surface: one function and four exception classes. That's the whole module.

```python
class ModelInstallError(Exception): ...        # base
class InvalidPath(ModelInstallError): ...      # rel_path escapes, absolute, empty
class InvalidUrl(ModelInstallError): ...       # scheme is not https
class DownloadFailed(ModelInstallError): ...   # HTTP error, network error, disk error
class AlreadyInstalled(ModelInstallError): ... # file already present at dest (treated as success in __main__)

def download_one(rel_path: str, source_url: str) -> Path:
    """Validate, download, atomically place the file. Return absolute dest path."""
```

Private helpers:
- `_models_root() -> Path` — reads `global.yaml` via the same path `model_service.py` already uses. Single source of truth.
- `_resolve_dest(rel_path: str) -> Path` — joins, resolves, verifies result is inside `_models_root()`. Rejects absolute paths, empty strings, and `..` traversal.
- `_validate_url(url: str) -> None` — only allows `https://` scheme.
- `_build_headers() -> dict` — adds `Authorization: Bearer $HF_TOKEN` if env var is set.
- `_stream_to_tmp(url, dest) -> None` — `httpx.stream("GET", follow_redirects=True)` writing to `dest.with_suffix(dest.suffix + ".part")`, then atomic `Path.replace` on success, `unlink(missing_ok=True)` on any exception.

Module-level `__main__` block parses CLI args (`--rel-path`, `--source-url`), calls `download_one`, catches `ModelInstallError` subclasses, prints errors to stderr, exits with appropriate codes (`0` for success or `AlreadyInstalled`, `1` for everything else).

### `api/runtime.py` — endpoint

```python
INSTALL_JOB_TYPES = {"install_models", "install_stylegan3", "install_single_model"}

class ModelInstallRequest(BaseModel):
    rel_path: str

@router.post("/models/install")
def install_model(body: ModelInstallRequest, db: Session = Depends(get_db)):
    # 1. Fetch status, look up entry by rel_path → 404 if not found
    # 2. Reject 409 if already installed
    # 3. Reject 400 if no source_url
    # 4. Reject 400 if priority == "research"
    # 5. Reject 409 if any job with job_type in INSTALL_JOB_TYPES is in {queued, running}
    # 6. Build command: [sys.executable, "-m", "app.services.model_install_service",
    #                    "--rel-path", rel_path, "--source-url", source_url]
    # 7. create_and_launch_job(job_type="install_single_model", ...)
    # 8. Return {job_id, status}
```

### `api/operations.py` — deletion

Two dict entries removed from `_ACTIONS`:
- `"install-models"`
- `"install-stylegan3"`

Everything else stays. The `install_models` / `install_stylegan3` `job_type` strings are still referenced by `INSTALL_JOB_TYPES` in `runtime.py`, so the removal is self-contained.

### `config.py` — new setting

```python
job_timeout_install_single_model: int = 2 * 60 * 60  # 2 h
```

Sits alongside the other `job_timeout_*` entries from the runner PR. Env-overridable as `JOB_TIMEOUT_INSTALL_SINGLE_MODEL=N`.

### `frontend/app/models/page.tsx` — file-local structure

Single file, file-local subcomponents. Mirrors the convention in `operations/page.tsx`.

```
// ── helpers ───────────────────────────
  TagBadge                    (already exists, unchanged)
  priorityBucket(entry)       (maps "required_stage1" etc → "Required" / "Optional" / "Research")
  filterEntries(entries, key) (applies a filter pill key to the full list)
  sortEntries(entries, by)    (applies sort column to the filtered list)

// ── file-local subcomponents ─────────
  <FilterPills>               controlled pill bar: All / Required / Optional / Research / Missing only / Installed only
  <InstallAllButton>          primary bulk — operations.runAction("install-models"); label reads "Install N missing" where N is the currently-filtered missing count
  <StyleGAN3Button>           conditional secondary bulk — operations.runAction("install-stylegan3")
  <ModelRow>                  extended with actions column + per-row install button states
  <ActiveInstallPanel>        wraps LogViewer; mirror of operations-page ActiveJobPanel

// ── page ─────────────────────────────
  <ModelsPage> (default export)
    state:
      status              ModelStatus | null
      activeJobId         number | null
      activeJobType       "install_models" | "install_stylegan3" | "install_single_model" | null
      filter              "all" | "required" | "optional" | "research" | "missing" | "installed"   // default "missing"
      sortBy              "name" | "priority" | "category" | "size"
      perRowInstalling    Set<string>                                                              // rel_paths
      loading             boolean
    effects:
      mount: load status + call api.jobs.active() and find any running INSTALL_JOB_TYPES → set activeJobId
      while activeJobId set: poll api.jobs.get(activeJobId) every 2 s AND api.runtime.modelsStatus() every 5 s
      on job done: clear activeJobId, one final status refresh
    actions:
      handleBulkInstall()               -> api.operations.runAction("install-models"), set activeJobId
      handleStyleGAN3Install()          -> api.operations.runAction("install-stylegan3"), set activeJobId
      handlePerRowInstall(relPath)      -> api.runtime.installModel(relPath), set activeJobId + add to perRowInstalling
```

**One global disabled rule:** `disabled = activeJobId !== null` applied to all install buttons. Ensures "one install at a time" at the UI layer. Disabled buttons show a tooltip: *"Another install is running (job #N)"*.

### `lib/api.ts` addition

```typescript
runtime: {
  // ...existing methods...
  installModel: (relPath: string) =>
    req<{ job_id: number; status: string }>("/api/runtime/models/install", {
      method: "POST",
      body: JSON.stringify({ rel_path: relPath }),
    }),
},
```

One method. No new types needed (uses the generic `{ job_id, status }` inline type).

## Data flow

### Flow A — Bulk install happy path

1. User clicks **"Install 5 missing"**
2. `handleBulkInstall()` → `api.operations.runAction("install-models")` → `POST /api/operations/actions/install-models`
3. Backend validates action, builds `["bash", "install/install_models.sh"]`, `create_and_launch_job(job_type="install_models")`, returns `{job_id: 42, status: "queued"}`
4. Frontend sets `activeJobId=42`, `activeJobType="install_models"`, all install buttons disable, `<ActiveInstallPanel>` renders with `<LogViewer jobId={42}>`
5. Two polling effects start: job status every 2 s, `modelsStatus()` every 5 s
6. Runner picks up the job, streams stdout to `logs/job_42.log`, `<LogViewer>` shows it
7. Script exits 0, `_on_finished` sets `status="finished"`, frontend polling catches it
8. Frontend clears `activeJobId`, runs one final `modelsStatus()` refresh, buttons re-enable, `<ActiveInstallPanel>` stays with "Finished" badge until user closes it

### Flow B — Per-row install happy path

1. User clicks the install icon on row `checkpoints/epicrealism_xl_v8.safetensors`
2. Frontend adds `rel_path` to `perRowInstalling` (row spinner appears), calls `api.runtime.installModel(relPath)` → `POST /api/runtime/models/install`
3. Backend `install_model` handler:
   - Calls `model_service.get_model_status()`, finds entry by `rel_path`
   - Validates (not found → 404, already installed → 409, no `source_url` → 400, `priority=="research"` → 400)
   - 409-checks `INSTALL_JOB_TYPES ∩ {queued, running}`
   - Builds command `[sys.executable, "-m", "app.services.model_install_service", "--rel-path", rel_path, "--source-url", source_url]`
   - `create_and_launch_job(job_type="install_single_model", ...)`, returns `{job_id: 43, status: "queued"}`
4. Frontend sets `activeJobId=43`, `activeJobType="install_single_model"`, same polling setup as Flow A
5. Runner launches the subprocess. Service `__main__`:
   - Parses args
   - Calls `download_one(rel_path, source_url)`
   - `_resolve_dest()` validates and returns absolute dest
   - `_validate_url()` enforces https
   - `_build_headers()` attaches HF token if set
   - `httpx.stream(...)` to `.part` file, periodic progress logs
   - Atomic `Path.replace(dest)` on success
   - Exits 0
6. Runner `_on_finished` sets `status="finished"`, polling catches it, row flips to green, `perRowInstalling.delete(rel_path)`

### Flow C — Concurrent install attempt (UI bypass)

The UI always prevents this via `disabled={activeJobId !== null}`, but the backend enforces it anyway for `curl`/scripted access:

- Second `POST /api/runtime/models/install` while another install is active
- Backend finds a non-empty intersection of `INSTALL_JOB_TYPES` with `{queued, running}` statuses
- Returns **409 Conflict** with `detail: "Another install job is already running (job #42)"`
- Generic `req()` wrapper throws → toast shows the error

The pre-existing `POST /api/operations/actions/install-models` does NOT get a 409 check (Q6 decision — leave Operations-side behavior alone). Two Operations bulk installs would both queue in the runner's executor (`max_workers=1`) and serialize. Safe but suboptimal — accepted trade-off.

### Flow D — Per-row install failure

1. Steps 1–4 identical to Flow B
2. Service `download_one` raises `DownloadFailed` (HTTP error, network drop, Content-Length mismatch, disk error)
3. `__main__` catches, prints error to stderr, `sys.exit(1)`
4. `.part` file cleaned up in service's `except` block — **real dest path is never touched**
5. Runner `_on_finished` sees non-zero exit → `status="failed"`
6. Frontend polling catches `status="failed"`:
   - Clears `activeJobId`
   - Refreshes `modelsStatus()` (row still shows red X, correctly)
   - Removes `rel_path` from `perRowInstalling`
   - Shows toast: *"Install failed for `checkpoints/epicrealism_xl_v8.safetensors` — see job #43 for details."*
   - `<ActiveInstallPanel>` stays with "Failed" badge and the log visible for diagnosis
7. Retry: user clicks install on the same row → flow B from the top

### Flow E — Page-mount recovery during active install

If the user navigates away mid-install and returns:
- `ModelsPage` mount effect calls `api.runtime.modelsStatus()` **and** `api.jobs.active()`
- Filters the active-jobs result for `job_type in INSTALL_JOB_TYPES`
- If found, sets `activeJobId` and `activeJobType` to that job, kicks off the polling effects
- `<LogViewer>` picks up from wherever the log file currently is (it reads the full log each poll, truncated to the last window per the earlier fix)
- Same mechanism Operations page uses for its ActiveJobPanel recovery

## Error handling

### Backend endpoint response codes

| Code | Cause | Response body | UI surfacing |
|---|---|---|---|
| **422** | Pydantic validation (missing/empty `rel_path`) | default shape | Toast: *"Invalid request"* — shouldn't normally happen |
| **404** | `rel_path` not in `get_model_status()` result | `{"detail": "Model 'X' is not in the configured model list"}` | Toast: *"Model not configured"* — only if `global.yaml` was edited mid-session |
| **409** | Target is already installed | `{"detail": "Model 'X' is already installed"}` | UI silently re-fetches status (the file IS installed — green checkmark needs to appear) |
| **400** | Entry has no `source_url` | `{"detail": "Model 'X' has no source_url — install manually"}` | Toast with the same message. Per-row button isn't rendered in this case; only reachable via `curl` |
| **400** | `priority == "research"` | `{"detail": "Research models must be installed via the StyleGAN3 bulk button"}` | UI never hits this — research rows don't render a per-row install button |
| **409** | Another install job already running | `{"detail": "Another install job is already running (job #42)"}` | UI never hits this — buttons are disabled when `activeJobId` is set |
| **500** | Unexpected exception during job creation | FastAPI default | Toast: *"Server error"* |

### Service module exceptions

All inherit from `ModelInstallError` so `__main__` catches them with one clause.

| Exception | Cause | Handling |
|---|---|---|
| `InvalidPath` | rel_path absolute / empty / escapes models_root / symlink out | Service prints → exit 1 → runner `status="failed"` |
| `InvalidUrl` | scheme not `https` / URL parse error | same |
| `AlreadyInstalled` | Dest already present on disk (race) | Service prints info → **exit 0** (treated as success) |
| `DownloadFailed` | `httpx.ConnectError` / `ConnectTimeout` / `ReadTimeout` | Error with full message → exit 1 |
| `DownloadFailed` | HTTP 4xx/5xx (via `response.raise_for_status()`) | `"HTTP 404: Not Found"` → exit 1 |
| `DownloadFailed` | Content-Length mismatch (stream truncated) | `"downloaded N bytes but Content-Length was M"` → exit 1 |
| `DownloadFailed` | `OSError` writing to `.part` (disk full, permission) | `"disk write failed: <exc>"` → exit 1 |

### Critical invariant — destination path is never corrupted

Every failure path in `download_one()` goes through a `finally`/`except` that calls `tmp_path.unlink(missing_ok=True)`. The real destination path is only touched by the atomic `tmp_path.replace(dest)` call, which either succeeds in full or doesn't happen at all. Same pattern established for `character_service._atomic_write_yaml` earlier in the session.

### Notable choices in `_stream_to_tmp`

- **`follow_redirects=True`** — HuggingFace `/resolve/main/...` URLs redirect to CDN. Without this, downloads 302 and abort.
- **`timeout=Timeout(30, read=None)`** — 30 s handshake budget, unlimited read (large checkpoints legitimately take minutes). Runner-level `job_timeout_install_single_model` is the outer safety net.
- **Progress logging every ~16 MB** — enough motion for LogViewer to feel alive, not enough to fill logs.
- **Content-Length cross-check** — catches silently truncated downloads. HF sets this header reliably.

### Subprocess-level errors (inherited)

No new code — the runner already handles:
- **Timeout**: runner writes `status="timeout"` directly, bypasses `_on_finished`. Frontend shows *"Install timed out for <name>"* toast.
- **Cancellation**: `cancel_job()` sets `status="cancelled"`; the `_on_finished` race fix from the cleanup PR preserves it.
- **Unkillable process**: runner's SIGTERM → 10 s grace → SIGKILL → 5 s wait escalation.

### Frontend error wrapping

```typescript
async function handlePerRowInstall(relPath: string) {
  setPerRowInstalling(prev => new Set(prev).add(relPath));
  try {
    const { job_id } = await api.runtime.installModel(relPath);
    setActiveJobId(job_id);
    setActiveJobType("install_single_model");
  } catch (e) {
    toast.error(`Install failed: ${e}`);
    setPerRowInstalling(prev => {
      const next = new Set(prev);
      next.delete(relPath);
      return next;
    });
  }
}
```

The `perRowInstalling` set is cleared on error (immediately) or on job completion (via the status-poll effect when `activeJobId` clears and the row's `installed` flag flips to true).

## Testing

One new test file: `backend/tests/test_model_install.py`.

### Service-level tests (`download_one` + helpers, mocked httpx)

| # | Test | Proves |
|---|---|---|
| 1 | `test_resolve_dest_rejects_absolute_path` | `_resolve_dest("/etc/passwd")` raises `InvalidPath` |
| 2 | `test_resolve_dest_rejects_traversal` | `_resolve_dest("../../etc/passwd")` raises `InvalidPath` |
| 3 | `test_resolve_dest_rejects_empty` | empty / whitespace raises `InvalidPath` |
| 4 | `test_resolve_dest_happy` | `"checkpoints/foo.safetensors"` resolves inside `models_root` |
| 5 | `test_validate_url_rejects_http` | `http://evil.com/x` raises `InvalidUrl` |
| 6 | `test_validate_url_rejects_file_scheme` | `file:///etc/passwd` raises `InvalidUrl` |
| 7 | `test_validate_url_accepts_https` | HF URL passes |
| 8 | `test_download_writes_to_part_then_renames` | mock stream → verify `.part` exists mid-stream, dest after, `.part` gone |
| 9 | `test_download_cleans_up_on_failure` | mock httpx raises mid-stream → `.part` deleted, dest never created |
| 10 | `test_download_rejects_content_length_mismatch` | mock response shorter than header → `DownloadFailed`, `.part` cleaned |
| 11 | `test_download_attaches_hf_token_when_env_set` | set `HF_TOKEN`, inspect headers → contains `Authorization: Bearer ...` |
| 12 | `test_download_omits_auth_header_when_env_unset` | unset `HF_TOKEN` → no auth header |

### Endpoint-level tests (TestClient + `live_db` from conftest)

| # | Test | Proves |
|---|---|---|
| 13 | `test_install_endpoint_404_on_unknown_rel_path` | POST with unknown rel_path → 404 |
| 14 | `test_install_endpoint_409_when_already_installed` | Create file at dest → POST → 409 |
| 15 | `test_install_endpoint_400_when_no_source_url` | Stub entry with empty source_url → POST → 400 |
| 16 | `test_install_endpoint_400_when_research_priority` | POST against stylegan3 entry → 400 |
| 17 | `test_install_endpoint_409_when_another_install_running` | Insert `Job(job_type="install_models", status="running")` → POST → 409 |
| 18 | `test_install_endpoint_happy_path_creates_job_row` | POST → 200 with `job_id` → DB has `install_single_model` row |

### Mocking strategy

- Tests 8–12: patch `httpx.stream` via `unittest.mock.patch` so no real network traffic.
- Tests 13–16 and 18: monkeypatch `model_service.get_model_status` so the test controls which entries "exist". Simpler than fixture config files.
- Test 18: monkeypatch `job_runner.launch` to a no-op recorder, then assert on DB row state and captured call args. Avoids running a real subprocess.

**Total: 18 new tests.** Current suite 20 → 38 after this PR. All fast, no real network, no real subprocess.

### What does NOT get automated coverage

| Thing | Why |
|---|---|
| Frontend rewrite of `models/page.tsx` | No Jest/Vitest in the project; out of scope (Approach 3). Manual checklist below. |
| `install_models.sh` and `install_stylegan3.sh` | Unchanged, already exercised by earlier PRs. |
| `<LogViewer>` component | Unchanged, already used across the app. |
| Runner concurrency, timeout, cancellation | Covered by `test_runner.py` from the runner PR. |
| `install_single_model` timeout value being sensible | Not a test; config tuning. |

### Manual frontend checklist (PR description)

1. Fresh load, all installed → "Missing only" pill empty, bulk button hidden
2. Fresh load, ≥1 missing → bulk button reads "Install N missing", per-row buttons render on non-research rows
3. Research (StyleGAN3) rows show hint instead of per-row button
4. Click bulk → inline `<LogViewer>` appears, all install buttons disable, 5 s status refresh kicks in
5. During bulk install, at least one checkmark flips red → green live
6. Bulk install completes → buttons re-enable, final refresh correct
7. Click per-row install → same live behavior as #4
8. Filter pills: All / Required / Optional / Research / Missing only / Installed only all render expected subsets
9. Sort by name / category / priority / size — all columns work
10. Hard-refresh mid-install → `activeJobId` recovered via `api.jobs.active()`, LogViewer picks up
11. Error path: edit `global.yaml` with bogus source_url → per-row install → `status="failed"`, toast shown, row still red
12. `/operations` no longer lists `install-models` or `install-stylegan3`

### Regression safety

- Existing `test_runner.py` passes unchanged (no runner changes)
- Existing `test_auth.py` passes (new endpoint is under `/api/runtime/*` which already has auth via `include_router(..., dependencies=_auth_required)`)
- Existing pages (`/operations`, `/jobs`, `/runtime`) continue to work — only `_ACTIONS` dict in operations.py shrinks; frontend reads the whitelist from the API so it auto-adjusts
- No `lib/types.ts` changes, no API shape changes beyond the one new method

## Out of scope / deferred

Explicit non-goals for this PR. Each can be added later as a focused follow-up.

| Item | Deferred because |
|---|---|
| Per-file download progress bar (bytes / percentage) | LogViewer shows periodic progress lines; fancy bar is UX polish, separate feature |
| Retry-on-failure with exponential backoff | User retries manually; low-risk to add later |
| Cancel a running per-row install from the row itself | `/jobs` page already has cancel; adding inline is a small future addition |
| Editing `source_url` from the UI | Read-only config, consistent with the rest of runtime configs |
| Resume interrupted download from byte offset (range requests) | State-tracking across restarts, deferred per YAGNI |
| Checksum validation (`source_sha256` in config) | Would need config format change + per-entry hash storage; trusting HF CDN + Content-Length for now |
| Parallel multi-file downloads | All install buttons disable on `activeJobId`, so UI prevents it. `max_workers=1` in runner serializes anyway. |
| Showing last 3 failed install attempts on the models page | `/jobs` page already shows all jobs with statuses |

## Open items / dependencies

- **No blocking dependencies.** The runner PR (timeout + concurrency), the `_on_finished` race fix, and the auth layer are all already shipped.
- **Runs locally only, no HTTPS concerns.** Basic auth over localhost is accepted per the auth session.
- **`HF_TOKEN` env var is opt-in.** If not set, downloads are anonymous. Most HF model URLs work anonymously; gated models will fail with 401, which surfaces as a `DownloadFailed` with the HTTP status in the error message.

## Implementation order suggestion

(For the implementation plan to build on.)

1. Backend first, top-down:
   1. `config.py` — add `job_timeout_install_single_model`
   2. `model_install_service.py` — service module with `__main__` block
   3. `test_model_install.py` — service-level tests (1–12)
   4. `api/runtime.py` — endpoint
   5. `test_model_install.py` — endpoint-level tests (13–18)
   6. `api/operations.py` — delete two `_ACTIONS` entries
   7. Run full test suite, confirm 38/38 passing
2. Frontend second:
   1. `lib/api.ts` — add `installModel` method
   2. `app/models/page.tsx` — rewrite (use `operations/page.tsx` as a reference)
   3. Manual checklist walkthrough

Each step should stand on its own — incremental commits are fine if preferred, but a single PR commit is also acceptable given the tight scope.
