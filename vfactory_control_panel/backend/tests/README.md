# Backend tests

Minimal pytest suite covering the three correctness fixes shipped together:

| File | Fix it covers |
|---|---|
| `test_characters.py` | `fix: cascade-delete orphan job/review rows on character delete` |
| `test_job_service.py` | `fix: preserve early log output with truncation marker` |
| `test_character_service.py` | `fix: atomic YAML writes in character_service` |

These tests are intentionally narrow — they only exercise the three
fixes above. They are **not** a general regression suite.

## Running

From the `backend/` directory, with the venv active or via its python:

```bash
.venv/bin/python -m pytest tests/ -v
```

Or, if pytest is on your `PATH`:

```bash
pytest tests/ -v
```

## Fixtures

`conftest.py` provides two shared fixtures:

- **`db_session`** — fresh in-memory SQLite session per test, with the
  full SQLAlchemy schema applied. Discarded automatically at teardown.
- **`tmp_chars_dir`** — temporary directory wired into
  `settings.characters_dir` via `monkeypatch`, so tests that touch
  `character_service` or the characters API never read or mutate the
  real runtime characters folder.

`conftest.py` also injects `backend/` onto `sys.path` so the `app`
package imports work regardless of the directory pytest was launched
from.

## Adding more tests

When fixing additional bugs, add a focused test alongside the existing
ones rather than expanding these into a full integration suite. Keep
each test self-contained — fixtures should isolate state, not share
it.
