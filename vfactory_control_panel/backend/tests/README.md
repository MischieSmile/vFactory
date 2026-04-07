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

## Database migrations (Alembic)

Schema changes are managed by Alembic. The configuration lives in
`backend/alembic.ini` and `backend/migrations/`. Run all alembic
commands from the `backend/` directory.

### Apply pending migrations to the live panel database

    .venv/bin/python -m alembic upgrade head

This applies every revision in `migrations/versions/` against the
database at `settings.db_path` (the panel's normal `panel.db`).

### Check current revision

    .venv/bin/python -m alembic current

### Inspect history

    .venv/bin/python -m alembic history --verbose

### Generate a new migration after changing models

    .venv/bin/python -m alembic revision --autogenerate -m "describe the change"

Always read the generated file before applying it — autogenerate is a
helpful starting point, not a final answer.

### Pointing alembic at a different database

`migrations/env.py` honours the `ALEMBIC_DB_URL` environment variable.
This is how the **initial** migration was generated against an empty
SQLite file:

    TMP=$(mktemp -u /tmp/alembic_init_XXXXXX.db)
    ALEMBIC_DB_URL="sqlite:///$TMP" .venv/bin/python -m alembic revision \
        --autogenerate -m "initial schema"
    rm -f "$TMP"

When `ALEMBIC_DB_URL` is unset, alembic uses `settings.db_path` from
`app.config`.

### Important caveats

- The existing `panel.db` was **not** created via alembic — it was
  built from `Base.metadata.create_all` in `db.py:init_db`. Before
  running `alembic upgrade head` for the first time on an existing
  database, you must `alembic stamp head` to mark it as already at the
  initial revision (otherwise alembic will try to re-create the
  tables and fail).
- SQLite has limited `ALTER TABLE` support; `env.py` enables
  `render_as_batch=True` so column drops/renames go through alembic's
  batch operations workaround. Most schema changes should "just work"
  but always test against a copy of `panel.db` first.
