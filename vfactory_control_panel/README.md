# vFactory Control Panel

Operator panel for `vfactory_runtime_core`.

An orchestration + inspection layer on top of the runtime CLI.
Does NOT modify, replace, or duplicate the runtime core pipeline.

## Quick Start

**Terminal 1 — Backend (FastAPI, port 7860):**
```bash
cd vfactory_control_panel
bash start_backend.sh
```

**Terminal 2 — Frontend (Next.js, port 3000):**
```bash
cd vfactory_control_panel
bash start_frontend.sh
```

Open http://localhost:3000

## Architecture

```
vfactory_control_panel/
  backend/
    app/
      main.py             FastAPI app + lifespan
      config.py           Settings (reads .env)
      db.py               SQLite init + session
      models.py           SQLAlchemy ORM (jobs, reviews, presets)
      schemas.py          Pydantic request/response schemas
      api/                Route handlers by domain
        system.py         /api/system/*
        characters.py     /api/characters/*
        jobs.py           /api/jobs/*
        stage1.py         /api/stage1/*
        stage2.py         /api/stage2/*
        stage3.py         /api/stage3/*
        reviews.py        /api/reviews/*
      services/           Business logic
        system_service.py   reads runtime state
        character_service.py reads/patches character.yaml
        job_service.py      creates + tracks subprocess jobs
        review_service.py   stores human verdicts
      jobs/
        runner.py         Thread-based subprocess job runner
  frontend/
    app/                  Next.js app router pages
    components/           UI components (sidebar, badges, etc.)
    lib/                  API client + shared types
```

## Backend Config (.env)

```
RUNTIME_ROOT=/path/to/vfactory_v0.2.1_release_clean
DB_PATH=/path/to/vfactory_control_panel/panel.db
PANEL_LOGS_DIR=/path/to/vfactory_control_panel/logs
COMFYUI_HOST=127.0.0.1
COMFYUI_PORT=8188
```

Edit `backend/.env` before starting.

## How Jobs Work

1. Operator fills form in UI, clicks "Run"
2. Frontend POSTs to backend API (e.g. `POST /api/stage1/run`)
3. Backend creates a Job row in SQLite with status `queued`
4. Backend launches `vfactory <command>` as a subprocess in a background thread
5. stdout/stderr → log file at `logs/job_<id>.log`
6. On start: status → `running`, pid recorded
7. On finish: status → `finished` or `failed`
8. Operator views logs via `GET /api/jobs/<id>/logs`

The actual CLI commands are the real `vfactory` entrypoints.
No pipeline logic is duplicated in the panel.

## Pages

| Page | Path | Purpose |
|------|------|---------|
| Dashboard | / | System status, recent jobs, quick actions |
| Characters | /characters | List all characters |
| Character detail | /characters/[id] | Edit config, view artifact counts, launch stages |
| Stage 1 | /stage1 | Discovery run controls + job history |
| Stage 2 | /stage2 | Identity pack + backend compare |
| Stage 3 | /stage3 | Dataset expansion + score + export |
| Jobs | /jobs | Full job table + live log viewer |
| Review | /review | Human verdict form + review history |

## API Docs

Backend auto-generates Swagger UI at http://localhost:7860/docs
