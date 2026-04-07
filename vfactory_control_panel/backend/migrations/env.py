"""Alembic environment for the vFactory Control Panel.

Wires alembic into the app's SQLAlchemy Base and reads the database URL
from app.config.settings (or the ALEMBIC_DB_URL env var when set, which
is useful for generating a fresh "initial schema" migration against an
empty database).
"""
import os
import sys
from logging.config import fileConfig
from pathlib import Path

from sqlalchemy import engine_from_config, pool

from alembic import context

# Make the `app` package importable regardless of where alembic is invoked from.
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import settings  # noqa: E402  (sys.path tweak above)
from app.models import Base  # noqa: E402

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Resolve the database URL from (in priority order):
#   1. ALEMBIC_DB_URL env var — used to point alembic at an alternate DB,
#      e.g. an empty file when generating the initial migration.
#   2. settings.db_path — the panel's normal SQLite database path.
_db_url = os.environ.get("ALEMBIC_DB_URL") or f"sqlite:///{settings.db_path}"
config.set_main_option("sqlalchemy.url", _db_url)

# Target metadata for autogenerate. Pulls every model registered on Base.
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL without a live connection)."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        # render_as_batch=True is required for SQLite to support most ALTER ops
        # via alembic's batch operations workaround.
        render_as_batch=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode against a live connection."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
