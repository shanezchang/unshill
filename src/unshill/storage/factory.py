"""Backend-agnostic storage factory supporting PostgreSQL DSNs and SQLite WAL files."""

from __future__ import annotations

import os
import pathlib

from .base import StoreProtocol
from .postgres import PostgresStore
from .sqlite import SQLiteStore

DEFAULT_SQLITE_PATH = "data/unshill.db"


def resolve_database_target(explicit: str | pathlib.Path | None = None) -> str:
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    env_url = os.environ.get("UNSHILL_DATABASE_URL", "").strip()
    if env_url:
        return env_url
    return DEFAULT_SQLITE_PATH


def open_store(target: str | pathlib.Path | None = None) -> StoreProtocol:
    resolved = resolve_database_target(target)
    if resolved.startswith(("postgresql://", "postgres://")):
        return PostgresStore(resolved)
    return SQLiteStore(resolved)
