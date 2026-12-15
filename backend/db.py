"""SQLAlchemy database configuration and session management."""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "water_intelligence.db"


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None
_configured_url: str | None = None


def resolve_database_url() -> str:
    """Resolve the active database URL from environment or default local SQLite path."""
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def _attach_sqlite_pragmas(engine: Engine) -> None:
    """Ensure SQLite enforces foreign key constraints and WAL-friendly behavior."""
    if not str(engine.url).startswith("sqlite"):
        return

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def configure_database(database_url: str | None = None) -> Engine:
    """Initialize or reconfigure the SQLAlchemy engine and session factory."""
    global _engine, _session_factory, _configured_url

    target_url = database_url or resolve_database_url()
    if _engine is not None and _configured_url == target_url:
        return _engine

    if _engine is not None:
        _engine.dispose()

    connect_args = {"check_same_thread": False} if target_url.startswith("sqlite") else {}
    _engine = create_engine(target_url, connect_args=connect_args, future=True)
    _attach_sqlite_pragmas(_engine)
    _session_factory = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    _configured_url = target_url
    return _engine


def get_engine() -> Engine:
    """Return the active engine, configuring it lazily if needed."""
    target_url = resolve_database_url()
    if _engine is None or _configured_url != target_url:
        return configure_database(target_url)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the active session factory."""
    get_engine()
    assert _session_factory is not None
    return _session_factory


def init_db() -> None:
    """Create all database tables if they do not exist."""
    import backend.models  # noqa: F401

    engine = get_engine()
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()
