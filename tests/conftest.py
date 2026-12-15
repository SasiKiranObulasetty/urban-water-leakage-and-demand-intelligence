"""Pytest configuration with isolated temporary SQLite database per test."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJ_DIR = Path(__file__).resolve().parent.parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from backend.app import app  # noqa: E402
from backend.db import configure_database  # noqa: E402


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a FastAPI TestClient backed by an isolated temporary SQLite database."""
    test_db = tmp_path / "test_water_intel.db"
    db_url = f"sqlite:///{test_db.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    configure_database(db_url)

    with TestClient(app) as test_client:
        yield test_client
