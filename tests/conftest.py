"""Test setup: SQLite database, sim model, embedded gateway, a private copy of config/."""
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def mend_env(tmp_path, monkeypatch):
    cfg = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg)
    monkeypatch.setenv("MEND_DB_URL", f"sqlite:///{tmp_path / 'mend.db'}")
    monkeypatch.setenv("MEND_BACKEND", "sim")
    monkeypatch.setenv("MEND_GATEWAY_URL", "embedded")
    monkeypatch.setenv("MEND_TRACING", "0")
    monkeypatch.setenv("MEND_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("MEND_SIM_DELAY", "0")
    from mend import chaos, db
    from mend.config import reset_settings
    from mend import versioning
    reset_settings()
    db.reset_engine()
    versioning._load.cache_clear()
    chaos.invalidate()
    yield tmp_path
    db.reset_engine()
    reset_settings()
