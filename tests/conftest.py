"""Test setup: SQLite database, sim model, embedded gateway, a private copy of config/."""
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def agentsdoc_env(tmp_path, monkeypatch):
    cfg = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg)
    monkeypatch.setenv("AGENTSDOC_NO_DOTENV", "1")      # ignore the developer's .env
    for k in ("AGENTSDOC_INVESTIGATOR_DB_URL", "AGENTSDOC_GATE_DB_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AGENTSDOC_DB_URL", f"sqlite:///{tmp_path / 'agentsdoc.db'}")
    monkeypatch.setenv("AGENTSDOC_BACKEND", "sim")
    monkeypatch.setenv("AGENTSDOC_GATEWAY_URL", "embedded")
    monkeypatch.setenv("AGENTSDOC_TRACING", "0")
    monkeypatch.setenv("AGENTSDOC_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("AGENTSDOC_SIM_DELAY", "0")
    from agentsdoc import chaos, db, versioning
    from agentsdoc.config import reset_settings
    reset_settings()
    db.reset_engine()
    versioning._load.cache_clear()
    chaos.invalidate()
    yield tmp_path
    db.reset_engine()
    reset_settings()
