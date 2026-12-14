"""Settings for Agent's Doc, read from environment variables (and an optional .env file).

Everything has a default that works on a laptop with `agentsdoc up` running.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    # Tests set AGENTSDOC_NO_DOTENV=1 so a developer's .env (investigator role URL, API keys,
    # gateway URL) never leaks into them.
    if os.environ.get("AGENTSDOC_NO_DOTENV") or not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def repo_root() -> Path:
    env = os.environ.get("AGENTSDOC_HOME")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve().parent.parent
    return here


@dataclass
class Settings:
    db_url: str = "postgresql+psycopg://agentsdoc:agentsdoc@localhost:5432/agentsdoc"
    # "embedded" runs the gateway in-process (no server needed); otherwise a URL like http://localhost:8787
    gateway_url: str = "embedded"
    otlp_endpoint: str = "http://localhost:4318"
    tracing: bool = True
    config_dir: Path = field(default_factory=lambda: repo_root() / "config")
    # Default backend for model aliases: "ollama" on a real machine, "sim" for tests/CI without a model.
    backend: str = "ollama"
    ollama_url: str = "http://localhost:11434/v1"

    @classmethod
    def load(cls) -> "Settings":
        _load_dotenv(Path.cwd() / ".env")
        _load_dotenv(repo_root() / ".env")
        s = cls()
        s.db_url = os.environ.get("AGENTSDOC_DB_URL", s.db_url)
        s.gateway_url = os.environ.get("AGENTSDOC_GATEWAY_URL", s.gateway_url)
        s.otlp_endpoint = os.environ.get("AGENTSDOC_OTLP_ENDPOINT", s.otlp_endpoint)
        s.tracing = os.environ.get("AGENTSDOC_TRACING", "1") not in ("0", "false", "no")
        if os.environ.get("AGENTSDOC_CONFIG_DIR"):
            s.config_dir = Path(os.environ["AGENTSDOC_CONFIG_DIR"]).resolve()
        s.backend = os.environ.get("AGENTSDOC_BACKEND", s.backend)
        s.ollama_url = os.environ.get("OLLAMA_URL", s.ollama_url)
        return s


_settings: Settings | None = None


def settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.load()
    return _settings


def reset_settings() -> None:
    """Used by tests after changing environment variables."""
    global _settings
    _settings = None
