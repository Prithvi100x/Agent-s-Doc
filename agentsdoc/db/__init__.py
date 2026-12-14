"""Database access: one shared SQLAlchemy engine."""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

from agentsdoc.config import settings
from agentsdoc.db import schema
from agentsdoc.db.schema import metadata  # noqa: F401

_engine: Engine | None = None
_engine_url: str | None = None
_lock = threading.Lock()


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


def engine() -> Engine:
    global _engine, _engine_url
    url = settings().db_url
    if _engine is not None and _engine_url == url:
        return _engine
    with _lock:
        return _make_engine(url)


def _make_engine(url: str) -> Engine:
    global _engine, _engine_url
    if _engine is None or _engine_url != url:
        kwargs = {"future": True, "pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        eng = create_engine(url, **kwargs)
        if url.startswith("sqlite"):
            @event.listens_for(eng, "connect")
            def _pragma(dbapi_conn, _):  # pragma: no cover - trivial
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA busy_timeout=30000")
                cur.close()
        # Publish the engine only after the tables exist, so other threads never see a half-ready DB.
        init_db(eng)
        _engine, _engine_url = eng, url
    return _engine


def init_db(eng: Engine | None = None) -> None:
    eng = eng or engine()
    if eng.url.drivername.startswith("sqlite") and eng.url.database:
        from pathlib import Path
        Path(eng.url.database).parent.mkdir(parents=True, exist_ok=True)
    import time

    from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError
    for attempt in range(5):
        try:
            schema.metadata.create_all(eng)
            return
        except (IntegrityError, OperationalError, ProgrammingError):
            # Another process created the tables at the same moment; try again.
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


def reset_engine() -> None:
    global _engine, _engine_url
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _engine_url = None


def as_utc(dt: datetime | None) -> datetime | None:
    """SQLite drops tzinfo; normalise to aware UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt
