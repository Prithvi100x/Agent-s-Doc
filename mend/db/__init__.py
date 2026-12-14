"""Database access: one shared SQLAlchemy engine."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

from mend.config import settings
from mend.db import schema
from mend.db.schema import metadata  # noqa: F401

_engine: Engine | None = None
_engine_url: str | None = None


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


def engine() -> Engine:
    global _engine, _engine_url
    url = settings().db_url
    if _engine is None or _engine_url != url:
        kwargs = {"future": True, "pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        _engine = create_engine(url, **kwargs)
        _engine_url = url
        if url.startswith("sqlite"):
            @event.listens_for(_engine, "connect")
            def _pragma(dbapi_conn, _):  # pragma: no cover - trivial
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA busy_timeout=30000")
                cur.close()
        init_db(_engine)
    return _engine


def init_db(eng: Engine | None = None) -> None:
    eng = eng or engine()
    if eng.url.drivername.startswith("sqlite") and eng.url.database:
        from pathlib import Path
        Path(eng.url.database).parent.mkdir(parents=True, exist_ok=True)
    schema.metadata.create_all(eng)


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
