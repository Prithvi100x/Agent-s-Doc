"""Apply deploy/postgres/roles.sql: the restricted agentsdoc_investigator Postgres role.

    from agentsdoc.investigator import roles
    url = roles.apply(password="...")     # returns the URL for AGENTSDOC_INVESTIGATOR_DB_URL

Runs as the table owner (the main AGENTSDOC_DB_URL), after Agent's Doc has created its tables.
Postgres only: SQLite has no roles; there the investigator shares the main connection and
privilege separation is limited to what the investigator code path can do.
"""
from __future__ import annotations

import os
import secrets

from sqlalchemy.engine import make_url

from agentsdoc import db
from agentsdoc.config import repo_root

ROLE = "agentsdoc_investigator"


class RolesError(RuntimeError):
    pass


def sql_path():
    return repo_root() / "deploy" / "postgres" / "roles.sql"


def _literal(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def render(password: str) -> str:
    text = sql_path().read_text()
    if ":investigator_password" not in text:
        raise RolesError("roles.sql has no :investigator_password placeholder")
    return text.replace(":investigator_password", _literal(password))


def apply(password: str | None = None) -> str:
    eng = db.engine()
    if not eng.url.drivername.startswith("postgresql"):
        raise RolesError("database roles need Postgres (AGENTSDOC_DB_URL is not a postgresql:// URL)")
    password = password or os.environ.get("AGENTSDOC_INVESTIGATOR_DB_PASSWORD") or secrets.token_urlsafe(18)
    script = render(password)
    with eng.begin() as c:
        c.exec_driver_sql(script)
    url = make_url(str(eng.url.render_as_string(hide_password=False))).set(username=ROLE, password=password)
    return url.render_as_string(hide_password=False)
