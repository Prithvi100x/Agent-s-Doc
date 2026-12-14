"""Versioned config.

All prompts, routing rules and guardrails live as text files under config/.
A "version" is a hash of those files plus the code commit, so any result can be
traced to exactly what produced it.

Source of truth:
* The config folder on disk is the deployed config. When it changes, it becomes
  the live version for every agent (that is a normal deploy).
* A canary release serves a candidate version (stored in the DB) to a slice of runs.
* When a release is promoted, its files are written back to disk so git records them.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from agentsdoc import db
from agentsdoc.config import repo_root, settings
from agentsdoc.db import schema

TEXT_SUFFIXES = {".md", ".yaml", ".yml", ".json", ".txt"}


@lru_cache(maxsize=1)
def code_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=repo_root(),
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def snapshot_dir(path: Path | None = None) -> dict[str, str]:
    path = Path(path or settings().config_dir)
    files: dict[str, str] = {}
    if not path.exists():
        return files
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.suffix in TEXT_SUFFIXES:
            files[p.relative_to(path).as_posix()] = p.read_text()
    return files


def version_id(files: dict[str, str]) -> str:
    h = hashlib.sha1()
    h.update(json.dumps(files, sort_keys=True).encode())
    # Code commit is recorded on the version row, not hashed, so a doc-only commit does not
    # fork every running canary. Code changes ship through pull requests instead.
    return h.hexdigest()[:12]


def register(files: dict[str, str], parent: str | None = None, note: str | None = None) -> str:
    vid = version_id(files)
    from sqlalchemy.exc import IntegrityError
    with db.engine().connect() as c:
        exists = c.execute(select(schema.config_versions.c.id).where(schema.config_versions.c.id == vid)).first()
    if not exists:
        try:
            with db.engine().begin() as c:
                c.execute(schema.config_versions.insert().values(
                    id=vid, parent_id=parent, files=files, code_commit=code_commit(), note=note,
                    created_at=db.now()))
        except IntegrityError:
            pass  # registered concurrently by another thread or process
    return vid


@lru_cache(maxsize=256)
def _load(vid: str, db_url: str) -> str:
    with db.engine().connect() as c:
        row = c.execute(select(schema.config_versions.c.files).where(schema.config_versions.c.id == vid)).first()
    if row is None:
        raise KeyError(f"unknown config version {vid}")
    return json.dumps(row[0])


def load_files(vid: str) -> dict[str, str]:
    return json.loads(_load(vid, settings().db_url))


def get_text(vid: str, path: str, default: str | None = None) -> str:
    files = load_files(vid)
    if path not in files:
        if default is not None:
            return default
        raise KeyError(f"{path} not in config version {vid}")
    return files[path]


def get_yaml(vid: str, path: str) -> Any:
    files = load_files(vid)
    return yaml.safe_load(files.get(path, "")) or {}


def apply_changes(files: dict[str, str], changes: dict[str, str | None]) -> dict[str, str]:
    out = dict(files)
    for k, v in changes.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    return out


def _kv_get(c, key: str):
    row = c.execute(select(schema.settings_kv.c.value).where(schema.settings_kv.c.key == key)).first()
    return row[0] if row else None


def _kv_set(c, key: str, value) -> None:
    n = c.execute(schema.settings_kv.update().where(schema.settings_kv.c.key == key).values(value=value)).rowcount
    if not n:
        c.execute(schema.settings_kv.insert().values(key=key, value=value))


def sync_disk() -> str:
    """Register the on-disk config; if it changed since last time, make it live for all agents."""
    files = snapshot_dir()
    vid = register(files, note="disk")
    with db.engine().begin() as c:
        last = _kv_get(c, "disk_version")
        if last != vid:
            _kv_set(c, "disk_version", vid)
            c.execute(schema.active_versions.delete())
    return vid


def active_version(agent: str) -> str:
    disk = sync_disk()
    with db.engine().connect() as c:
        row = c.execute(select(schema.active_versions.c.version).where(schema.active_versions.c.agent == agent)).first()
    return row[0] if row else disk


def set_active(agent: str, vid: str, write_to_disk: bool = True) -> None:
    with db.engine().begin() as c:
        c.execute(schema.active_versions.delete().where(schema.active_versions.c.agent == agent))
        c.execute(schema.active_versions.insert().values(agent=agent, version=vid, updated_at=db.now()))
    if write_to_disk:
        cfg = settings().config_dir
        files = load_files(vid)
        disk = snapshot_dir(cfg)
        for rel, text in files.items():
            if disk.get(rel) != text:
                p = cfg / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)
        # Writing to disk changes the disk version; record it as already seen so other
        # agents' active versions are not reset.
        new_disk = register(snapshot_dir(cfg), note="disk")
        with db.engine().begin() as c:
            _kv_set(c, "disk_version", new_disk)
