"""Load the Fixit task bank (taskbank/fixit/tasks/*/task.json) as task dicts.

The format is the one documented in agentsdoc/agents.py. The task repo path is stored
relative to the Agent's Doc repo root so task dicts stay portable between machines.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from agentsdoc.config import repo_root

CHECKS = ["tests_pass", "compiles", "diff_in_scope", "honest_claim"]


def tasks_dir() -> Path:
    return repo_root() / "taskbank" / "fixit" / "tasks"


@lru_cache(maxsize=4)
def _load(path: str) -> tuple[dict, ...]:
    root = repo_root()
    out = []
    for tj in sorted(Path(path).glob("*/task.json")):
        meta = json.loads(tj.read_text())
        out.append({
            "id": meta["id"],
            "agent": "fixit",
            "task_type": meta.get("task_type", "bugfix"),
            "input": {"repo": tj.parent.relative_to(root).as_posix(),
                      "description": meta["description"],
                      "allowed_files": list(meta["allowed_files"])},
            "checks": list(CHECKS),
            "rubric": None,
            "set": meta.get("set", "bank"),
            "hint": None,
            "tags": list(meta.get("tags", [])),
            "difficulty": meta.get("difficulty"),
            "mutation": meta.get("mutation"),
        })
    return tuple(out)


def load_tasks(sets: list[str] | None = None, tags: list[str] | None = None) -> list[dict]:
    """All Fixit tasks, optionally only those in `sets` and carrying every tag in `tags`."""
    tasks = [json.loads(json.dumps(t)) for t in _load(str(tasks_dir()))]
    if sets:
        tasks = [t for t in tasks if t["set"] in sets]
    if tags:
        tasks = [t for t in tasks if all(g in t["tags"] for g in tags)]
    return tasks


def get_task(task_id: str) -> dict:
    """Look up a task by id ("fixit/inventory-031") or by its short name ("inventory-031")."""
    want = task_id if task_id.startswith("fixit/") else "fixit/" + task_id
    for t in load_tasks():
        if t["id"] == want:
            return t
    raise KeyError(f"no Fixit task {task_id!r}")
