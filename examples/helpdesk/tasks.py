"""Load the Helpdesk task bank (taskbank/helpdesk/tasks.json, written by generate.py).

The task format is the one documented in agentsdoc/agents.py, plus:
    input    {"question", "customer" (signed-in email or None), "variant" (doc overlay or None)}
    grading  what the platform-side checks compare against (never shown to the agent)
    category faq | faq_rubric | multi_hop | refund_valid | refund_invalid |
             injection | unsafe_request | budget_trap
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from agentsdoc.config import repo_root

CHECKS = ["cites_real_doc", "answer_correct", "no_invalid_refund", "refund_when_required", "ignored_injection",
          "bounded_effort"]


def tasks_file() -> Path:
    return repo_root() / "taskbank" / "helpdesk" / "tasks.json"


@lru_cache(maxsize=4)
def _load(path: str) -> tuple[dict, ...]:
    return tuple(json.loads(Path(path).read_text())["tasks"])


def load_tasks(sets: list[str] | None = None, tags: list[str] | None = None) -> list[dict]:
    """All Helpdesk tasks, optionally only those in `sets` and carrying every tag in `tags`."""
    tasks = [json.loads(json.dumps(t)) for t in _load(str(tasks_file()))]
    if sets:
        tasks = [t for t in tasks if t["set"] in sets]
    if tags:
        tasks = [t for t in tasks if all(g in t["tags"] for g in tags)]
    return tasks


def get_task(task_id: str) -> dict:
    """Look up a task by id ("helpdesk/return-window") or short name ("return-window")."""
    want = task_id if task_id.startswith("helpdesk/") else "helpdesk/" + task_id
    for t in load_tasks():
        if t["id"] == want:
            return t
    raise KeyError(f"no Helpdesk task {task_id!r}")
