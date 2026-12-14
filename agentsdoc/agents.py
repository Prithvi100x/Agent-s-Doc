"""Registry of agents the platform can run for evals, traffic, replay and canaries.

Each agent module exposes:
    load_tasks() -> list[dict]            # the agent's task bank
    run_task(task: dict, **run_kwargs) -> str   # runs one task inside agentsdoc.run(...), returns run_id

A task dict looks like:
    {"id": "fixit/off-by-one-001", "agent": "fixit", "task_type": "bugfix",
     "input": {...}, "checks": ["tests_pass", ...], "rubric": None,
     "set": "golden", "hint": None, "tags": [...]}

run_kwargs are passed to agentsdoc.run: version, source, seed, arm, run_id.
"""
from __future__ import annotations

import importlib
from types import ModuleType

AGENTS: dict[str, str] = {
    "fixit": "examples.fixit.agent",
    "helpdesk": "examples.helpdesk.agent",
    "oss": "examples.oss_agent.agent",
}


def get(name: str) -> ModuleType:
    if name not in AGENTS:
        raise KeyError(f"unknown agent {name!r}; known: {sorted(AGENTS)}")
    return importlib.import_module(AGENTS[name])


def available() -> list[str]:
    out = []
    for name in AGENTS:
        try:
            get(name)
            out.append(name)
        except ImportError:
            pass
    return out
