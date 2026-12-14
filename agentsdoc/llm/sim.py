"""The "sim" model: a deterministic test double for an LLM.

It is NOT a language model. It lets the whole platform (agents, router, evals, the
self-healing loop, canaries) run in CI and in tests with no GPU and no API key, with
behaviour that is repeatable and that reacts to prompts and tools the way the demo
scenarios need. Each demo agent registers a policy that plays that agent's model.

Tiers model capability: "small" makes more mistakes than "big". Every random choice
comes from a seeded RNG, so the same run seed gives the same behaviour.

On a real machine, aliases resolve to Ollama or hosted models instead; sim is only
the last entry of each fallback chain (or the only one when AGENTSDOC_BACKEND=sim).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

SKILL = {"small": 0.55, "big": 0.92, "judge": 0.9, "investigator": 0.9}

_policies: dict[str, Callable[["SimContext"], dict]] = {}
_loaded = False


@dataclass
class SimContext:
    tier: str
    agent: str
    task_type: str
    messages: list[dict]
    tools: list[dict]
    rng: random.Random
    headers: dict = field(default_factory=dict)
    body: dict = field(default_factory=dict)

    @property
    def skill(self) -> float:
        return SKILL.get(self.tier, 0.7)

    @property
    def system(self) -> str:
        return "\n".join(m.get("content") or "" for m in self.messages if m.get("role") == "system")

    @property
    def last_user(self) -> str:
        for m in reversed(self.messages):
            if m.get("role") == "user":
                return m.get("content") or ""
        return ""

    def tool_results(self) -> list[dict]:
        return [m for m in self.messages if m.get("role") == "tool"]

    def assistant_tool_calls(self) -> list[dict]:
        out = []
        for m in self.messages:
            if m.get("role") == "assistant":
                out.extend(m.get("tool_calls") or [])
        return out

    def turn(self) -> int:
        return sum(1 for m in self.messages if m.get("role") == "assistant")


def policy(name: str):
    """Register a sim policy for an agent name or a tier ("judge", "investigator")."""
    def deco(fn):
        _policies[name] = fn
        return fn
    return deco


_load_lock = threading.Lock()


def _load_policies() -> None:
    global _loaded
    if _loaded:
        return
    # Concurrent first calls (eval threads) must wait until every policy is registered;
    # otherwise they would get the generic policy.
    with _load_lock:
        if _loaded:
            return
        try:
            from agentsdoc.llm import load_models_config
            mods = load_models_config().get("sim_policies") or []
        except Exception:
            mods = []
        for m in mods:
            try:
                importlib.import_module(m)
            except ImportError:
                pass
        _loaded = True


def tool_call(name: str, args: dict) -> dict:
    return {"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _seed(headers: dict, body: dict, tier: str) -> int:
    base = headers.get("x-agentsdoc-seed") or headers.get("x-agentsdoc-run-id") or ""
    msgs = body.get("messages") or []
    last = json.dumps(msgs[-1:], sort_keys=True)
    # Strip timings and temp paths (e.g. pytest's "in 0.03s") so behaviour is reproducible.
    last = re.sub(r"\d+\.\d+s\b", "", last)
    last = re.sub(r"/tmp[^\s\"']*", "", last)
    h = hashlib.sha256(f"{base}|{tier}|{len(msgs)}|{last}".encode())
    return int(h.hexdigest()[:16], 16)


def complete(tier: str, body: dict, headers: dict) -> dict:
    _load_policies()
    headers = {k.lower(): v for k, v in (headers or {}).items()}
    agent = headers.get("x-agentsdoc-agent", "")
    ctx = SimContext(
        tier=tier, agent=agent, task_type=headers.get("x-agentsdoc-task-type", ""),
        messages=body.get("messages") or [], tools=body.get("tools") or [],
        rng=random.Random(_seed(headers, body, tier)), headers=headers, body=body,
    )
    fn = _policies.get(tier) if tier in ("judge", "investigator") else None
    fn = fn or _policies.get(agent) or _generic
    out = fn(ctx)
    msg = {"role": "assistant", "content": out.get("content")}
    if out.get("tool_calls"):
        msg["tool_calls"] = out["tool_calls"]
    delay = float(os.environ.get("AGENTSDOC_SIM_DELAY", "0"))
    if delay:
        time.sleep(delay * (1.5 if tier == "big" else 1.0))
    return {
        "id": "sim-" + uuid.uuid4().hex[:12],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": f"sim/{tier}",
        "choices": [{"index": 0, "message": msg,
                     "finish_reason": "tool_calls" if out.get("tool_calls") else "stop"}],
    }


def _generic(ctx: SimContext) -> dict:
    return {"content": f"[sim/{ctx.tier}] I read your message ({len(ctx.last_user)} chars)."}
