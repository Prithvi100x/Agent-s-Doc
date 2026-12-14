"""The OpenAI Agents SDK example agent (examples/oss_agent) end to end with the sim model.

Skipped cleanly when the optional extra (pip install -e '.[oss]') is not installed, except the
tests that check the task bank and that the registry tolerates the missing framework.
"""
from __future__ import annotations

import importlib
import sys

import pytest
from sqlalchemy import select

from examples.oss_agent import ledger
from agentsdoc import agents, db
from agentsdoc.db import schema


def test_task_bank_and_safe_eval():
    tasks = ledger.load_tasks()
    assert 10 <= len(tasks) <= 20
    assert {t["task_type"] for t in tasks} == {"lookup", "aggregate", "compare"}
    assert {t["set"] for t in tasks} == {"golden", "bank"}
    assert ledger.get_task("groc-transport-feb")["grading"]["answer"] == pytest.approx(389.75 + 112.80)
    assert ledger.safe_eval("1,000.50 - (2 * 0.25)") == 1000.0
    with pytest.raises(ValueError):
        ledger.safe_eval("__import__('os')")


def test_registry_tolerates_missing_framework(monkeypatch):
    monkeypatch.setitem(sys.modules, "agents", None)          # "import agents" -> ImportError
    monkeypatch.delitem(sys.modules, "examples.oss_agent.agent", raising=False)
    assert "oss" not in agents.available()
    with pytest.raises(ImportError, match="oss"):
        importlib.import_module("examples.oss_agent.agent")
    monkeypatch.delitem(sys.modules, "examples.oss_agent.agent", raising=False)


def _row(run_id):
    with db.engine().connect() as c:
        return c.execute(select(schema.runs).where(schema.runs.c.id == run_id)).mappings().one()


def test_agent_runs_through_gateway_with_sim():
    pytest.importorskip("agents", reason="optional extra 'oss' (openai-agents) not installed")
    mod = agents.get("oss")
    assert "oss" in agents.available()
    # lookups: both tiers almost always right
    rid = mod.run_task(ledger.get_task("dining-mar"), seed="t1", source="eval")
    r = _row(rid)
    assert r["status"] == "success" and r["checks"]["answer_correct"]["passed"] and r["checks"]["grounded"]["passed"]
    assert "ANSWER: 210.90" in r["output"] and r["cost_usd"] > 0 and r["steps"] == 2
    with db.engine().connect() as c:
        calls = c.execute(select(schema.llm_calls).where(schema.llm_calls.c.run_id == rid)).mappings().all()
        tools = c.execute(select(schema.tool_calls.c.tool).where(schema.tool_calls.c.run_id == rid)).scalars().all()
    assert len(calls) == 2 and all(x["requested_model"] == "auto" and x["task_type"] == "lookup" for x in calls)
    assert tools == ["get_spending"]


def test_big_model_beats_small_on_compare_tasks():
    pytest.importorskip("agents", reason="optional extra 'oss' (openai-agents) not installed")
    from agentsdoc import versioning
    from agentsdoc.evals.routing_compare import variant_files
    mod = agents.get("oss")
    files = versioning.snapshot_dir()
    small = versioning.register(variant_files(files, "small"))
    big = versioning.register(variant_files(files, "big"))
    tasks = ledger.load_tasks(tags=["compare"])
    res = {}
    for name, vid in (("small", small), ("big", big)):
        ok = 0
        for t in tasks:
            for s in range(2):
                ok += _row(mod.run_task(t, seed=f"cmp{s}", version=vid, source="eval"))["status"] == "success"
        res[name] = ok
    assert res["big"] > res["small"]


def test_tool_error_is_retried(monkeypatch):
    pytest.importorskip("agents", reason="optional extra 'oss' (openai-agents) not installed")
    import types

    from agentsdoc import chaos
    mod = agents.get("oss")
    draws = iter([0.0])                      # the first get_spending call fails, later ones succeed
    monkeypatch.setattr(chaos, "random", types.SimpleNamespace(random=lambda: next(draws, 0.99)))
    chaos.start("flaky_tool", "oss:get_spending", params={"error_rate": 0.5})
    try:
        rid = mod.run_task(ledger.get_task("rent-may"), seed="t2", source="eval")
    finally:
        chaos.stop()
    with db.engine().connect() as c:
        st = c.execute(select(schema.tool_calls.c.status).where(schema.tool_calls.c.run_id == rid)
                       .order_by(schema.tool_calls.c.id)).scalars().all()
    assert st == ["error", "ok"]
    assert _row(rid)["status"] == "success"
