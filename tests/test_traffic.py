"""Synthetic traffic generator: task mix, run tagging, loop mode, CLI."""
from __future__ import annotations

import random
import types

from sqlalchemy import select
from typer.testing import CliRunner

from agentsdoc import agents as registry
from agentsdoc import db, traffic
from agentsdoc.db import schema


def test_pick_is_seeded_and_respects_exclusions():
    pool = traffic.task_pool(["fixit"], exclude_sets=["golden"])
    assert pool and all(t["set"] != "golden" for t in pool["fixit"])
    a = traffic.pick(pool, 10, random.Random(5))
    b = traffic.pick(pool, 10, random.Random(5))
    assert [t["id"] for _, t in a] == [t["id"] for _, t in b]
    assert traffic.pick({}, 3, random.Random(1)) == []


def test_broken_agent_is_skipped(monkeypatch):
    broken = types.SimpleNamespace(load_tasks=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    real_get = registry.get
    monkeypatch.setattr(registry, "get", lambda name: broken if name == "broken" else real_get(name))
    pool = traffic.task_pool(["broken", "fixit"])
    assert list(pool) == ["fixit"]


def test_traffic_run_records_traffic_runs():
    seen = []
    s = traffic.run_traffic(n=6, agents=["fixit"], concurrency=2, seed=11,
                            on_run=lambda agent, task, rid: seen.append(rid))
    assert s.runs == 6 and len(s.run_ids) == 6 and not s.crashed
    assert sorted(seen) == sorted(s.run_ids)
    with db.engine().connect() as c:
        rows = c.execute(select(schema.runs).where(schema.runs.c.id.in_(s.run_ids))).mappings().all()
    assert len(rows) == 6
    assert all(r["source"] == "traffic" and r["agent"] == "fixit" for r in rows)
    assert all(r["status"] in ("success", "failed") for r in rows)
    assert sum(s.statuses.values()) == 6 and 0 <= s.pass_rate <= 1
    assert s.cost_usd > 0
    text = s.text()
    assert "synthetic traffic" in text and "sim" in text and "pass rate" in text


def test_loop_mode_runs_batches_and_sleeps():
    sleeps = []
    out = traffic.run_loop(n=1, interval_s=5, max_batches=2, seed=3, agents=["fixit"], concurrency=1,
                           sleep=sleeps.append)
    assert len(out) == 2 and [s.seed for s in out] == [3, 4]
    assert len(sleeps) == 1 and 0 <= sleeps[0] <= 5


def test_cli_traffic_run():
    from agentsdoc.cli.main import app
    res = CliRunner().invoke(app, ["traffic", "run", "--n", "2", "--agents", "fixit", "--seed", "1",
                                   "--concurrency", "1"])
    assert res.exit_code == 0, res.output
    assert "2 runs" in res.output and "source=traffic" in res.output
