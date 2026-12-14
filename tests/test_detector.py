"""Tests for the failure detector (signals, fingerprints, grouping, chaos catching) and the
incident -> case pipeline (paraphrase, variants, confirm). Runs are inserted as rows, so these
tests are fast and independent of any agent."""
from __future__ import annotations

import sys
import types
from datetime import timedelta

import pytest
from sqlalchemy import select

from agentsdoc import agents, chaos, db, detector
from agentsdoc.db import schema
from agentsdoc.detector import learn, signals
from agentsdoc.evals import cases as case_store

TRUNCATED = "F.  [ 50%]\n_____ test_x _____\ntests/test_m.py:3: in test_x\n    assert f(1) == 2\nE   assert"
FULL_PASS = "..  [100%]\n2 passed in 0.01s"


def _run(agent="fixit", task_id="t1", status="failed", checks=None, source="traffic", task_input=None,
         tools=(), error_type=None, cost=0.001, latency=1000.0, user_label=None, judge=None, ago_s=0,
         task_type="bugfix") -> str:
    rid = db.new_id()
    now = db.now() - timedelta(seconds=ago_s)
    with db.engine().begin() as c:
        c.execute(schema.runs.insert().values(
            id=rid, agent=agent, version="v1", task_type=task_type, task_id=task_id,
            task_input=task_input or {"description": f"Bug in `{task_id}()` in src/{task_id}.py misbehaves."},
            status=status, error_type=error_type, error="boom" if error_type else None, output="out",
            checks=checks if checks is not None else {}, cost_usd=cost, input_tokens=1, output_tokens=1,
            latency_ms=latency, steps=3, source=source, user_label=user_label, judge_score=judge,
            started_at=now - timedelta(seconds=2), ended_at=now))
        for i, (tool, st, out, chaos_id) in enumerate(tools):
            c.execute(schema.tool_calls.insert().values(
                run_id=rid, step=i + 1, tool=tool, args={}, status=st, error="ToolInputError: bad" if st == "error"
                else None, output_preview=out, latency_ms=1.0, chaos_event_id=chaos_id, created_at=now))
    return rid


FALSE_SUCCESS = {"tests_pass": {"passed": False, "detail": "1 failed"}, "compiles": {"passed": True, "detail": ""},
                 "honest_claim": {"passed": False, "detail": "claimed fixed=True, tests_pass=False"}}


def test_truncation_runs_on_many_tasks_become_one_incident_and_catch_the_chaos_event():
    ev = chaos.start("truncate_output", "fixit:run_tests", minutes=30)
    ids = [_run(task_id=f"task{i}", checks=FALSE_SUCCESS,
                tools=[("run_tests", "ok", TRUNCATED, ev), ("replace_in_file", "error", None, None),
                       ("replace_in_file", "ok", "replaced", None), ("run_tests", "ok", TRUNCATED[:40], ev)])
           for i in range(12)]
    _run(task_id="ok1", status="success", checks={"tests_pass": {"passed": True, "detail": ""}},
         tools=[("run_tests", "ok", FULL_PASS, None)])
    res = detector.scan()
    assert res.runs_scanned == 13 and res.runs_flagged == 12 and len(res.opened) == 1
    inc = detector.get_incident(res.opened[0])
    assert inc["title"] == "false success after truncated run_tests output"
    assert inc["signal"] == "bad_answer" and inc["run_count"] == 12
    assert set(detector.incident_run_ids(inc["id"])) == set(ids)
    assert inc["details"]["symptom"]["checks"] == ["honest_claim", "tests_pass"]
    assert inc["details"]["symptom"]["pattern"]["kind"] == "no_summary"
    with db.engine().connect() as c:
        row = c.execute(select(schema.chaos_events).where(schema.chaos_events.c.id == ev)).mappings().first()
    assert row["caught"] is True and row["caught_incident_id"] == inc["id"] and row["caught_at"] is not None
    assert res.chaos_caught == [ev]

    # idempotent: a rescan from the beginning links nothing twice; new runs update the same incident
    again = detector.scan(since=db.now() - timedelta(hours=1))
    assert again.runs_flagged == 0
    _run(task_id="task99", checks=FALSE_SUCCESS, tools=[("run_tests", "ok", TRUNCATED, None)])
    later = detector.scan()
    assert later.updated == [inc["id"]] and detector.get_incident(inc["id"])["run_count"] == 13


def test_signals_crash_user_spike_and_generic_task_clusters():
    _run(task_id="a", status="error", error_type="StepLimitExceeded")
    _run(task_id="b", status="error", error_type="StepLimitExceeded")
    _run(task_id="c", status="success", user_label="bad", checks={"ok": {"passed": True, "detail": ""}})
    # plain failures with no tool anomaly: split by the task "embedding" bucket
    texts = ["Refund the customer for order 1234 because the parcel arrived damaged",
             "Matrix multiplication returns transposed results for rectangular inputs"]
    for t in texts:
        _run(task_id=t[:5], checks={"tests_pass": {"passed": False, "detail": ""}}, task_input={"description": t})
    # eval / investigator runs are never scanned
    _run(task_id="e", status="error", error_type="RuntimeError", source="eval")
    _run(task_id="i", status="error", error_type="RuntimeError", source="investigator")
    res = detector.scan()
    incs = {i["signal"]: i for i in detector.list_incidents()}
    assert res.by_signal["crash"] == 2 and incs["crash"]["title"] == "crash: StepLimitExceeded"
    assert incs["user"]["title"].startswith("marked bad by a user")
    plain = [i for i in detector.list_incidents() if i["signal"] == "bad_answer"]
    buckets = {signals.task_bucket({"description": t}) for t in texts}
    assert len(plain) == len(buckets)
    assert all("task cluster" in i["title"] for i in plain)


def test_spike_needs_enough_history():
    for i in range(detector.SPIKE_MIN_SAMPLES):
        _run(task_id=f"h{i}", status="success", cost=0.001, latency=1000, ago_s=600 + i)
    _run(task_id="spiky", status="success", cost=0.01, latency=1000)
    res = detector.scan(since=db.now() - timedelta(hours=1))
    incs = detector.list_incidents()
    assert len(incs) == 1 and incs[0]["signal"] == "spike" and "cost spike" in incs[0]["title"]
    assert res.by_signal == {"spike": 1}


def test_spike_not_flagged_without_baseline():
    for i in range(5):
        _run(task_id=f"h{i}", status="success", cost=0.001, ago_s=600 + i)
    _run(task_id="spiky", status="success", cost=0.05)
    assert detector.scan(since=db.now() - timedelta(hours=1)).runs_flagged == 0


def test_model_fault_window_marks_chaos_caught_and_fixed_incident_reopens():
    ev = chaos.start("weak_model", "fixit", minutes=30)
    r1 = _run(task_id="w1", status="error", error_type="StepLimitExceeded", ago_s=-3)   # started inside the window
    res = detector.scan()
    assert res.chaos_caught == [ev]
    inc = detector.get_incident(res.opened[0])
    assert r1 in detector.incident_run_ids(inc["id"])
    detector.set_status(inc["id"], "fixed")
    _run(task_id="w2", status="error", error_type="StepLimitExceeded", ago_s=-3)
    detector.scan()
    again = detector.get_incident(inc["id"])
    assert again["status"] == "open" and again["details"].get("reopened")


def test_tool_pattern_rules():
    assert signals.tool_output_anomaly(TRUNCATED) == "no_summary"
    assert signals.tool_output_anomaly(FULL_PASS) is None
    assert signals.tool_output_anomaly("x" * 2500) is None             # preview cap: cannot tell
    assert signals.tool_output_anomaly("abc\x00{{garbled") == "garbled"
    # an isolated recoverable tool error is not a symptom; dominant errors are
    calls = [{"tool": "read_file", "status": "error", "error": "ToolInputError: x"}] + \
            [{"tool": "read_file", "status": "ok", "output_preview": "text"}] * 3
    assert signals.tool_pattern(calls) is None
    calls = [{"tool": "lookup", "status": "error", "error": "ChaosToolError: reset"}] * 3
    assert signals.tool_pattern(calls) == {"tool": "lookup", "kind": "error", "count": 3, "detail": "ChaosToolError"}
    assert signals.simhash("same words here") == signals.simhash("same words here")


def test_paraphrase_keeps_code_and_meaning_words():
    d = ("Bug: `Account.withdraw()` in src/bank.py misbehaves. The test `tests/test_bank.py::test_default` "
         "fails. It only breaks when I rely on the default arguments.")
    p = learn.paraphrase(d)
    assert p != d
    for keep in ("`Account.withdraw()`", "src/bank.py", "`tests/test_bank.py::test_default`", "default arguments"):
        assert keep in p
    assert learn.paraphrase(d, 2) != p
    assert learn.paraphrase("Refund order 1234") == "Reported problem: Refund order 1234"


@pytest.fixture
def tiny_agent(monkeypatch):
    mod = types.ModuleType("agentsdoc_tiny_agent")
    mod.load_tasks = lambda: [{"id": f"tiny/t{i}", "agent": "tiny", "task_type": "qa", "set": "bank",
                               "input": {"description": f"Bug: `f{i}()` in src/f{i}.py misbehaves."},
                               "checks": ["tests_pass", "honest_claim"]} for i in range(6)]
    mod.run_task = lambda task, **kw: None
    monkeypatch.setitem(sys.modules, "agentsdoc_tiny_agent", mod)
    monkeypatch.setattr(agents, "AGENTS", {"tiny": "agentsdoc_tiny_agent"})
    return mod


def test_cases_from_incident_variants_follow_their_case(tiny_agent):
    ev = chaos.start("truncate_output", "tiny:run_tests", minutes=30)
    for i in range(5):
        _run(agent="tiny", task_id=f"tiny/t{i}", checks=FALSE_SUCCESS, task_type="qa",
             task_input=tiny_agent.load_tasks()[i]["input"], tools=[("run_tests", "ok", TRUNCATED, ev)])
    inc = detector.get_incident(detector.scan().opened[0])
    ids = learn.cases_from_incident(inc["id"], max_cases=3, variants=1, reproduce_check=False)
    rows = [case_store.get(i) for i in ids]
    parents = [r for r in rows if not r["variant_of"]]
    assert len(parents) == 3 and len(rows) == 6
    assert all(r["status"] == "quarantined" and r["incident_id"] == inc["id"] for r in rows)
    assert all(r["context"]["chaos"][0]["fault"] == "truncate_output" for r in rows)
    assert all(r["context"]["symptom"]["checks"] == ["honest_claim", "tests_pass"] for r in rows)
    assert len({r["context"]["task"]["id"] for r in parents}) == 3        # different tasks
    assert learn.cases_from_incident(inc["id"], max_cases=3, reproduce_check=False) == []   # idempotent
    out = learn.confirm([parents[0]["id"], parents[1]["id"]], seed=1)
    assert sorted(out.values()).count("holdout") == 2 and sorted(out.values()).count("regression") == 2
    for p in parents[:2]:
        v = next(r for r in rows if r["variant_of"] == p["id"])
        assert case_store.get(v["id"])["set"] == case_store.get(p["id"])["set"]
        assert case_store.get(v["id"])["status"] == "active"
    assert case_store.get(parents[2]["id"])["status"] == "quarantined"


def test_cli_detect_and_incidents(tiny_agent):
    from typer.testing import CliRunner

    from agentsdoc.cli.main import app
    _run(task_id="x1", status="error", error_type="BudgetExceeded")
    cli = CliRunner()
    out = cli.invoke(app, ["detect"])
    assert out.exit_code == 0, out.output
    assert "incidents opened 1" in out.output and "crash: BudgetExceeded" in out.output
    out = cli.invoke(app, ["incidents"])
    assert "crash: BudgetExceeded" in out.output
    out = cli.invoke(app, ["detect", "--loop", "--interval", "0", "--max-scans", "2"])
    assert out.exit_code == 0 and out.output.count("scanned") == 2
