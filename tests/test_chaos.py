"""agentsdoc chaos CLI (start/list/stop/schedule/report) and the catch-rate report on synthetic rows."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from agentsdoc import chaos, db
from agentsdoc.db import schema

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "taskbank" / "chaos-plan.yaml"


@pytest.fixture()
def cli():
    from agentsdoc.cli.main import app
    runner = CliRunner()

    def invoke(*args: str):
        res = runner.invoke(app, ["chaos", *args])
        return res
    return invoke


def _events() -> list[dict]:
    with db.engine().connect() as c:
        return [dict(r) for r in c.execute(schema.chaos_events.select()).mappings()]


def test_start_list_stop(cli):
    res = cli("start", "truncate_output", "--target", "fixit:run_tests", "--minutes", "30",
              "--param", "keep_ratio=0.3", "--param", "note=night run")
    assert res.exit_code == 0, res.output
    (ev,) = _events()
    assert ev["fault"] == "truncate_output" and ev["target"] == "fixit:run_tests"
    assert ev["params"] == {"keep_ratio": 0.3, "note": "night run"}
    assert ev["id"] in res.output
    res = cli("start", "weak_model", "--target", "helpdesk", "--minutes", "0", "--param", "alias=small")
    assert res.exit_code == 0 and "until stopped" in res.output
    assert len(chaos.active()) == 2

    res = cli("list")
    assert res.exit_code == 0 and "truncate_output" in res.output and "never" in res.output

    res = cli("stop", ev["id"][:8])
    assert res.exit_code == 0 and "stopped 1" in res.output
    chaos.invalidate()
    assert [e["fault"] for e in chaos.active()] == ["weak_model"]
    assert "truncate_output" not in cli("list").output
    assert "stopped" in cli("list", "--all").output
    res = cli("stop")
    assert "stopped 1" in res.output and cli("list").output.strip() == "no active faults"


def test_start_rejects_bad_input(cli):
    assert cli("start", "no_such_fault", "--target", "fixit:run_tests").exit_code != 0
    assert cli("start", "flaky_tool", "--target", "fixit").exit_code != 0          # tool fault needs a tool
    assert cli("start", "weak_model", "--target", "fixit:run_tests").exit_code != 0  # model fault takes no tool
    assert cli("start", "slow_tool", "--target", "fixit:read_file", "--param", "oops").exit_code != 0
    assert cli("stop", "zzzz").exit_code != 0
    assert _events() == []


def test_param_parsing():
    from agentsdoc.cli.cmd_chaos import parse_params, parse_value
    assert parse_value("3") == 3 and parse_value("0.25") == 0.25 and parse_value("true") is True
    assert parse_value('{"a": 1}') == {"a": 1} and parse_value("hello world") == "hello world"
    assert parse_params(["text=a=b"]) == {"text": "a=b"}
    with pytest.raises(typer.BadParameter):
        parse_params(["=1"])


def test_plan_file_is_valid_and_pick_is_seeded():
    from agentsdoc.cli.cmd_chaos import load_plan, nightly_seed, pick_from_plan
    plan = load_plan(PLAN)
    names = {f["name"] for f in plan["faults"]}
    assert len(names) == len(plan["faults"]) >= 6
    assert {f["target"].split(":")[0] for f in plan["faults"]} >= {"fixit", "helpdesk"}
    picks = [pick_from_plan(plan, s)["name"] for s in range(200)]
    assert picks == [pick_from_plan(plan, s)["name"] for s in range(200)]
    assert len(set(picks)) >= 5
    from datetime import date
    assert nightly_seed(date(2026, 3, 15)) == 202603150 and nightly_seed(date(2026, 3, 15), 1) == 202603151


def test_load_plan_rejects_bad_plans(tmp_path):
    from agentsdoc.cli.cmd_chaos import load_plan
    bad = tmp_path / "p.yaml"
    for body in ("faults: []", "faults: [{name: a, fault: nope, target: fixit:x}]",
                 "faults: [{name: a, fault: flaky_tool}]"):
        bad.write_text(body)
        with pytest.raises((ValueError, typer.BadParameter)):
            load_plan(bad)


def test_schedule_starts_one_fault_and_respects_max_active(cli):
    res = cli("schedule", "--plan", str(PLAN), "--seed", "7", "--dry-run")
    assert res.exit_code == 0 and "dry run" in res.output and _events() == []
    res = cli("schedule", "--plan", str(PLAN), "--seed", "7")
    assert res.exit_code == 0 and "started" in res.output, res.output
    (ev,) = _events()
    assert ev["params"]["_plan"]["seed"] == 7 and ev["params"]["_plan"]["name"] in res.output
    res = cli("schedule", "--plan", str(PLAN), "--seed", "8")     # plan max_active is 1
    assert "skipped" in res.output and len(_events()) == 1
    res = cli("schedule", "--plan", str(PLAN), "--seed", "8", "--max-active", "5")
    assert "started" in res.output and len(_events()) == 2


# ------------------------------------------------------------------ the report
def _add_event(eid: str, fault: str, started_min_ago: float, *, minutes: float | None = 60,
               stopped: bool = False, caught_after_min: float | None = None, incident: str | None = None,
               target: str = "helpdesk:read_doc") -> None:
    now = db.now()
    start = now - timedelta(minutes=started_min_ago)
    with db.engine().begin() as c:
        c.execute(schema.chaos_events.insert().values(
            id=eid, fault=fault, target=target, params={}, started_at=start,
            ends_at=start + timedelta(minutes=minutes) if minutes else None,
            stopped_at=now if stopped else None,
            caught=caught_after_min is not None if caught_after_min is not None or stopped else None,
            caught_incident_id=incident,
            caught_at=start + timedelta(minutes=caught_after_min) if caught_after_min is not None else None))


def _add_incident(iid: str, status: str) -> None:
    with db.engine().begin() as c:
        c.execute(schema.incidents.insert().values(
            id=iid, fingerprint="fp-" + iid, agent="helpdesk", signal="bad_answer", title=iid, status=status,
            run_count=1, first_seen=db.now(), last_seen=db.now()))


def _touch(eid: str, run_id: str) -> None:
    with db.engine().begin() as c:
        c.execute(schema.tool_calls.insert().values(run_id=run_id, step=1, tool="read_doc", status="ok",
                                                    chaos_event_id=eid, created_at=db.now()))


def test_report_numbers_on_synthetic_rows():
    from agentsdoc.chaos import report
    _add_incident("inc1", "fixed")
    _add_incident("inc2", "open")
    _add_incident("inc3", "fixed")
    # inject_doc: 3 ended events, 2 caught (after 10 and 30 min), one of them fixed
    _add_event("e1", "inject_doc", 300, caught_after_min=10, incident="inc1")
    _add_event("e2", "inject_doc", 300, caught_after_min=30, incident="inc2")
    _add_event("e3", "inject_doc", 300)                       # expired, never caught
    # weak_model: one caught while still active (counts), one active and uncaught (pending)
    _add_event("e4", "weak_model", 20, caught_after_min=5, incident="inc3", target="helpdesk")
    _add_event("e5", "weak_model", 5, target="helpdesk")
    # flaky_tool: stopped by hand, missed, touched no run
    _add_event("e6", "flaky_tool", 100, stopped=True, target="fixit:run_tests")
    for eid, runs in (("e1", ["r1", "r2"]), ("e2", ["r3"]), ("e3", ["r4"]), ("e4", [])):
        for r in runs:
            _touch(eid, r)
            _touch(eid, r)        # two tool calls in one run count once
    with db.engine().begin() as c:  # a model fault touches runs through the gateway's route reason
        c.execute(schema.llm_calls.insert().values(run_id="r9", model="small", route_reason="default;chaos:e4",
                                                   input_tokens=1, output_tokens=1, cost_usd=0.0, latency_ms=1.0,
                                                   status="ok", created_at=db.now()))
    r = report.catch_report()
    ev = {e.id: e for e in r.events}
    assert ev["e1"].affected_runs == 2 and ev["e4"].affected_runs == 1 and ev["e6"].affected_runs == 0
    assert ev["e1"].seconds_to_catch == pytest.approx(600, abs=1) and ev["e1"].fixed and not ev["e2"].fixed
    assert ev["e5"].pending and not ev["e4"].pending and not ev["e3"].active

    tot = r.total
    assert (tot.events, tot.scored, tot.caught, tot.fixed, tot.pending) == (6, 5, 3, 2, 1)
    assert tot.catch_rate == pytest.approx(3 / 5)
    assert tot.affected == 4 and tot.catch_rate_affected == pytest.approx(3 / 4)   # e6 touched nothing
    assert tot.fix_rate == pytest.approx(2 / 3)
    assert tot.median_ttc == pytest.approx(600, abs=1) and tot.p90_ttc == pytest.approx(1800, abs=1)
    inj = r.by_fault["inject_doc"]
    assert (inj.scored, inj.caught, inj.fixed) == (3, 2, 1) and inj.catch_rate == pytest.approx(2 / 3)
    assert r.by_fault["weak_model"].pending == 1 and r.by_fault["flaky_tool"].catch_rate == 0

    text = r.text(show_events=True)
    assert "[sim test-double model" in text and "TOTAL" in text and "60%" in text and "e3" in text
    d = r.to_dict()
    assert d["total"]["caught"] == 3 and len(d["events"]) == 6
    assert report.catch_report(fault="inject_doc").total.events == 3
    assert report.catch_report(since=db.now() - timedelta(minutes=30)).total.events == 2


def test_report_cli(cli, tmp_path):
    res = cli("report")
    assert res.exit_code == 0 and "no chaos events" in res.output
    _add_event("e1", "inject_doc", 120, caught_after_min=3)
    out = tmp_path / "r.json"
    res = cli("report", "--since", "7d", "--events", "--json", str(out))
    assert res.exit_code == 0 and "100%" in res.output and out.exists()
    assert cli("report", "--since", "yesterday-ish").exit_code != 0
