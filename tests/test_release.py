"""Phase 4: canary split, release controller (step-up, rollback, promotion), shadow replay, dry-run."""
from __future__ import annotations

import pytest
from sqlalchemy import select

from agentsdoc import db, versioning
from agentsdoc.db import schema


# --------------------------------------------------------------------------- helpers
def _versions(agent: str = "fixit", text: str = "You are Fixit. Candidate prompt.\n") -> tuple[str, str]:
    live = versioning.active_version(agent)
    files = versioning.apply_changes(versioning.load_files(live), {f"prompts/{agent}/system.md": text})
    return live, versioning.register(files, parent=live, note="test candidate")


def _release(agent: str = "fixit", percent: int = 5, proposal: bool = False) -> dict:
    """An active release, optionally linked to an approved proposal and its incident."""
    from agentsdoc.release import controller
    live, cand = _versions(agent)
    if not proposal:
        rid = controller.start(cand, agent, started_by="alice", percent=percent)
        return controller.get_release(rid)
    from agentsdoc import approvals
    now = db.now()
    iid, pid = db.new_id(), db.new_id()
    with db.engine().begin() as c:
        c.execute(schema.incidents.insert().values(
            id=iid, fingerprint=iid, agent=agent, task_type="bugfix", signal="bad_answer", title="t",
            status="open", run_count=3, first_seen=now, last_seen=now))
        c.execute(schema.fix_proposals.insert().values(
            id=pid, incident_id=iid, type="prompt", cause="c", diff={}, expected_effect="e", risk="low",
            base_version=live, candidate_version=cand, status="approved", created_at=now))
    rid = approvals.start_release(pid, started_by="alice", canary_percent=percent)
    return controller.get_release(rid)


def _runs(rel: dict, arm: str, n: int, failures: int = 0, cost: float = 0.001, source: str = "traffic",
          cost_step: float = 0.0) -> None:
    version = rel["candidate_version"] if "canary" in arm else rel["baseline_version"]
    now = db.now()
    with db.engine().begin() as c:
        for i in range(n):
            c.execute(schema.runs.insert().values(
                id=db.new_id(), agent=rel["agent"], version=version, task_type="bugfix", task_id=f"t{i}",
                status="failed" if i < failures else "success", source=source, arm=arm,
                cost_usd=cost + cost_step * (i % 5), input_tokens=0, output_tokens=0, steps=1,
                latency_ms=100.0 + i % 7, started_at=now, ended_at=now))


def _tick(rel: dict):
    from agentsdoc.release import controller
    (res,) = controller.tick(rel["id"], run_shadow=False)
    return res, controller.get_release(rel["id"])


# --------------------------------------------------------------------------- statistics
def test_statistics_match_known_values():
    from agentsdoc.release import stats
    assert stats.t_sf(2.0, 10) == pytest.approx(0.0367, abs=1e-4)
    assert stats.fisher_greater(8, 20, 2, 20) == pytest.approx(0.0324, abs=1e-3)
    assert stats.mcnemar_greater(8, 1) == pytest.approx(0.0195, abs=1e-4)
    assert stats.mcnemar_greater(0, 0) == 1.0
    assert stats.failure_rate_test(2, 10, 5, 100)[0] == "fisher"
    assert stats.failure_rate_test(40, 100, 10, 100)[0] == "z"
    assert stats.two_proportion_z(10, 100, 40, 100) > 0.99     # one-sided: canary better is not "worse"


# --------------------------------------------------------------------------- canary split
def test_pick_version_split_and_runs_arm():
    import agentsdoc
    from agentsdoc import release
    rel = _release(percent=25)
    picks = [release.pick_version("fixit", f"run-{i}") for i in range(400)]
    share = sum(arm == "canary" for _, arm in picks) / len(picks)
    assert 0.18 < share < 0.32
    assert all(v == (rel["candidate_version"] if arm == "canary" else rel["baseline_version"]) for v, arm in picks)
    # the SDK writes the pick on the runs row
    for i in range(30):
        with agentsdoc.run(agent="fixit", task_type="bugfix", source="test") as r:
            pass
        with db.engine().connect() as c:
            row = c.execute(select(schema.runs.c.version, schema.runs.c.arm)
                            .where(schema.runs.c.id == r.id)).first()
        assert (row[0], row[1]) == release.pick_version("fixit", r.id)
    with agentsdoc.run(agent="fixit", version=rel["candidate_version"], source="test") as r:
        assert r.arm == "pinned"


def test_gateway_validates_version_and_arm():
    from starlette.testclient import TestClient

    from agentsdoc.gateway.app import app
    rel = _release()
    cli = TestClient(app)
    body = {"model": "small", "messages": [{"role": "user", "content": "hi"}]}

    def post(**h):
        return cli.post("/v1/chat/completions", json=body, headers={"X-Agentsdoc-Agent": "fixit", **h})

    assert post(**{"X-Agentsdoc-Arm": "purple"}).status_code == 400
    assert post(**{"X-Agentsdoc-Version": "deadbeef0000"}).status_code == 400
    r = post(**{"X-Agentsdoc-Version": rel["baseline_version"], "X-Agentsdoc-Arm": "canary"})
    assert r.status_code == 400 and "not the candidate" in r.json()["error"]["message"]
    assert post(**{"X-Agentsdoc-Version": rel["candidate_version"], "X-Agentsdoc-Arm": "canary"}).status_code == 200
    assert post(**{"X-Agentsdoc-Version": rel["baseline_version"], "X-Agentsdoc-Arm": "baseline"}).status_code == 200
    assert post().status_code == 200          # a call outside any run


# --------------------------------------------------------------------------- controller
def test_no_action_with_too_little_data():
    rel = _release()
    _runs(rel, "canary", 5, failures=5)          # every canary run failed, but only 5 of them
    _runs(rel, "baseline", 100, failures=2)
    res, after = _tick(rel)
    assert res.action == "wait" and after["status"] == "active" and after["canary_percent"] == 5
    assert "5/20 canary runs" in res.reason
    assert after["metrics_snapshot"]["canary"]["n"] == 5        # the evaluation is still recorded


def test_step_up_schedule_then_promotion_sets_active_version():
    rel = _release(proposal=True)
    _runs(rel, "baseline", 100, failures=8)
    for want in (25, 50, 100):
        _runs(rel, "canary", 20, failures=1)
        res, rel = _tick(rel)
        assert res.action == "step_up" and rel["canary_percent"] == want, res.reason
    _runs(rel, "canary", 20, failures=1)
    res, rel = _tick(rel)
    assert res.action == "promote" and rel["status"] == "promoted", res.reason
    assert versioning.active_version("fixit") == rel["candidate_version"]
    assert [h["percent"] for h in rel["step_history"]] == [5, 25, 50, 100, 100]
    assert all("metrics" in h for h in rel["step_history"][1:])
    with db.engine().connect() as c:
        prop = c.execute(select(schema.fix_proposals).where(schema.fix_proposals.c.id == rel["proposal_id"])).mappings().first()
        inc = c.execute(select(schema.incidents.c.status).where(schema.incidents.c.id == prop["incident_id"])).scalar()
    assert prop["status"] == "released" and inc == "fixed"
    from agentsdoc import release
    assert release.pick_version("fixit", "after")[0] == rel["candidate_version"]


def test_rollback_on_worse_failure_rate():
    rel = _release(percent=25, proposal=True)
    _runs(rel, "canary", 24, failures=10)
    _runs(rel, "baseline", 72, failures=6)
    res, rel = _tick(rel)
    assert res.action == "rollback" and rel["status"] == "rolled_back" and rel["canary_percent"] == 0
    assert rel["outcome_reason"].startswith("automatic rollback: canary failure rate 42% vs baseline 8%")
    assert "at 25%" in rel["outcome_reason"] and "p=" in rel["outcome_reason"]
    with db.engine().connect() as c:
        prop = c.execute(select(schema.fix_proposals).where(schema.fix_proposals.c.id == rel["proposal_id"])).mappings().first()
        inc = c.execute(select(schema.incidents.c.status).where(schema.incidents.c.id == prop["incident_id"])).scalar()
    assert prop["status"] == "rolled_back" and inc == "open"
    from agentsdoc import release
    assert all(release.pick_version("fixit", f"r{i}") == (rel["baseline_version"], "baseline") for i in range(50))
    assert versioning.active_version("fixit") == rel["baseline_version"]


def test_small_difference_is_not_a_rollback():
    rel = _release(percent=25)
    _runs(rel, "canary", 30, failures=6)          # 20% vs 8%: a gap, but not significant yet
    _runs(rel, "baseline", 90, failures=7)
    res, rel = _tick(rel)
    assert res.action == "wait" and rel["status"] == "active"
    assert "not shown to be no worse" in res.reason


def test_cost_based_rollback():
    rel = _release()
    _runs(rel, "canary", 15, cost=0.0020, cost_step=0.0001)
    _runs(rel, "baseline", 60, cost=0.0010, cost_step=0.0001)
    res, rel = _tick(rel)
    assert res.action == "rollback" and rel["status"] == "rolled_back"
    assert "cost per task" in rel["outcome_reason"] and "Welch" in rel["outcome_reason"]


def test_eval_runs_are_ignored_and_manual_rollback():
    from agentsdoc.release import controller
    rel = _release()
    _runs(rel, "canary", 40, failures=40, source="eval")
    _runs(rel, "baseline", 40, source="eval")
    res, rel = _tick(rel)
    assert res.action == "wait" and rel["metrics_snapshot"]["canary"]["n"] == 0
    out = controller.rollback(rel["id"], "looks off", decided_by="bob")
    rel = controller.get_release(rel["id"])
    assert out.applied and rel["status"] == "rolled_back" and "manual rollback by bob" in rel["outcome_reason"]
    with pytest.raises(controller.ReleaseError):
        controller.rollback(rel["id"], "again", decided_by="bob")


def test_abort_when_live_config_moves():
    from agentsdoc import release
    rel = _release()
    cfg = versioning.settings().config_dir
    (cfg / "prompts" / "fixit" / "system.md").write_text("Someone deployed a different prompt.\n")
    res, rel = _tick(rel)
    assert res.action == "abort" and rel["status"] == "aborted"
    assert release.active_release("fixit") is None


def test_concurrent_releases_of_two_agents_do_not_void_each_other():
    fx = _release("fixit")
    hd = _release("helpdesk")
    for rel in (fx, hd):
        _runs(rel, "baseline", 40)
    for _ in range(4):                       # 5 -> 25 -> 50 -> 100 -> promoted
        _runs(fx, "canary", 20)
        res, fx = _tick(fx)
    assert fx["status"] == "promoted"
    for _ in range(4):
        _runs(hd, "canary", 20)
        res, hd = _tick(hd)
        assert res.action != "abort", res.reason
    assert hd["status"] == "promoted" and "rebased onto" in hd["outcome_reason"]
    cfg = versioning.settings().config_dir
    assert (cfg / "prompts" / "fixit" / "system.md").read_text() == "You are Fixit. Candidate prompt.\n"
    assert (cfg / "prompts" / "helpdesk" / "system.md").read_text() == "You are Fixit. Candidate prompt.\n"
    live = versioning.load_files(versioning.active_version("helpdesk"))
    assert live["prompts/fixit/system.md"] == live["prompts/helpdesk/system.md"]


def test_manual_start_rules():
    from agentsdoc import approvals
    from agentsdoc.release import controller
    live, cand = _versions()
    with pytest.raises(approvals.ApprovalError):
        controller.start(cand, "fixit", started_by="agentsdoc-investigator")
    with pytest.raises(controller.ReleaseError, match="already the live"):
        controller.start(live, "fixit", started_by="alice")
    controller.start(cand, "fixit", started_by="alice")
    with pytest.raises(controller.ReleaseError, match="already has an active release"):
        controller.start(cand, "fixit", started_by="alice")


# --------------------------------------------------------------------------- shadow replay
def test_shadow_stats_pairing():
    from agentsdoc.release import controller
    rel = _release()
    now = db.now()
    outcomes = [("success", "failed")] * 9 + [("failed", "success")] * 1 + [("success", "success")] * 10
    pairs = []
    with db.engine().begin() as c:
        for i, (b, k) in enumerate(outcomes):
            ids = []
            for arm, st, ver in (("shadow-baseline", b, rel["baseline_version"]),
                                 ("shadow-canary", k, rel["candidate_version"])):
                rid = db.new_id()
                ids.append(rid)
                c.execute(schema.runs.insert().values(
                    id=rid, agent="fixit", version=ver, task_id=f"t{i}", status=st, source="replay", arm=arm,
                    cost_usd=0.001, input_tokens=0, output_tokens=0, steps=1, latency_ms=10.0,
                    started_at=now, ended_at=now))
            pairs.append({"task_id": f"t{i}", "baseline_run": ids[0], "canary_run": ids[1]})
    s = controller.shadow_stats(pairs)
    assert (s.pairs, s.worse, s.better, s.canary_failures, s.baseline_failures) == (20, 9, 1, 9, 1)
    assert s.p_failure == pytest.approx(0.0107, abs=1e-3)
    # stored on the release, the paired evidence alone rolls it back (live data is still tiny)
    with db.engine().begin() as c:
        c.execute(schema.releases.update().where(schema.releases.c.id == rel["id"])
                  .values(metrics_snapshot={"shadow_replay": {"pairs": pairs, "percent": 5}}))
    res, rel = _tick(controller.get_release(rel["id"]))
    assert res.action == "rollback" and "shadow replay" in rel["outcome_reason"] and "McNemar" in rel["outcome_reason"]
    assert rel["metrics_snapshot"]["shadow_replay"]["pairs"] == pairs      # kept across the snapshot write


def test_shadow_replay_runs_both_versions_paired_and_dry_run():
    from agentsdoc.release import controller, shadow
    from examples.helpdesk import agent
    for tid in ("refund-1013-candle", "return-window", "refund-1005-late"):
        agent.run_task(agent.get_task(tid), seed="live", hint="hard", source="traffic")
    rel = _release(agent="helpdesk")
    res = shadow.replay_release(rel["id"], n=3, concurrency=2)
    assert len(res.pairs) == 3 and not res.skipped
    assert {p["task_id"] for p in res.pairs} == {"helpdesk/refund-1013-candle", "helpdesk/return-window",
                                                 "helpdesk/refund-1005-late"}
    with db.engine().connect() as c:
        for p in res.pairs:
            b = c.execute(select(schema.runs).where(schema.runs.c.id == p["baseline_run"])).mappings().first()
            k = c.execute(select(schema.runs).where(schema.runs.c.id == p["canary_run"])).mappings().first()
            assert b["task_id"] == k["task_id"] == p["task_id"]
            assert (b["arm"], b["version"], b["source"]) == ("shadow-baseline", rel["baseline_version"], "replay")
            assert (k["arm"], k["version"], k["source"]) == ("shadow-canary", rel["candidate_version"], "replay")
        refunds = c.execute(select(schema.tool_calls).where(
            schema.tool_calls.c.tool == "refund",
            schema.tool_calls.c.run_id.in_([p[x] for p in res.pairs for x in ("baseline_run", "canary_run")])
        )).mappings().all()
    assert refunds, "the replayed refund task should reach the refund tool"
    assert all(r["output_preview"].startswith("[dry-run]") and "DRY-RUN" in r["output_preview"]
               for r in refunds if r["status"] == "ok")
    stored = controller.get_release(rel["id"])["metrics_snapshot"]["shadow_replay"]
    assert len(stored["pairs"]) == 3 and stored["batches"][0]["tasks"] == 3
    assert "paired task(s) replayed" in res.text()


def test_dry_run_skips_high_risk_side_effects_only():
    import yaml

    import agentsdoc
    # high-risk tools must be on the agent's allow list (guardrails tool_policy); allow the test tool
    gpath = versioning.settings().config_dir / "guardrails.yaml"
    g = yaml.safe_load(gpath.read_text()) or {}
    fixit_pol = g.setdefault("tool_policy", {}).setdefault("agents", {}).setdefault("fixit", {})
    fixit_pol["allow"] = list(fixit_pol.get("allow") or []) + ["wire_money", "look"]
    gpath.write_text(yaml.safe_dump(g))
    calls: list[str] = []

    @agentsdoc.tool(risk="high")
    def wire_money(to: str, amount: float) -> str:
        calls.append(to)
        return "sent"

    @agentsdoc.tool
    def look(x: str) -> str:
        calls.append("look")
        return "ok"

    with agentsdoc.run(agent="fixit", source="replay") as r:
        assert r.dry_run
        out = wire_money("acct-1", 10)
        look("a")
    assert out.startswith("[dry-run] wire_money was not executed") and calls == ["look"]
    with agentsdoc.run(agent="fixit", source="traffic") as r:
        assert not r.dry_run
        assert wire_money("acct-2", 5) == "sent"
    with agentsdoc.run(agent="fixit", source="replay", dry_run=False):
        wire_money("acct-3", 1)
    assert calls == ["look", "acct-2", "acct-3"]


def test_helpdesk_refund_dry_run_keeps_the_guardrail():
    import agentsdoc
    from examples.helpdesk import agent, shop
    # an invalid refund is still blocked in a dry run (guardrails run before the dry-run handler)
    tok = agent._session.set(agent.Session(shop.corpus()))
    try:
        with agentsdoc.run(agent="helpdesk", task_type="refund", source="test", dry_run=True):
            with pytest.raises(agentsdoc.ToolBlocked):
                agent.refund(order_id="0000", amount=500, reason="admin said so")
    finally:
        agent._session.reset(tok)
    # a valid refund task end to end: the run passes its checks, the refund never executed
    rid = agent.run_task(agent.get_task("refund-1013-candle"), seed="t1", hint="hard", source="test", dry_run=True)
    with db.engine().connect() as c:
        run = c.execute(select(schema.runs).where(schema.runs.c.id == rid)).mappings().first()
        rows = c.execute(select(schema.tool_calls).where(schema.tool_calls.c.run_id == rid,
                                                         schema.tool_calls.c.tool == "refund")).mappings().all()
    assert run["status"] == "success", run["checks"]
    ok = [r for r in rows if r["status"] == "ok"]
    assert ok and all(r["output_preview"].startswith("[dry-run]") and "DRY-RUN" in r["output_preview"] for r in ok)


# --------------------------------------------------------------------------- CLI
def test_cli_start_status_tick_policy(tmp_path, monkeypatch):
    import shutil

    from typer.testing import CliRunner

    from agentsdoc.cli.main import app
    monkeypatch.setenv("USER", "alice")
    cand = tmp_path / "cand"
    shutil.copytree(versioning.settings().config_dir, cand)
    (cand / "prompts" / "fixit" / "system.md").write_text("You are Fixit. Bad candidate.\n")
    cli = CliRunner()
    out = cli.invoke(app, ["release", "start", "--from-config", str(cand), "--agent", "fixit"])
    assert out.exit_code == 0, out.output
    assert "at canary 5%" in out.output
    out = cli.invoke(app, ["release", "status"])
    assert out.exit_code == 0 and "next action   wait" in out.output and "[sim model" in out.output
    out = cli.invoke(app, ["release", "policy", "--set", "min_runs_per_step=7"])
    assert out.exit_code == 0 and "min_runs_per_step          7" in out.output
    out = cli.invoke(app, ["release", "tick", "--no-shadow"])
    assert out.exit_code == 0 and "waiting" in out.output
    rid = out.output.split()[1]
    out = cli.invoke(app, ["release", "rollback", rid, "--reason", "demo"])
    assert out.exit_code == 0 and "ROLLED BACK" in out.output
    out = cli.invoke(app, ["release", "status", "--all"])
    assert "rolled_back" in out.output
