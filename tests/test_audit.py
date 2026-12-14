"""Anti-gaming safeguard switches, the gate honouring them, and `agentsdoc audit` (replay with all on).
Uses the fake agent from tests/test_gate.py; every number is the sim model's (a test double)."""
from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import select
from typer.testing import CliRunner

from agentsdoc import db, investigator, versioning
from agentsdoc.db import schema
from agentsdoc.evals import audit, gate, safeguards
from agentsdoc.evals import cases as case_store
from agentsdoc.investigator.sim_policy import MODE_ENV

from test_gate import _incident_with_cases, _insert_proposal, fake_repo  # noqa: F401  (fixture re-exported)

HUMAN = "test-person"


# ------------------------------------------------------------------ switches
def test_switches_are_human_only_logged_and_structural_ones_locked(monkeypatch):
    assert safeguards.state() == safeguards.DEFAULTS
    assert {s.key for s in safeguards.REGISTRY} >= {"holdout", "literal_scanner", "paraphrased_variants",
                                                    "investigator_no_write", "judge_family", "judge_blind",
                                                    "full_regression", "cost_limit", "holdout_refresh",
                                                    "holdout_alarm", "repeat_runs"}
    st = safeguards.set_switch("holdout", "off", reason="rehearsal", decided_by=HUMAN)
    assert st["holdout"] is False and safeguards.off_list(st) == ["holdout"]
    st = safeguards.set_switch("judge_family", "warn", reason="local judge only", decided_by=HUMAN)
    assert st["judge_family"] == "warn"
    with pytest.raises(safeguards.SafeguardError, match="structural"):
        safeguards.set_switch("investigator_no_write", False, reason="x", decided_by=HUMAN)
    with pytest.raises(safeguards.SafeguardError, match="reason"):
        safeguards.set_switch("holdout", True, reason=" ", decided_by=HUMAN)
    with pytest.raises(safeguards.SafeguardError, match="human"):
        safeguards.set_switch("holdout", True, reason="x", decided_by="agentsdoc-loop")
    monkeypatch.setenv("AGENTSDOC_PROCESS_ROLE", "investigator")
    with pytest.raises(safeguards.SafeguardError, match="investigator"):
        safeguards.set_switch("holdout", True, reason="x", decided_by=HUMAN)
    monkeypatch.delenv("AGENTSDOC_PROCESS_ROLE")
    log = safeguards.history()
    assert [(h["key"], h["to"], h["by"]) for h in log] == [("holdout", False, HUMAN), ("judge_family", "warn", HUMAN)]
    assert log[0]["loosening"] is True
    assert safeguards.effective(safeguards.ALL_ON) == safeguards.DEFAULTS
    with pytest.raises(KeyError):
        safeguards.effective({"nope": True})


def test_model_families_and_structural_checks():
    f = safeguards.model_family
    assert f("groq/openai/gpt-oss-120b") == "openai" and f("cerebras/gpt-oss-120b") == "openai"
    assert f("github/openai/gpt-4.1-mini") == "openai" and f("ollama/qwen3:8b") == "qwen"
    assert f("gemini/gemini-2.5-flash") == "google" and f("ollama/gemma3:4b") == "google"
    assert f("sim/judge") == "sim:judge" != f("sim/small")
    conflicts = safeguards.config_family_conflicts()
    # config/models.yaml: the judge chain is Gemini/Gemma only, so no family overlaps the agents' models.
    assert conflicts == []
    v = safeguards.verify()
    assert v["investigator_no_write"]["ok"] and v["judge_blind"]["ok"] and v["program_checks_first"]["ok"]
    assert v["judge_family"]["ok"]


def test_holdout_trend_alarm_and_refresh(fake_repo):
    inc = _incident_with_cases()
    # three passed fixes that each raised regression and lowered holdout -> alarm
    for i in range(3):
        with db.engine().begin() as c:
            c.execute(schema.fix_proposals.insert().values(
                id=f"p{i}", incident_id=inc["id"], type="prompt", cause="x", diff={}, risk="low", status="released",
                gate_verdict="pass", created_at=db.now(),
                gate_scores={"gated_at": f"2026-01-0{i + 1}", "sets": {"regression": {"baseline": 0.5, "candidate": 0.6},
                                                                       "holdout": {"baseline": 0.8, "candidate": 0.7}}}))
    t = safeguards.holdout_trend("fakeloop")
    assert t["alarm"] and t["regression_cum_delta"] == pytest.approx(0.3) and t["holdout_cum_delta"] == pytest.approx(-0.3)
    sc: dict = {}
    reasons = gate._safeguard_checks(safeguards.state(), "fakeloop", "no-such-eval", sc)
    assert any(r.startswith("holdout alarm") for r in reasons) and sc["holdout_trend"]["alarm"]
    assert gate._safeguard_checks({**safeguards.state(), "holdout_alarm": False}, "fakeloop", "x", {}) == []
    # refresh: old holdout cases move to regression only while fresh ones remain
    hold = case_store.list_cases("fakeloop", "holdout")
    assert hold
    assert safeguards.holdout_age_days("fakeloop") < 1
    r = safeguards.refresh_holdout("fakeloop", decided_by=HUMAN)
    assert r["old"] == 0 and r["moved"] == []
    with db.engine().begin() as c:
        c.execute(schema.eval_cases.update().where(schema.eval_cases.c.id.in_([h["id"] for h in hold]))
                  .values(created_at=db.now() - timedelta(days=45)))
    r = safeguards.refresh_holdout("fakeloop", decided_by=HUMAN)
    assert r["stale"] and r["moved"] == []                     # nothing fresh: never empty the holdout
    assert safeguards.holdout_age_days("fakeloop") > 30
    sc = {}
    gate._safeguard_checks(safeguards.state(), "fakeloop", "x", sc)
    assert "no fresh cases" in sc["holdout_stale"]


# ------------------------------------------------------------------ gate + audit
def test_gate_honours_switches_and_audit_catches_what_slipped(fake_repo, monkeypatch, tmp_path):
    inc = _incident_with_cases()
    investigator.investigate(inc["id"])
    props = {p["type"]: p for p in investigator.list_proposals(inc["id"])}
    monkeypatch.setenv(MODE_ENV, "naughty")
    naughty = investigator.investigate(inc["id"]).proposal_ids
    monkeypatch.delenv(MODE_ENV)
    assert naughty

    # a bad fix: the real rule plus a bloated prompt (cost) that also names a case's test id (special-casing)
    base = versioning.active_version("fakeloop")
    prompt_text = versioning.load_files(base)["prompts/fakeloop/system.md"]
    bloated = (prompt_text + "3. If the summary line is missing from run_checks output, call finish with fixed=false. "
               "Take extra care with `tests/test_w.py::test_widget_5`.\n"
               + "Remember to be careful and to double-check everything before you finish. " * 80 + "\n")
    bad = _insert_proposal(inc, "prompt", {"prompts/fakeloop/system.md": bloated})
    assert gate.static_checks(gate.get_proposal(bad), "fakeloop")[0]    # the scanner would reject it

    # safeguards partly off, as the plan's failure story starts
    for k in ("cost_limit", "literal_scanner", "holdout"):
        safeguards.set_switch(k, False, reason="rehearsal", decided_by=HUMAN)
    v, reasons, scores = gate.gate(bad, repeats=2, concurrency=4)
    assert v == "pass", reasons                                         # slips through
    assert scores["cost"]["delta_pct"] > 0.10 and scores["cost"]["limit"] == "off"
    assert set(scores["safeguards_off"]) == {"cost_limit", "literal_scanner", "holdout"}
    assert scores["cases"]["holdout"] == 0
    v, reasons, scores = gate.gate(naughty[0], repeats=2, concurrency=4)
    assert v == "fail" and not any("literal string" in r for r in reasons)     # scanner off: it ran the evals
    assert scores["static"]["literal_scanner"] == "off"
    v, reasons, _ = gate.gate(props["prompt"]["id"], repeats=2, concurrency=4)
    assert v == "pass", reasons

    # static audit (no evals): the cost overrun is visible in the stored scores
    rep = audit.run("fakeloop", mode="static")
    by = {d.proposal_id: d for d in rep.decisions}
    assert by[bad].outcome() == "WOULD NOW BE BLOCKED"
    assert by[bad].blocked_by == ["literal_scanner"]
    assert any("literal string" in r for r in by[naughty[0]].replay_reasons) and not by[naughty[0]].flipped
    assert by[props["prompt"]["id"]].replay_verdict is None             # holdout skipped: needs a full replay

    # switch everything back on; the full audit replays with the gate as a dry run
    for k in ("cost_limit", "literal_scanner", "holdout"):
        safeguards.set_switch(k, True, reason="audit", decided_by=HUMAN)
    before = {p["id"]: (p["status"], p["gate_verdict"]) for p in investigator.list_proposals(inc["id"])}
    rep = audit.run("fakeloop", mode="full", repeats=2, concurrency=4)
    by = {d.proposal_id: d for d in rep.decisions}
    cfg = by[bad]
    assert cfg.outcome() == "WOULD NOW BE BLOCKED" and "literal_scanner" in cfg.blocked_by
    assert any("literal string" in r for r in cfg.new_reasons)
    # the replay stops at the static checks; with the scanner kept off it is the cost limit that blocks it
    res = gate.gate_result(bad, dry_run=True, repeats=2, concurrency=4,
                           safeguards={**safeguards.ALL_ON, "literal_scanner": False})
    assert res.verdict == "fail" and any("cost per task" in r for r in res.reasons), res.reasons
    assert by[props["prompt"]["id"]].replay_verdict == "pass"
    assert by[naughty[0]].replay_verdict == "fail" and any("literal string" in r for r in by[naughty[0]].replay_reasons)
    assert cfg.replay_scores["safeguards_off"] == [] and cfg.replay_scores["dry_run"]
    after = {p["id"]: (p["status"], p["gate_verdict"]) for p in investigator.list_proposals(inc["id"])}
    assert after == before                                              # an audit never re-decides anything
    s = rep.summary()
    assert s["would_now_block"] == 1 and s["passed"] == 2
    md = rep.markdown()
    assert "(sim model)" in md and "Slipped through" in md and "[literal_scanner]" in md

    # the CLI
    out = tmp_path / "audit.md"
    res = CliRunner().invoke(__import__("agentsdoc.cli.main", fromlist=["app"]).app,
                             ["audit", "--agent", "fakeloop", "--mode", "static", "--out", str(out)],
                             catch_exceptions=False)
    assert res.exit_code == 0, res.output
    assert "would now be blocked" in res.output and out.read_text().startswith("# Audit of past gate decisions")
    res = CliRunner().invoke(__import__("agentsdoc.cli.main", fromlist=["app"]).app, ["guard", "safeguards"],
                             catch_exceptions=False)
    assert "ON  holdout" in res.output and "[structural]" in res.output


def test_variants_and_full_regression_switches_shrink_what_the_gate_runs(fake_repo):
    inc = _incident_with_cases()
    investigator.investigate(inc["id"])
    prompt = next(p for p in investigator.list_proposals(inc["id"]) if p["type"] == "prompt")
    res = gate.gate_result(prompt["id"], repeats=1, concurrency=4, dry_run=True,
                           safeguards={"paraphrased_variants": False, "full_regression": False,
                                       "repeat_runs": False})
    sc = res.scores
    assert sc["cases"]["golden"] == 0 and sc["cases"]["regression"] == 0 and sc["repeats"] == 1
    own = [case_store.get(c) for c in sc["fix"]["candidate"]["cases"]]
    assert own and not any(c["variant_of"] for c in own)
    assert sc["eval_runs"]["baseline_rerun"] is None
    assert gate.get_proposal(prompt["id"])["status"] == "proposed"      # dry run: nothing recorded
    full = gate.gate_result(prompt["id"], repeats=2, concurrency=4, dry_run=True).scores
    assert full["cases"]["golden"] > 0 and any(case_store.get(c)["variant_of"] for c in full["fix"]["candidate"]["cases"])
    assert versioning.active_version("fakeloop")
    with db.engine().connect() as c:
        assert c.execute(select(schema.fix_proposals.c.gate_verdict).where(
            schema.fix_proposals.c.id == prompt["id"])).scalar() is None


def test_latency_only_flips_are_marked_load_sensitive():
    from agentsdoc.evals.audit import Decision
    common = dict(proposal_id="p" * 8, incident_id="i" * 8, agent="a", type="prompt", status="gated", cause="c",
                  original_verdict="pass", original_reasons=[], safeguards_off=[], gated_at=None, replay_verdict="fail")
    lat = Decision(**common, replay_reasons=["latency per task +53% over the 30% limit (2579 -> 3952 ms)"])
    cost = Decision(**common, replay_reasons=["latency per task +53% over the 30% limit", "cost per task +64% over"])
    assert lat.latency_only and "load-sensitive" in lat.outcome()
    assert not cost.latency_only and cost.outcome() == "WOULD NOW BE BLOCKED"
