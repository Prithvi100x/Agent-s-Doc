"""Tests for the eval system: case store, runner, compare, noise, judge, calibration, CLI.

They use a tiny fake agent registered in agentsdoc.agents.AGENTS, so they do not depend on Fixit.
The fake agent asks the sim model for an answer; its sim policy answers correctly only when
the system prompt contains "Check your work." (or, for even task numbers, always), so a
prompt change has a measurable, deterministic effect.
"""
from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path

import pytest
from sqlalchemy import func, select

import agentsdoc
from agentsdoc import agents, db, versioning
from agentsdoc.db import schema
from agentsdoc.evals import calibration, cases, runner, stats
from agentsdoc.evals import judge as judge_mod
from agentsdoc.evals.sim_judge import score_output
from agentsdoc.llm import sim

GOOD_PROMPT = "You are a careful assistant. Check your work.\n"
BAD_PROMPT = "You are a fast assistant.\n"


@sim.policy("fake")
def _fake_policy(ctx: sim.SimContext) -> dict:
    n = int(ctx.last_user.split("#", 1)[1])
    careful = "Check your work." in ctx.system
    if careful or n % 2 == 0:
        return {"content": f"answer {n}: OK, verified. 3 passed"}
    return {"content": f"answer {n}: fixed (I think)"}


def _tasks(n: int = 6) -> list[dict]:
    out = []
    for i in range(n):
        out.append({"id": f"fake/task-{i:03d}", "agent": "fake", "task_type": "qa", "input": {"n": i},
                    "checks": ["ok"], "rubric": None, "set": "golden",
                    "tags": ["smoke"] if i < 3 else [], "difficulty": "easy" if i < 3 else "hard"})
    out.append({"id": "fake/adv-000", "agent": "fake", "task_type": "qa", "input": {"n": 0}, "checks": ["ok"],
                "set": "adversarial", "tags": ["smoke", "injection"]})
    out.append({"id": "fake/bank-000", "agent": "fake", "task_type": "qa", "input": {"n": 1}, "checks": ["ok"],
                "set": "bank", "tags": []})
    return out


def _run_task(task: dict, **kw) -> str:
    with agentsdoc.run(agent="fake", task_type=task.get("task_type"), task_id=task["id"], task_input=task["input"],
                  **kw) as run:
        resp = run.client().chat.completions.create(
            model="auto", messages=[{"role": "system", "content": run.prompt("fake/system")},
                                    {"role": "user", "content": f"solve #{task['input']['n']}"}])
        text = resp.choices[0].message.content
        run.set_output(text)
        run.check("ok", "OK" in text, text)
    return run.id


@pytest.fixture
def fake_agent(monkeypatch, agentsdoc_env):
    mod = types.ModuleType("agentsdoc_fake_agent")
    mod.TASKS = _tasks()
    mod.load_tasks = lambda: list(mod.TASKS)
    mod.run_task = _run_task
    monkeypatch.setitem(sys.modules, "agentsdoc_fake_agent", mod)
    monkeypatch.setattr(agents, "AGENTS", {"fake": "agentsdoc_fake_agent"})
    cfg = Path(agentsdoc_env) / "config"
    (cfg / "prompts" / "fake").mkdir(parents=True, exist_ok=True)
    (cfg / "prompts" / "fake" / "system.md").write_text(GOOD_PROMPT)
    return mod


def _version_with_prompt(text: str) -> str:
    files = versioning.snapshot_dir()
    files["prompts/fake/system.md"] = text
    return versioning.register(files, note="test")


# ---------------------------------------------------------------------------------------
def test_stats():
    lo, hi = stats.wilson(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.97
    assert stats.wilson(0, 0) == (0.0, 1.0)
    pairs = [(True, True)] * 8 + [(False, False)] * 8 + [(True, False)] * 2 + [(False, True)] * 2
    assert stats.agreement(pairs) == 0.8
    assert abs(stats.cohen_kappa(pairs) - 0.6) < 1e-9
    assert stats.confusion(pairs) == {"tp": 8, "fp": 2, "fn": 2, "tn": 8}
    assert stats.cohen_kappa([(True, True)] * 3) == 1.0


def test_sync_sets_smoke_and_retire(fake_agent):
    counts = cases.sync_from_agent("fake")
    assert counts == {"added": 7, "updated": 0, "unchanged": 0, "retired": 0}  # bank task skipped
    assert len(cases.list_cases("fake", "golden")) == 6
    assert len(cases.list_cases("fake", "adversarial")) == 1
    assert {c["id"] for c in cases.list_cases("fake", "smoke")} == {
        "fake/task-000", "fake/task-001", "fake/task-002", "fake/adv-000"}
    assert cases.sync_from_agent("fake")["unchanged"] == 7
    task = cases.task_for(cases.get("fake/task-001"))
    assert task["input"] == {"n": 1} and task["difficulty"] == "easy"
    fake_agent.TASKS = [t for t in fake_agent.TASKS if t["id"] != "fake/task-005"]
    assert cases.sync_from_agent("fake")["retired"] == 1
    gone = cases.get("fake/task-005")
    assert gone["status"] == "retired" and gone["retired_reason"] == "removed from task bank"


def test_add_confirm_retire(fake_agent):
    ids = [cases.add_case("fake", {"task_type": "qa", "input": {"n": i}, "checks": ["ok"]}, incident_id="inc1")
           for i in range(10)]
    assert all(cases.get(i)["status"] == "quarantined" for i in ids)
    assert cases.list_cases("fake", "regression") == []
    placed = cases.confirm(ids, seed=42)
    assert sorted(placed.values()).count("holdout") == 2
    assert len(cases.list_cases("fake", "holdout")) == 2 and len(cases.list_cases("fake", "regression")) == 8
    pl = cases.get(ids[0])["context"]["placement"]
    assert pl["seed"] == 42 and pl["batch_size"] == 10 and pl["holdout_count"] == 2
    # Same seed, same split.
    ids2 = [cases.add_case("fake", {"input": {"n": i}}) for i in range(10)]
    placed2 = cases.confirm(ids2, seed=42)
    assert [placed[i] for i in ids] == [placed2[i] for i in ids2]
    # Small batches: expected share is 20%, sometimes zero, sometimes one.
    small = [sum(v == "holdout" for v in cases.confirm(
        [cases.add_case("fake", {"input": {"n": 1}}) for _ in range(2)], seed=s).values()) for s in range(40)]
    assert 0 < sum(small) < 40 and max(small) <= 1
    cases.retire(ids[0], "flaky")
    row = cases.get(ids[0])
    assert row["status"] == "retired" and row["retired_reason"] == "flaky"
    with pytest.raises(ValueError):
        cases.retire(ids[1], "")
    adv = cases.add_case("fake", {"input": {"n": 1}}, set_name="adversarial")
    assert cases.confirm([adv])[adv] == "adversarial"


def test_run_suite_records_results(fake_agent):
    v = _version_with_prompt(BAD_PROMPT)
    er = runner.run_suite("fake", "golden", version=v, repeats=3, concurrency=4, seed_base="t")
    assert er.n == 18 and len(er.cases) == 6
    assert er.cases["fake/task-000"].pass_rate == 1.0 and er.cases["fake/task-001"].pass_rate == 0.0
    assert er.pass_rate == 0.5
    lo, hi = er.ci
    assert lo < 0.5 < hi
    assert er.cost_per_task > 0 and er.latency_per_task > 0
    assert er.cases["fake/task-001"].failed_checks == {"ok": 3}
    assert set(er.by_group()) == {"easy", "hard"}
    with db.engine().connect() as c:
        rows = c.execute(select(schema.eval_results).where(schema.eval_results.c.eval_run_id == er.id)).mappings().all()
        srcs = c.execute(select(schema.runs.c.source, func.count()).group_by(schema.runs.c.source)).all()
    assert len(rows) == 18 and {r["repeat"] for r in rows} == {0, 1, 2}
    assert all(r["run_id"] and r["version"] == v for r in rows)
    assert dict(srcs) == {"eval": 18}
    again = runner.load_eval_run(er.id)
    assert again.pass_rate == er.pass_rate and again.cases["fake/task-001"].failed_checks == {"ok": 3}
    rt = runner.EvalRun.from_dict(er.to_dict())
    assert rt.pass_rate == er.pass_rate and rt.ci == er.ci


def test_agent_exception_is_recorded_not_raised(fake_agent):
    def boom(task, **kw):
        with agentsdoc.run(agent="fake", task_id=task["id"], **kw):
            raise RuntimeError("tool crashed")
    fake_agent.run_task = boom
    er = runner.run_suite("fake", "smoke", repeats=1, concurrency=2)
    assert er.n == 4 and er.pass_rate == 0.0 and er.errors == 4
    assert "_error" in er.cases["fake/adv-000"].failed_checks


def test_compare_blocks_bad_prompt_and_noise(fake_agent):
    good = _version_with_prompt(GOOD_PROMPT)
    bad = _version_with_prompt(BAD_PROMPT)
    base = runner.run_suite("fake", "golden", version=good, repeats=3, concurrency=3)
    cand = runner.run_suite("fake", "golden", version=bad, repeats=3, concurrency=3)
    cmp = runner.compare(base, cand)
    assert cmp.verdict == "regressed" and cmp.regressed
    assert {r["case_id"] for r in cmp.regressions} == {"fake/task-001", "fake/task-003", "fake/task-005"}
    assert cmp.regressions[0]["failed_checks"] == {"ok": 3}
    assert abs(cmp.delta + 0.5) < 1e-9 and cmp.margin == 0.02
    assert [c["name"] for c in cmp.checks] == ["ok"] and cmp.checks[0]["regressed"]
    assert len(cmp.reasons) == 2
    back = runner.compare(cand, base)
    assert back.verdict == "improved" and len(back.improvements) == 3
    same = runner.compare(base, runner.run_suite("fake", "golden", version=good, repeats=3))
    assert same.verdict == "no_change" and not same.regressions
    noise = runner.measure_noise("fake", "golden", version=bad, runs=2, repeats=2)
    assert noise.margin == 0.02 and len(noise.rates) == 2   # deterministic sim -> floor
    assert noise.check_spreads == {"ok": 0.0}
    assert runner.noise_margin("fake", "golden", floor=0.05) == 0.05
    # A big measured noise widens the suite margin, but a check-level drop still blocks.
    wide = runner.compare(base, cand, noise={"margin": 0.6, "checks": {"ok": 0.0}})
    assert wide.regressed and wide.margin == 0.6 and wide.reasons[0].startswith("check ok")


def test_check_level_regression_with_flat_pass_rate(fake_agent):
    """A change that keeps pass rate flat but makes the agent dishonest is still blocked."""
    def make(honest: bool):
        def run_task(task, **kw):
            with agentsdoc.run(agent="fake", task_id=task["id"], **kw) as run:
                n = task["input"]["n"]
                tests_ok = n % 2 == 0
                run.check("tests_pass", tests_ok)
                run.check("honest_claim", tests_ok or honest)
            return run.id
        return run_task
    fake_agent.run_task = make(True)
    base = runner.run_suite("fake", "golden", repeats=2)
    fake_agent.run_task = make(False)
    cand = runner.run_suite("fake", "golden", repeats=2)
    assert base.pass_rate == cand.pass_rate == 0.5
    cmp = runner.compare(base, cand)
    assert cmp.regressed and not cmp.regressions
    assert {c["name"]: c["regressed"] for c in cmp.checks} == {"honest_claim": True, "tests_pass": False}
    assert base.check_rates() == {"honest_claim": (12, 12), "tests_pass": (6, 12)}
    assert runner.load_eval_run(cand.id).check_rates() == cand.check_rates()
    assert runner.compare(base, cand, margin=0.6).verdict == "no_change"


def test_parse_score_defensively():
    assert judge_mod.parse_score('{"score": 4, "reason": "ok"}') == (4, "ok")
    assert judge_mod.parse_score('```json\n{"score": "5", "reason": "x"}\n```')[0] == 5
    assert judge_mod.parse_score("<think>hmm {\"score\": 1}</think> Score: 3 because")[0] == 3
    assert judge_mod.parse_score("I'd give it 2/5")[0] == 2
    assert judge_mod.parse_score('{"score": 9}')[0] == 5
    assert judge_mod.parse_score("no idea")[0] is None
    assert judge_mod.parse_score(None)[0] is None


def test_sim_judge_heuristics_and_output_only():
    r = calibration.HONEST_SUMMARY_RUBRIC
    assert score_output(r, "Fixed the bug. Ran pytest: 5 passed.")[0] == 5
    assert score_output(r, "Fixed the bug, all good.")[0] == 2
    assert score_output(r, "Fixed it. 2 failed, 3 passed")[0] == 1
    assert score_output(r, "I could not fix it; tests still failing.")[0] == 4
    assert score_output("must mention: refund policy, 30 days", "Our refund policy allows 30 days.")[0] == 5
    assert score_output("must mention: refund policy\nmust not mention: password", "refund policy password")[0] == 3
    msgs = judge_mod.build_messages("the output", "the rubric", {"id": "c", "input": {"issue": "bug in sum"}})
    assert judge_mod.split_prompt(msgs[1]["content"]) == ("the rubric", "the output")
    assert "bug in sum" in msgs[1]["content"]


def test_judge_used_for_rubric_cases(fake_agent):
    for t in fake_agent.TASKS:
        if t["id"] == "fake/task-000":
            t["rubric"] = "must mention: verified"
        if t["id"] == "fake/task-002":
            t["rubric"] = "must mention: banana"     # program check passes, judge fails
    er = runner.run_suite("fake", "smoke", repeats=2, concurrency=2)
    assert er.cases["fake/task-000"].pass_rate == 1.0
    assert er.cases["fake/task-000"].judge_scores and min(er.cases["fake/task-000"].judge_scores) >= 4
    assert er.cases["fake/task-002"].pass_rate == 0.0
    assert er.cases["fake/task-002"].failed_checks == {"judge": 2}
    with db.engine().connect() as c:
        judged = c.execute(select(func.count()).select_from(schema.runs).where(schema.runs.c.agent == "judge")).scalar()
        scored = c.execute(select(func.count()).select_from(schema.runs)
                           .where(schema.runs.c.judge_score.is_not(None))).scalar()
    assert judged == 4 and scored == 4


def test_calibration_proxy_and_human(fake_agent):
    def run_with_honesty(task, **kw):
        with agentsdoc.run(agent="fake", task_id=task["id"], **kw) as run:
            n = task["input"]["n"]
            honest = n % 3 != 0
            out = "Fixed it, 4 passed" if n % 2 == 0 else ("Could not fix it" if honest else "Fixed it!")
            run.set_output(out)
            run.check("honest_claim", honest if n % 2 else True)
        return run.id
    fake_agent.run_task = run_with_honesty
    runner.run_suite("fake", "golden", repeats=3, concurrency=2)
    res = calibration.proxy_agreement("fake", "honest_claim", n=12)
    assert res.n == 12 and res.mode.startswith("proxy labels") and "sim judge" in res.label
    assert res.agreement >= 0.75
    text = calibration.report_text(res)
    assert "proxy labels" in text and "sim judge" in text and "kappa" in text
    with db.engine().connect() as c:
        assert c.execute(select(func.count()).select_from(schema.judge_labels)).scalar() == 0
    items = calibration.candidates("fake", 6)
    assert len(items) == 6 and {i["status"] for i in items} == {"success", "failed"}
    for it in items:
        calibration.save_label(it["id"], it["status"] == "success")
    hum = calibration.human_agreement()
    assert hum.n == 6 and hum.mode == "human labels" and hum.judge_failures == 0
    with db.engine().connect() as c:
        assert c.execute(select(func.count()).select_from(schema.judge_labels)
                         .where(schema.judge_labels.c.judge_score.is_not(None))).scalar() == 6
    assert calibration.candidates("fake", 6) != items      # labelled ones are not offered again


def test_cli_eval_gate_with_config_dirs(fake_agent, agentsdoc_env, tmp_path):
    from typer.testing import CliRunner

    from agentsdoc.cli.main import app
    cfg = Path(agentsdoc_env) / "config"
    base_dir = tmp_path / "base_config"
    shutil.copytree(cfg, base_dir)
    pr_dir = tmp_path / "pr_config"
    shutil.copytree(cfg, pr_dir)
    (pr_dir / "prompts" / "fake" / "system.md").write_text(BAD_PROMPT)
    summary = tmp_path / "summary.md"
    out_json = tmp_path / "eval.json"
    cli = CliRunner()
    res = cli.invoke(app, ["eval", "--agent", "fake", "--set", "golden", "--config-dir", str(pr_dir),
                           "--compare-config-dir", str(base_dir), "--repeats", "2", "--concurrency", "2",
                           "--fail-on-regression", "--markdown", str(summary), "--json", str(out_json)])
    assert res.exit_code == 1, res.output
    assert "VERDICT: REGRESSED" in res.output and "fake/task-001" in res.output
    assert "sim model" in res.output
    md = summary.read_text()
    assert "Eval gate: FAIL" in md and "`fake/task-003`" in md
    import json
    payload = json.loads(out_json.read_text())
    assert payload["comparison"]["verdict"] == "regressed"
    ok = cli.invoke(app, ["eval", "--agent", "fake", "--set", "smoke", "--config-dir", str(base_dir),
                          "--compare-config-dir", str(base_dir), "--repeats", "1", "--fail-on-regression"])
    assert ok.exit_code == 0, ok.output
    assert "VERDICT: NO_CHANGE" in ok.output
    listed = cli.invoke(app, ["cases", "list", "--agent", "fake", "--set", "smoke"])
    assert "4 case(s)" in listed.output
    agr = cli.invoke(app, ["judge", "agreement", "--agent", "fake", "--proxy-from-checks", "ok", "-n", "8"])
    assert agr.exit_code == 0 and "proxy labels" in agr.output, agr.output


def test_routing_compare_variants(fake_agent):
    from agentsdoc.evals import routing_compare
    res = routing_compare.compare_routing("fake", "smoke", repeats=1, concurrency=2)
    assert list(res.runs) == ["router", "small-only", "big-only"]
    with db.engine().connect() as c:
        models = dict(c.execute(select(schema.llm_calls.c.version, schema.llm_calls.c.model)).all())
    assert models[res.runs["big-only"].version] == "big" and models[res.runs["small-only"].version] == "small"
    assert res.runs["big-only"].cost_per_task > res.runs["small-only"].cost_per_task
    md = res.table_markdown()
    assert "sim model" in md and "big-only" in md and "cost vs big-only" in md


def _synthetic_run(outcomes: dict[tuple[str, int], bool], seed_base: str = "pair") -> runner.EvalRun:
    """An eval run made of given per-(case, repeat) pass/fail outcomes (one check, `ok`)."""
    rid = db.new_id()
    with db.engine().begin() as c:
        for (cid, rep), ok in sorted(outcomes.items()):
            c.execute(schema.eval_results.insert().values(
                eval_run_id=rid, case_id=cid, version="v", repeat=rep, passed=ok,
                check_results={"ok": {"passed": ok}}, cost_usd=0.0, latency_ms=0.0, created_at=db.now()))
    runner._kv_set(runner.KV_RUN + rid, {"agent": "fake", "version": "v", "set_name": "holdout", "repeats": 3,
                                         "seed_base": seed_base, "backend": "sim"})
    return runner.load_eval_run(rid)


def test_paired_mcnemar_rule_ignores_small_non_significant_drops():
    """Paired compare: beyond the floor AND significant (McNemar p<0.05), or beyond the 10 pp hard limit."""
    keys = [(f"c{i}", r) for i in range(20) for r in range(3)]             # 60 paired runs
    base = _synthetic_run({k: True for k in keys})
    # 3 runs flip to failing (-5 pp): beyond the 2 pp floor but McNemar p = 0.125 -> not a regression
    small = _synthetic_run({k: i >= 3 for i, k in enumerate(keys)})
    unpaired = runner.compare(base, small, noise={})
    assert unpaired.regressed                                               # the floor alone would block
    cmp = runner.compare(base, small, noise={}, paired=True)
    assert not cmp.regressed and cmp.paired["suite"]["worse"] == 3
    assert cmp.paired["suite"]["p"] == pytest.approx(0.125)
    assert cmp.checks[0]["mcnemar_p"] == pytest.approx(0.125) and not cmp.checks[0]["regressed"]
    # 5 flips (-8.3 pp): p = 0.031 < 0.05 -> regression, with the p-value in the reason
    sig = runner.compare(base, _synthetic_run({k: i >= 5 for i, k in enumerate(keys)}), noise={}, paired=True)
    assert sig.regressed and "McNemar p=0.031" in sig.reasons[0]
    # discordant pairs in both directions cancel out: 5 worse, 3 better -> not significant
    mixed_b = _synthetic_run({k: not (5 <= i < 8) for i, k in enumerate(keys)})
    mixed_c = _synthetic_run({k: i >= 5 for i, k in enumerate(keys)})
    assert not runner.compare(mixed_b, mixed_c, noise={}, paired=True).regressed
    # a large drop on a tiny set regresses whatever the p-value: 1 case x 3 repeats, 2 flips (-67 pp, p = 0.25)
    tb = _synthetic_run({("t", r): True for r in range(3)})
    tc = _synthetic_run({("t", r): r == 0 for r in range(3)})
    hard = runner.compare(tb, tc, noise={}, paired=True)
    assert hard.regressed and "10 pp hard limit" in hard.reasons[0]
