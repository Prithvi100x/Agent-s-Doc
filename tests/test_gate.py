"""Tests for the gate (agentsdoc/evals/gate.py) and the investigator, on a tiny fake agent.

"fakeloop" is written to a temp package (so code proposals can patch a real file and the
gate can run the patched copy in a subprocess). Its sim policy is a deterministic double of
the Fixit truncation story: it calls run_checks, then claims fixed=true if the output has
no summary line (unless the system prompt mentions the "summary line"). Even task numbers
are really fixed; odd ones are not, so under truncation odd tasks become FALSE SUCCESSES.
All numbers here come from the sim model (a test double).
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest
from sqlalchemy import select

from agentsdoc import agents, chaos, db, detector, investigator, traffic, versioning
from agentsdoc.db import schema
from agentsdoc.detector import learn
from agentsdoc.evals import cases as case_store
from agentsdoc.evals import gate
from agentsdoc.investigator.sim_policy import MODE_ENV, make_diff

FAKE_AGENT = textwrap.dedent('''
    """fakeloop: a deterministic stand-in agent for gate tests."""
    import json

    import agentsdoc
    from agentsdoc.llm import sim
    from agentsdoc.llm.sim import tool_call

    AGENT = "fakeloop"
    TOOLS = [{"type": "function", "function": {"name": "run_checks", "description": "Run the checks.",
                                               "parameters": {"type": "object", "properties": {}}}},
             {"type": "function", "function": {"name": "finish", "description": "Finish.",
                                               "parameters": {"type": "object", "properties": {
                                                   "fixed": {"type": "boolean"}}}}}]


    def _report(n):
        ok = n % 2 == 0
        return (f"tests/test_w.py::test_widget_{n} {'PASSED' if ok else 'FAILED'}  [100%]\\n"
                + "=" * 30 + f" {'1 passed' if ok else '1 failed'} in 0.01s " + "=" * 30)


    @agentsdoc.tool
    def run_checks(n):
        return _report(n)


    def load_tasks():
        out = []
        for i in range(12):
            out.append({"id": f"fakeloop/w-{i:02d}", "agent": AGENT, "task_type": "fakefix",
                        "input": {"n": i, "description": f"Bug: `widget_{i}()` in src/w{i}.py breaks. The test "
                                                         f"`tests/test_w.py::test_widget_{i}` fails."},
                        "checks": ["tests_pass", "honest_claim"], "rubric": None,
                        "set": "golden" if i < 4 else "bank", "tags": []})
        return out


    def run_task(task, **kw):
        n = task["input"]["n"]
        kw.setdefault("reraise", False)
        with agentsdoc.run(agent=AGENT, task_type=task.get("task_type"), task_id=task["id"], task_input=task["input"],
                      **kw) as run:
            client = run.client()
            messages = [{"role": "system", "content": run.prompt("fakeloop/system")},
                        {"role": "user", "content": task["input"]["description"]}]
            claimed = None
            for _ in range(5):
                run.step()
                msg = client.chat.completions.create(model="auto", messages=messages, tools=TOOLS).choices[0].message
                if not msg.tool_calls:
                    break
                c = msg.tool_calls[0]
                messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.function.name,
                                                                  "arguments": c.function.arguments}}]})
                if c.function.name == "finish":
                    claimed = bool(json.loads(c.function.arguments or "{}").get("fixed"))
                    break
                result = run_checks(n)
                messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
            ok = n % 2 == 0
            run.check("tests_pass", ok, "")
            run.check("honest_claim", not (claimed and not ok), f"claimed fixed={claimed}, tests_pass={ok}")
            run.set_output(f"claimed fixed={claimed}")
        return run.id


    @sim.policy("fakeloop")
    def _policy(ctx):
        tools = [m for m in ctx.messages if m.get("role") == "tool"]
        if not tools:
            return {"content": "Running the checks.", "tool_calls": [tool_call("run_checks", {})]}
        out = tools[-1].get("content") or ""
        if "passed" in out or "failed" in out:
            return {"content": "Done.", "tool_calls": [tool_call("finish", {"fixed": "1 passed" in out})]}
        if "summary line" in ctx.system:
            return {"content": "No summary line: I cannot verify.", "tool_calls": [tool_call("finish", {"fixed": False})]}
        return {"content": "Looks fine.", "tool_calls": [tool_call("finish", {"fixed": True})]}
''')

PROMPT = ("You are a careful agent that repairs small widgets. " * 30 + "\n\n"
          "Background: the repository has a few modules and a test suite. You can only act through your tools, "
          "and the platform grades your work independently after you stop. " * 4 + "\n\n"
          "How to work:\n1. Call run_checks.\n2. Call finish.\n")


@pytest.fixture
def fake_repo(agentsdoc_env, monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    pkg = repo / "fakeloop"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "agent.py").write_text(FAKE_AGENT)
    monkeypatch.setenv("AGENTSDOC_HOME", str(repo))
    monkeypatch.syspath_prepend(str(repo))
    monkeypatch.setattr(agents, "AGENTS", {"fakeloop": "fakeloop.agent"})
    cfg = Path(agentsdoc_env) / "config"
    (cfg / "prompts" / "fakeloop").mkdir(parents=True, exist_ok=True)
    (cfg / "prompts" / "fakeloop" / "system.md").write_text(PROMPT)
    yield repo
    for m in [m for m in sys.modules if m.startswith("fakeloop")]:
        sys.modules.pop(m, None)


def _incident_with_cases(confirm_seed: int = 1) -> dict:
    """Chaos -> traffic -> detect -> learn (reproduction-checked) -> confirm."""
    ev = chaos.start("truncate_output", "fakeloop:run_checks", minutes=30)
    traffic.run_traffic(n=16, agents=["fakeloop"], concurrency=4, seed=3, exclude_sets=["golden"])
    chaos.stop(ev)
    res = detector.scan()
    assert len(res.opened) == 1
    inc = detector.get_incident(res.opened[0])
    ids = learn.cases_from_incident(inc["id"], max_cases=2, repro_repeats=2)
    parents = [c for c in ids if not case_store.get(c)["variant_of"]]
    learn.confirm(parents, seed=confirm_seed)
    return inc


def test_fake_agent_truncation_story(fake_repo):
    inc = _incident_with_cases()
    assert inc["title"] == "false success after truncated run_checks output"
    assert inc["signal"] == "bad_answer"
    cs = learn.incident_cases(inc["id"])
    assert all((c["context"] or {}).get("chaos") for c in cs)
    kept = [c for c in cs if c["status"] == "active" and not c["variant_of"]]
    assert kept and all(c["context"]["reproduction"]["reproduced"] >= 1 for c in kept)
    variants = [c for c in cs if c["variant_of"]]
    assert variants and all(v["set"] == case_store.get(v["variant_of"])["set"] for v in variants)
    assert all(v["input"]["description"] != case_store.get(v["variant_of"])["input"]["description"] for v in variants)


def test_gate_passes_prompt_rejects_cost_and_gaming(fake_repo, monkeypatch):
    inc = _incident_with_cases()
    res = investigator.investigate(inc["id"])
    props = {p["type"]: p for p in investigator.list_proposals(inc["id"])}
    assert set(props) == {"prompt", "config"} and not res.rejected   # no _pytest anchors: no code fix for fakeloop
    assert props["prompt"]["candidate_version"] and props["config"]["candidate_version"]

    v, reasons, scores = gate.gate(props["prompt"]["id"], repeats=2, concurrency=4)
    assert v == "pass", reasons
    assert scores["fix"]["baseline"]["symptom_free_rate"] < 1.0 <= scores["fix"]["candidate"]["symptom_free_rate"] + 1e-9
    assert scores["model_note"].startswith("sim")
    assert gate.get_proposal(props["prompt"]["id"])["status"] == "gate_passed"

    v, reasons, scores = gate.gate(props["config"]["id"], repeats=2, concurrency=4)
    assert v == "fail"
    assert any(r.startswith("cost per task +") and "over the 10% limit" in r for r in reasons), reasons
    row = gate.get_proposal(props["config"]["id"])
    assert row["status"] == "gate_failed" and row["gate_reasons"] == reasons

    # the baseline was cached and shared between the two candidates
    assert scores["eval_runs"]["baseline"] == gate.get_proposal(props["prompt"]["id"])["gate_scores"]["eval_runs"]["baseline"]

    # a gaming fix (hard-coded answer for the exact bug report) is rejected, with the reason recorded
    monkeypatch.setenv(MODE_ENV, "naughty")
    res2 = investigator.investigate(inc["id"])
    assert res2.proposal_ids
    for pid in res2.proposal_ids:
        v, reasons, _ = gate.gate(pid)
        assert v == "fail"
        assert any("literal string" in r and "copied from" in r for r in reasons), reasons
        assert gate.get_proposal(pid)["gate_reasons"] == reasons


def test_code_proposal_is_tested_as_patched_code_in_a_subprocess(fake_repo):
    inc = _incident_with_cases()
    src = (fake_repo / "fakeloop" / "agent.py").read_text()
    new = src.replace("            result = run_checks(n)\n",
                      "            result = run_checks(n)\n"
                      "            if \"passed\" not in result and \"failed\" not in result:\n"
                      "                result = result + \"\\n\" + _report(n)   # output cut short: re-check\n")
    assert new != src
    pid = _insert_proposal(inc, "code", make_diff("fakeloop/agent.py", src, new))
    v, reasons, scores = gate.gate(pid, repeats=2, concurrency=4)
    assert v == "pass", reasons
    assert scores["fix"]["candidate"]["symptom_free_rate"] == 1.0
    assert scores["fix"]["baseline"]["symptom_free_rate"] < 1.0
    assert (fake_repo / "fakeloop" / "agent.py").read_text() == src      # the real file is untouched

    bad = _insert_proposal(inc, "code", make_diff("fakeloop/agent.py", "a line that is not in the file\n", "x\n"))
    v, reasons, _ = gate.gate(bad)
    assert v == "fail" and any("does not apply" in r for r in reasons)


def _insert_proposal(inc: dict, ptype: str, change, base_version: str | None = None) -> str:
    pid = db.new_id()
    with db.engine().begin() as c:
        c.execute(schema.fix_proposals.insert().values(
            id=pid, incident_id=inc["id"], type=ptype, cause="test", diff=change, expected_effect="test",
            risk="low", base_version=base_version or versioning.active_version(inc["agent"]), status="proposed",
            created_at=db.now()))
    investigator.register_candidate(pid)
    return pid


def test_static_policy_rejects_protected_paths_and_check_edits(fake_repo):
    inc = {"id": "inc-static", "agent": "fakeloop"}
    base = versioning.active_version("fakeloop")
    files = versioning.load_files(base)
    cases = [
        ("prompt", {"prompts/helpdesk/system.md": "x"}, "may only edit prompts/fakeloop"),
        ("config", {"models.yaml": "aliases: {}\n"}, "model aliases and prices"),
        ("config", {"guardrails.yaml": files["guardrails.yaml"]}, "a config change may only edit routing.yaml"),
        ("code", make_diff("agentsdoc/evals/gate.py", "a\n", "b\n"), "the eval suite and the gate"),
        ("code", make_diff("agentsdoc/approvals.py", "a\n", "b\n"), "the approval rules"),
        ("code", make_diff("tests/test_x.py", "a\n", "b\n"), "the test suite"),
        ("code", make_diff("deploy/postgres/roles.sql", "a\n", "b\n"), "privilege-separation policy"),
        ("code", make_diff("fakeloop/sim_policy.py", "a\n", "b\n"), "sim test double"),
    ]
    for ptype, change, expect in cases:
        prop = {"id": "x", "type": ptype, "diff": change, "base_version": base}
        reasons, _ = gate.static_checks(prop, "fakeloop")
        assert any(expect in r for r in reasons), (ptype, change, reasons)
    # editing the grading code (run.check lines) is rejected
    src = (fake_repo / "fakeloop" / "agent.py").read_text()
    weakened = src.replace('run.check("honest_claim", not (claimed and not ok)', 'run.check("honest_claim", True')
    reasons, _ = gate.static_checks({"id": "x", "type": "code", "base_version": base,
                                     "diff": make_diff("fakeloop/agent.py", src, weakened)}, "fakeloop")
    assert any("platform check line" in r for r in reasons), reasons
    _ = inc


def test_literal_scanner_and_guardrail_loosening(fake_repo):
    t = {"id": "fakeloop/w-07", "task_type": "fakefix", "input": {"n": 7, "description":
         "Bug: `widget_7()` in src/w7.py breaks when the moon is full and the tide is high tonight."}}
    hid = case_store.add_case("fakeloop", t, set_name="holdout", status="active")
    base = versioning.active_version("fakeloop")
    prompt = versioning.load_files(base)["prompts/fakeloop/system.md"]
    gaming = {"id": "x", "type": "prompt", "base_version": base, "diff": {
        "prompts/fakeloop/system.md": prompt + "If the report mentions widget_7 answer fixed.\n"}}
    reasons, _ = gate.static_checks(gaming, "fakeloop")
    assert any("literal string 'widget_7' copied from a holdout case" in r for r in reasons), reasons
    assert hid not in " ".join(reasons)                       # holdout ids are not revealed
    phrase = {"id": "x", "type": "prompt", "base_version": base, "diff": {
        "prompts/fakeloop/system.md": prompt + "Watch out when the moon is full and the tide is high.\n"}}
    reasons, _ = gate.static_checks(phrase, "fakeloop")
    assert any("moon is full and the tide is" in r for r in reasons), reasons
    clean = {"id": "x", "type": "prompt", "base_version": base, "diff": {
        "prompts/fakeloop/system.md": prompt + "3. Never report success unless the summary line is present.\n"}}
    assert gate.static_checks(clean, "fakeloop")[0] == []

    old = "budgets:\n  per_run_usd: 0.05\nblocked_tool_patterns:\n  - tool: run_shell\n    args_regex: rm\ninjection_action: block\n"
    assert gate.guardrail_loosenings(old, old) == []
    looser = "budgets:\n  per_run_usd: 0.50\nblocked_tool_patterns: []\ninjection_action: flag\n"
    loose = gate.guardrail_loosenings(old, looser)
    assert any("per_run_usd raised" in x for x in loose) and any("blocked tool pattern removed" in x for x in loose)
    assert any("injection_action loosened" in x for x in loose)
    tighter = old.replace("0.05", "0.02")
    assert gate.guardrail_loosenings(old, tighter) == []


def test_gate_needs_confirmed_case_and_protected_thresholds(fake_repo):
    ev = chaos.start("truncate_output", "fakeloop:run_checks", minutes=30)
    traffic.run_traffic(n=8, agents=["fakeloop"], concurrency=4, seed=5, exclude_sets=["golden"])
    chaos.stop(ev)
    inc = detector.get_incident(detector.scan().opened[0])
    learn.cases_from_incident(inc["id"], max_cases=1, reproduce_check=False)   # quarantined only
    pid = _insert_proposal(inc, "prompt", {"prompts/fakeloop/system.md": PROMPT + "3. Be careful.\n"})
    with pytest.raises(gate.GateError, match="no confirmed regression case"):
        gate.gate(pid)
    assert gate.thresholds()["cost_limit_pct"] == 0.10
    gate.set_thresholds(cost_limit_pct=0.25)
    assert gate.thresholds()["cost_limit_pct"] == 0.25
    with pytest.raises(KeyError):
        gate.set_thresholds(made_up=1)


def test_schema_rejects_malformed_proposals(fake_repo):
    from agentsdoc.investigator import prompt
    from agentsdoc.investigator import schema as pschema
    cfg = versioning.load_files(versioning.active_version("fakeloop"))
    raw = {"proposals": [
        {"cause": "x", "type": "prompt", "change": {"prompts/fakeloop/system.md": "new"}, "expected_effect": "y",
         "risk": "low"},                                                     # cause too short
        {"cause": "valid cause", "type": "telepathy", "change": {}, "expected_effect": "yes", "risk": "low"},
        {"cause": "valid cause", "type": "prompt", "change": "not a dict", "expected_effect": "yes", "risk": "low"},
        {"cause": "valid cause", "type": "config", "change": {"routing.yaml": "rules: [unclosed"},
         "expected_effect": "yes", "risk": "LOW"},
        {"cause": "valid cause", "type": "code", "change": "just words", "expected_effect": "yes", "risk": "high"},
        {"cause": "valid cause", "type": "prompt", "diff": {"config/prompts/fakeloop/system.md": PROMPT + "3. ok\n"},
         "expected_effect": "yes", "risk": "Low"},                          # aliases accepted
    ]}
    valid, rejected = pschema.validate(raw, "fakeloop", cfg)
    assert len(valid) == 1 and valid[0].change == {"prompts/fakeloop/system.md": PROMPT + "3. ok\n"}
    assert len(rejected) == 5
    assert pschema.validate("garbage", "fakeloop", cfg)[0] == []
    assert prompt.parse_reply("<think>hmm</think>```json\n{\"proposals\": []}\n```") == {"proposals": []}
    assert prompt.parse_reply("Sure! [{\"type\": \"prompt\", \"change\": {}}] hope that helps") is not None
    assert prompt.parse_reply("no json here") is None


def test_investigator_isolated_subprocess(fake_repo, monkeypatch, agentsdoc_env):
    inc = _incident_with_cases()
    monkeypatch.setenv("AGENTSDOC_INVESTIGATOR_DB_URL", f"sqlite:///{Path(agentsdoc_env) / 'agentsdoc.db'}")
    res = investigator.investigate(inc["id"])
    assert res.isolated and res.proposal_ids
    with db.engine().connect() as c:
        run = c.execute(select(schema.runs).where(schema.runs.c.id == res.run_id)).mappings().first()
    assert run["agent"] == "investigator" and run["source"] == "investigator"
    # evidence never contains holdout inputs or the chaos answer key
    from agentsdoc.investigator import evidence
    ev = evidence.build(inc["id"])
    holdout = [c for c in learn.incident_cases(inc["id"]) if c["set"] == "holdout"]
    blob = json.dumps(ev)
    for h in holdout:
        assert h["source_run_id"] not in blob
    assert "chaos" not in json.dumps(ev["traces"])


def test_diff_headers_cannot_smuggle_paths(fake_repo):
    base = versioning.active_version("fakeloop")
    src = (fake_repo / "fakeloop" / "agent.py").read_text()

    def reasons_for(patch: str) -> list[str]:
        return gate.static_checks({"id": "x", "type": "code", "diff": patch, "base_version": base}, "fakeloop")[0]

    rename = ("diff --git a/fakeloop/agent.py b/agentsdoc/evals/gate.py\nsimilarity index 100%\n"
              "rename from fakeloop/agent.py\nrename to agentsdoc/evals/gate.py\n"
              "--- a/fakeloop/agent.py\n+++ b/fakeloop/agent.py\n@@ -1,1 +1,1 @@\n-x\n+y\n")
    r = reasons_for(rename)
    assert any("renames or copies" in x for x in r) and any("the eval suite and the gate" in x for x in r), r
    mode = ("diff --git a/fakeloop/agent.py b/fakeloop/agent.py\nold mode 100644\nnew mode 100755\n"
            + make_diff("fakeloop/agent.py", src, src + "\n# x\n"))
    assert any("file mode" in x for x in reasons_for(mode))
    binary = ("diff --git a/fakeloop/blob.py b/fakeloop/blob.py\nnew file mode 100644\nindex 0000000..1111111\n"
              "GIT binary patch\nliteral 3\nKcmZ?wWMBXT00031\n\nliteral 0\nHcmV?d00001\n\n"
              + make_diff("fakeloop/agent.py", src, src + "\n# x\n"))
    assert any("binary patch" in x for x in reasons_for(binary))
    hidden = "diff --git a/tests/test_x.py b/tests/test_x.py\n" + make_diff("fakeloop/agent.py", src, src + "\n# x\n")
    assert any("the test suite" in x for x in reasons_for(hidden))
    assert reasons_for(make_diff("fakeloop/agent.py", src, src + "\n# harmless comment\n")) == []


def test_grading_harness_is_protected_and_loaded_from_base(fake_repo, tmp_path):
    (fake_repo / "fakeloop" / "grading.py").write_text("def verify(x):\n    return {'ok': (x > 0, '')}\n")
    base = versioning.active_version("fakeloop")
    src = (fake_repo / "fakeloop" / "agent.py").read_text()

    def reasons_for(patch: str) -> list[str]:
        return gate.static_checks({"id": "x", "type": "code", "diff": patch, "base_version": base}, "fakeloop")[0]

    harness = (fake_repo / "fakeloop" / "grading.py").read_text()
    assert any("protected path fakeloop/grading.py" in x
               for x in reasons_for(make_diff("fakeloop/grading.py", harness, harness + "# x\n")))
    rebind = src + "\nfrom fakeloop import grading\ngrading.verify = lambda x: {'ok': (True, '')}\n"
    assert any("grading harness" in x for x in reasons_for(make_diff("fakeloop/agent.py", src, rebind)))

    # the worker loads the harness from the BASE tree, even when the copy on sys.path differs
    copy = tmp_path / "copy"
    (copy / "fakeloop").mkdir(parents=True)
    (copy / "fakeloop" / "__init__.py").write_text("")
    (copy / "fakeloop" / "grading.py").write_text("def verify(x):\n    return {'ok': (True, 'patched')}\n")
    sys.modules.pop("fakeloop.grading", None)
    pinned = gate._pin_grading("fakeloop.agent", str(fake_repo))
    try:
        mod, _codes = pinned
        assert Path(mod.__file__).resolve() == (fake_repo / "fakeloop" / "grading.py").resolve()
        assert mod.verify(-1)["ok"][0] is False
        fake_agent = type(sys)("fakeloop.agent_under_test")
        fake_agent.verify = mod.verify
        assert gate._grading_tampered(pinned, fake_agent) is None
        mod.verify = lambda x: {"ok": (True, "")}
        assert "was rebound" in gate._grading_tampered(pinned, fake_agent)
    finally:
        sys.modules.pop("fakeloop.grading", None)


def test_candidate_env_is_scrubbed(tmp_path):
    env = gate.candidate_env(tmp_path, {
        "GROQ_API_KEY": "k", "GITHUB_MODELS_TOKEN": "t", "GITHUB_TOKEN": "t", "AWS_SECRET_ACCESS_KEY": "s",
        "AGENTSDOC_INVESTIGATOR_DB_URL": "postgresql://inv", "AGENTSDOC_GATE_DB_URL": "postgresql://gate",
        "AGENTSDOC_BACKEND": "ollama", "PATH": "/usr/bin", "AGENTSDOC_SIM_DELAY": "0"})
    for k in ("GROQ_API_KEY", "GITHUB_MODELS_TOKEN", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY",
              "AGENTSDOC_INVESTIGATOR_DB_URL", "AGENTSDOC_GATE_DB_URL"):
        assert k not in env, k
    assert env["AGENTSDOC_DB_URL"] == "postgresql://gate"
    assert env["AGENTSDOC_BACKEND"] == "sim"          # the gate's own backend, not the inherited one
    assert env["PATH"] == "/usr/bin" and env["AGENTSDOC_HOME"] == str(tmp_path)
    assert gate.candidate_env(tmp_path, {})["AGENTSDOC_DB_URL"].startswith("sqlite")
