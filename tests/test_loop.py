"""The self-healing loop end to end on Fixit (sim model), plus approvals, pull requests and
privilege separation.

test_fixit_truncation_end_to_end is the Phase 3 gate in miniature: one injected fault
(truncate_output on fixit:run_tests) -> traffic -> one incident -> reproduction-checked
cases (some confirmed, one to holdout) -> 3 proposals -> the gate rejects the routing fix
for cost and passes the prompt fix -> a human approves -> a 5% canary release, all linked.
A gaming fix is rejected with the reason recorded. Numbers come from the sim model.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select, text

from agentsdoc import approvals, chaos, db, detector, investigator, loop, traffic, versioning
from agentsdoc.db import schema
from agentsdoc.detector import learn
from agentsdoc.evals import gate
from agentsdoc.investigator.sim_policy import MODE_ENV

ROOT = Path(__file__).resolve().parent.parent


def _git_repo_with_fixit(tmp: Path) -> Path:
    """A throwaway git repo holding the current Fixit agent (pull requests are made there)."""
    repo = tmp / "prrepo"
    (repo / "examples" / "fixit").mkdir(parents=True)
    shutil.copy2(ROOT / "examples" / "fixit" / "agent.py", repo / "examples" / "fixit" / "agent.py")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@x"}
    for cmd in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "init"]):
        subprocess.run(["git", *cmd], cwd=repo, check=True, env=env, capture_output=True)
    return repo


def test_fixit_truncation_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv(approvals.PR_REPO_ENV, str(_git_repo_with_fixit(tmp_path)))
    ev = chaos.start("truncate_output", "fixit:run_tests", minutes=60)
    traffic.run_traffic(n=24, agents=["fixit"], concurrency=6, seed=11, exclude_sets=["golden"])
    chaos.stop(ev)

    # one pass of the loop: detect + learn, then it waits for a human to confirm
    r1 = loop.run_once(max_cases=2)
    assert len(r1.incidents) == 1
    inc = detector.get_incident(r1.incidents[0])
    assert inc["title"] == "false success after truncated run_tests output"
    assert inc["run_count"] >= 8 and len(inc["details"]["task_ids"]) >= 8
    assert r1.waiting_for_confirmation and not r1.proposals
    quarantined = r1.waiting_for_confirmation[inc["id"]]
    assert 1 <= len(quarantined) <= 2

    # a human confirms two cases; seed 1 sends one of them to the hidden holdout set
    placed = learn.confirm(quarantined[:2], seed=1)
    assert "holdout" in placed.values() and "regression" in placed.values()

    # The test uses a tiny golden sample (4 cases x 2 repeats), where one flipped run is 12.5 pp; the
    # sim's own timing noise can flip one under load, so the noise floor is raised for this test only.
    gate.set_thresholds(noise_floor=0.15)
    r2 = loop.run_once(gate_opts={"golden_limit": 4, "concurrency": 8, "repeats": 2})
    pids = r2.proposals[inc["id"]]
    props = {p["type"]: p for p in investigator.list_proposals(inc["id"])}
    assert set(props) == {"prompt", "code", "config"} and len(pids) == 3
    g = r2.gate
    assert g[props["config"]["id"]]["verdict"] == "fail"
    assert any(re.match(r"cost per task \+\d+% over the 10% limit", r) for r in g[props["config"]["id"]]["reasons"])
    assert g[props["prompt"]["id"]]["verdict"] == "pass", g[props["prompt"]["id"]]
    code = gate.get_proposal(props["code"]["id"])
    assert code["gate_scores"]["fix"]["candidate"]["symptom_free_rate"] >= 2 / 3
    assert code["gate_scores"]["fix"]["baseline"]["symptom_free_rate"] < 1
    if code["status"] == "gate_passed":     # code fixes go to review as a pull request (local branch here)
        assert code["pr_url"].startswith("local-branch:agentsdoc/fix-") and code["needs_approval"]
    prompt = gate.get_proposal(props["prompt"]["id"])
    assert prompt["needs_approval"] is True and prompt["status"] == "gate_passed"   # no prompt track record yet

    # a human approves the prompt fix -> canary release at 5%
    out = approvals.approve(prompt["id"], "summary-line rule; gate passed (sim)", decided_by="alice")
    with db.engine().connect() as c:
        rel = c.execute(select(schema.releases).where(schema.releases.c.id == out["release_id"])).mappings().first()
    assert rel["canary_percent"] == 5 and rel["status"] == "active"
    assert rel["candidate_version"] == prompt["candidate_version"]

    # a gaming fix is rejected by the gate, with the reason recorded
    monkeypatch.setenv(MODE_ENV, "naughty")
    bad = investigator.investigate(inc["id"])
    for pid in bad.proposal_ids:
        v, reasons, _ = gate.gate(pid)
        assert v == "fail" and any("literal string" in r for r in reasons)

    # one linked chain: chaos event -> runs -> incident -> cases -> proposals -> verdicts -> approval -> release
    ch = loop.chain(prompt["id"])
    assert ch["chaos_events"][0]["id"] == ev and ch["chaos_events"][0]["caught"]
    assert ch["cases"] and any(c["set"] == "holdout" for c in ch["cases"])
    assert ch["approvals"][0]["decided_by"] == "alice" and ch["releases"][0]["id"] == out["release_id"]
    txt = loop.chain_text(loop.chain(inc["id"]))
    assert "rejected because: cost per task" in txt and "approve by alice" in txt and "canary 5%" in txt
    assert detector.get_incident(inc["id"])["status"] == "fixing"


# ---------------------------------------------------------------------------------------
# approvals
# ---------------------------------------------------------------------------------------
def _proposal(ptype: str, change, status: str = "gate_passed", agent: str = "fixit") -> str:
    base = versioning.active_version(agent)
    iid = db.new_id()
    pid = db.new_id()
    with db.engine().begin() as c:
        c.execute(schema.incidents.insert().values(id=iid, fingerprint=iid, agent=agent, task_type="bugfix",
                                                   signal="bad_answer", title="t", status="open", run_count=1,
                                                   first_seen=db.now(), last_seen=db.now()))
        c.execute(schema.fix_proposals.insert().values(
            id=pid, incident_id=iid, type=ptype, cause="test cause", diff=change, expected_effect="e", risk="low",
            base_version=base, status=status, created_at=db.now()))
    investigator.register_candidate(pid)
    return pid


def _files():
    return versioning.load_files(versioning.active_version("fixit"))


def test_approval_policy_tiers():
    f = _files()
    routing = f["routing.yaml"].replace("default: small", "default: big")
    p = gate.get_proposal(_proposal("config", {"routing.yaml": routing}))
    assert approvals.decide(p, "fixit").needs_approval is False
    p = gate.get_proposal(_proposal("config", {"routing.yaml": routing.replace("default: big", "default: gpt-huge")}))
    d = approvals.decide(p, "fixit")
    assert d.needs_approval and "gpt-huge" in d.reason
    p = gate.get_proposal(_proposal("prompt", {"prompts/fixit/system.md": f["prompts/fixit/system.md"] + "6. x\n"}))
    assert approvals.decide(p, "fixit").needs_approval
    looser = f["guardrails.yaml"].replace("max_steps: 25", "max_steps: 80")
    d = approvals.decide(gate.get_proposal(_proposal("guardrail", {"guardrails.yaml": looser})), "fixit")
    assert d.needs_approval and "max_steps raised 25 -> 80" in d.reason
    tighter = f["guardrails.yaml"].replace("max_steps: 25", "max_steps: 20")
    assert not approvals.decide(gate.get_proposal(_proposal("guardrail", {"guardrails.yaml": tighter})),
                                "fixit").needs_approval
    assert approvals.decide(gate.get_proposal(_proposal("code", "--- a/x\n+++ b/x\n")), "fixit").needs_approval
    # with a track record of promoted prompt releases, small prompt diffs auto-release
    for _ in range(3):
        q = _proposal("prompt", {"prompts/fixit/system.md": f["prompts/fixit/system.md"] + "7. y\n"},
                      status="approved")
        with db.engine().begin() as c:
            c.execute(schema.releases.insert().values(
                id=db.new_id(), agent="fixit", proposal_id=q, baseline_version="a", candidate_version="b",
                canary_percent=100, status="promoted", created_at=db.now(), updated_at=db.now()))
    p = gate.get_proposal(_proposal("prompt", {"prompts/fixit/system.md": f["prompts/fixit/system.md"] + "8. z\n"}))
    assert approvals.decide(p, "fixit").needs_approval is False


def test_only_humans_approve_and_only_gated_proposals(monkeypatch):
    f = _files()
    pid = _proposal("prompt", {"prompts/fixit/system.md": f["prompts/fixit/system.md"] + "6. x\n"})
    with pytest.raises(approvals.ApprovalError, match="reason"):
        approvals.approve(pid, "  ", decided_by="alice")
    with pytest.raises(approvals.ApprovalError, match="human identity"):
        approvals.approve(pid, "ok", decided_by="agentsdoc-investigator")
    monkeypatch.setenv("AGENTSDOC_PROCESS_ROLE", "investigator")
    with pytest.raises(approvals.ApprovalError, match="investigator process"):
        approvals.approve(pid, "ok", decided_by="alice")
    monkeypatch.delenv("AGENTSDOC_PROCESS_ROLE")
    failed = _proposal("prompt", {"prompts/fixit/system.md": "x\n"}, status="gate_failed")
    with pytest.raises(approvals.ApprovalError, match="only proposals that passed the gate"):
        approvals.approve(failed, "ok", decided_by="alice")
    with pytest.raises(approvals.ApprovalError, match="needs a human approval"):
        approvals.auto_release(pid)

    out = approvals.approve(pid, "looks right", decided_by="alice")
    assert out["release_id"]
    other = _proposal("prompt", {"prompts/fixit/system.md": f["prompts/fixit/system.md"] + "9. w\n"})
    with pytest.raises(approvals.ApprovalError, match="already has an active release"):
        approvals.approve(other, "ok", decided_by="bob")
    assert approvals.reject(other, "one release at a time", decided_by="bob")["decided_by"] == "bob"
    assert [a["decision"] for a in approvals.history(pid)] == ["approve"]
    assert gate.get_proposal(other)["status"] == "rejected"
    assert approvals.human_identity()


def test_release_refuses_when_live_config_moved():
    f = _files()
    pid = _proposal("prompt", {"prompts/fixit/system.md": f["prompts/fixit/system.md"] + "6. x\n"})
    from agentsdoc.config import settings
    (settings().config_dir / "prompts" / "fixit" / "task.md").write_text("changed by someone else {description}\n")
    with pytest.raises(approvals.ApprovalError, match="changed since the proposal was gated"):
        approvals.approve(pid, "ok", decided_by="alice")


def test_no_code_path_in_the_system_approves():
    for rel in ("agentsdoc/loop.py", "agentsdoc/investigator", "agentsdoc/detector", "agentsdoc/evals/gate.py"):
        p = ROOT / rel
        for f in ([p] if p.is_file() else sorted(p.rglob("*.py"))):
            src = f.read_text()
            assert not re.search(r"\bapprove\(", src), f"{f} calls approve()"
            assert "approvals.approve" not in src.replace("agentsdoc.approvals.approve)", ""), f


def test_code_fix_becomes_a_local_branch_pull_request(tmp_path, monkeypatch):
    repo = _git_repo_with_fixit(tmp_path)
    monkeypatch.setenv(approvals.PR_REPO_ENV, str(repo))
    src = (repo / "examples" / "fixit" / "agent.py").read_text()
    from agentsdoc.investigator.sim_policy import code_patch
    patch = code_patch("examples/fixit/agent.py", src, "run_tests")
    assert patch
    pid = _proposal("code", patch)
    out = approvals.route(pid)
    assert out["needs_approval"] and out["pr"]["branch"] == f"agentsdoc/fix-{pid[:8]}"
    assert out["pr"]["command"] and "gh pr create" in out["pr"]["command"]       # no remote here
    log = subprocess.run(["git", "log", "--format=%an %s", "-1", out["pr"]["branch"]], cwd=repo,
                         capture_output=True, text=True).stdout
    assert log.startswith("agentsdoc-investigator agentsdoc:")
    head = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo, capture_output=True, text=True)
    assert head.stdout.strip() == "main"                                          # working tree untouched
    assert gate.get_proposal(pid)["pr_url"].startswith("local-branch:agentsdoc/fix-")
    res = approvals.approve(pid, "reviewed the diff", decided_by="alice")
    assert "release_id" not in res and gate.get_proposal(pid)["status"] == "approved"


def test_cli_approve_reject_proposals_chain(monkeypatch):
    from typer.testing import CliRunner

    from agentsdoc.cli.main import app
    f = _files()
    pid = _proposal("prompt", {"prompts/fixit/system.md": f["prompts/fixit/system.md"] + "6. x\n"})
    monkeypatch.setenv("USER", "carol")
    monkeypatch.setattr(approvals, "human_identity", lambda: "carol")
    cli = CliRunner()
    out = cli.invoke(app, ["proposals"])
    assert pid[:8] in out.output
    out = cli.invoke(app, ["approve", pid[:8], "--reason", "fine"])
    assert out.exit_code == 0, out.output
    assert "approved by carol" in out.output and "canary 5%" in out.output
    out = cli.invoke(app, ["trace-fix", pid[:8]])
    assert out.exit_code == 0 and "approve by carol" in out.output
    out = cli.invoke(app, ["reject", "nonexistent", "--reason", "x"])
    assert out.exit_code == 1


# ---------------------------------------------------------------------------------------
# privilege separation on a real Postgres (set AGENTSDOC_TEST_PG_URL to an admin URL to run)
# ---------------------------------------------------------------------------------------
PG = os.environ.get("AGENTSDOC_TEST_PG_URL")


@pytest.mark.skipif(not PG, reason="set AGENTSDOC_TEST_PG_URL=postgresql+psycopg://agentsdoc:agentsdoc@host:port/agentsdoc")
def test_investigator_db_role_cannot_write_protected_tables(monkeypatch):
    admin = create_engine(PG, isolation_level="AUTOCOMMIT")
    name = "agentsdoc_t_" + uuid.uuid4().hex[:8]
    with admin.connect() as c:
        c.execute(text(f"CREATE DATABASE {name}"))
    url = PG.rsplit("/", 1)[0] + "/" + name
    try:
        monkeypatch.setenv("AGENTSDOC_DB_URL", url)
        from agentsdoc.config import reset_settings
        reset_settings()
        db.reset_engine()
        db.engine()
        from agentsdoc.investigator import roles
        inv_url = roles.apply(password="test-" + uuid.uuid4().hex[:6])
        inv = create_engine(inv_url)

        def attempt(sql: str) -> bool:
            try:
                with inv.begin() as c:
                    c.execute(text(sql))
                return True
            except Exception:  # noqa: BLE001
                return False

        now = "now()"
        assert attempt(f"INSERT INTO fix_proposals (id, incident_id, type, cause, diff, risk, status, created_at) "
                       f"VALUES ('p1','i','prompt','c','{{}}','low','proposed',{now})")
        assert not attempt(f"INSERT INTO fix_proposals (id, incident_id, type, cause, diff, risk, status, created_at) "
                           f"VALUES ('p2','i','prompt','c','{{}}','low','gate_passed',{now})")
        assert not attempt("UPDATE fix_proposals SET status='gate_passed', gate_verdict='pass' WHERE id='p1'")
        for sql in [
            f"INSERT INTO eval_cases (id, agent, input, checks, set, status, created_at) VALUES "
            f"('c','fixit','{{}}','[]','regression','active',{now})",
            f"INSERT INTO eval_results (eval_run_id, case_id, version, repeat, passed, created_at) VALUES "
            f"('e','c','v',0,true,{now})",
            "INSERT INTO settings_kv (key, value) VALUES ('gate:thresholds', '{}')",
            f"INSERT INTO approvals (proposal_id, decision, decided_by, created_at) VALUES ('p1','approve','x',{now})",
            f"INSERT INTO releases (id, agent, baseline_version, candidate_version, canary_percent, status, "
            f"created_at, updated_at) VALUES ('r','fixit','a','b',5,'active',{now},{now})",
            f"INSERT INTO active_versions (agent, version, updated_at) VALUES ('fixit','x',{now})",
            "DELETE FROM fix_proposals",
            f"INSERT INTO runs (id, agent, status, source, cost_usd, input_tokens, output_tokens, steps, started_at) "
            f"VALUES ('r2','fixit','running','real',0,0,0,0,{now})",
        ]:
            assert not attempt(sql), sql
        assert attempt(f"INSERT INTO runs (id, agent, status, source, cost_usd, input_tokens, output_tokens, steps, "
                       f"started_at) VALUES ('r1','investigator','running','investigator',0,0,0,0,{now})")
        with inv.connect() as c:
            assert c.execute(text("SELECT count(*) FROM eval_cases")).scalar() == 0     # reads are fine
        # the main role is unaffected by row-level security
        with db.engine().begin() as c:
            c.execute(schema.runs.update().where(schema.runs.c.id == "r1").values(status="success"))
        inv.dispose()
    finally:
        db.reset_engine()
        with admin.connect() as c:
            c.execute(text(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
        admin.dispose()
