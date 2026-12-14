"""Durable runs (agentsdoc.durable + examples/fixit/durable.py), including the Phase 3 gate item:
killing an agent mid-task and restarting it resumes from the last finished step.

All model numbers here come from the sim model (a deterministic test double), not a real LLM.
"""
from __future__ import annotations

import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from sqlalchemy import func, select

from agentsdoc import db, durable
from agentsdoc.db import schema

ROOT = Path(__file__).resolve().parent.parent
TASK = "fixit/bank-002"
SEED = "7"


@pytest.fixture(autouse=True)
def durable_env(agentsdoc_env, monkeypatch):
    monkeypatch.setenv("AGENTSDOC_DURABLE_DIR", str(agentsdoc_env / "durable-state"))
    monkeypatch.delenv("AGENTSDOC_DURABLE", raising=False)
    monkeypatch.delenv("AGENTSDOC_DURABLE_DB_URL", raising=False)
    durable.enable(None)  # back to the env default
    yield
    durable.shutdown()
    durable.enable(None)
    durable._explicit = None


# --------------------------------------------------------------------------- unit level
def test_enabled_is_opt_in(monkeypatch):
    durable._explicit = None
    assert not durable.enabled()
    monkeypatch.setenv("AGENTSDOC_DURABLE", "1")
    assert durable.enabled()
    durable.enable(False)
    assert not durable.enabled()
    durable.enable()
    monkeypatch.setenv("AGENTSDOC_DURABLE", "0")
    assert durable.enabled()


def test_call_and_run_are_plain_outside_a_workflow():
    calls = []
    assert durable.call("x", lambda a, b=0: calls.append(a) or a + b, 2, b=3) == 5
    assert calls == [2]
    with durable.run(agent="fixit", task_id="t") as r:
        r.set_output("ok")
    with db.engine().connect() as c:
        assert c.execute(select(schema.runs.c.status).where(schema.runs.c.id == r.id)).scalar() == "success"
        assert c.execute(select(func.count()).select_from(schema.durable_runs)).scalar() == 0


def test_system_db_url_follows_agentsdoc_db(agentsdoc_env, monkeypatch):
    assert durable.system_db_url() == f"sqlite:///{agentsdoc_env / 'agentsdoc.db'}.dbos.sqlite"
    monkeypatch.setenv("AGENTSDOC_DURABLE_DB_URL", "postgresql://u:p@h/x")
    assert durable.system_db_url() == "postgresql://u:p@h/x"
    monkeypatch.delenv("AGENTSDOC_DURABLE_DB_URL")
    from agentsdoc.config import reset_settings
    monkeypatch.setenv("AGENTSDOC_DB_URL", "postgresql+psycopg://agentsdoc:agentsdoc@localhost:5432/agentsdoc")
    reset_settings()
    assert durable.system_db_url() == "postgresql+psycopg://agentsdoc:agentsdoc@localhost:5432/agentsdoc"


def test_resume_flag_continues_the_same_runs_row():
    from agentsdoc.sdk import core
    with pytest.raises(RuntimeError), core.run("fixit", task_id="t", run_id="r1") as r:
        r.step()
        raise RuntimeError("crash")
    with core.run("fixit", task_id="t", run_id="r1", resume=True) as r:
        r.set_output("done")
    with db.engine().connect() as c:
        rows = c.execute(select(schema.runs).where(schema.runs.c.id == "r1")).mappings().all()
    assert len(rows) == 1 and rows[0]["status"] == "success" and rows[0]["error"] is None


# --------------------------------------------------------------------------- in-process workflow
def test_fixit_durable_in_process_and_idempotent():
    from examples.fixit import durable as fx
    durable.enable()
    task = fx.get_task(TASK)
    run_id = fx.run_task(task, workflow_id="wf-inproc", seed=SEED, source="eval")
    with db.engine().connect() as c:
        run = c.execute(select(schema.runs).where(schema.runs.c.id == run_id)).mappings().one()
        link = c.execute(select(schema.durable_runs)).mappings().one()
        n_tools = c.execute(select(func.count()).select_from(schema.tool_calls)).scalar()
    assert run["status"] == "success" and run["source"] == "eval"
    assert all(ch["passed"] for ch in run["checks"].values())
    assert link["workflow_id"] == "wf-inproc" and link["run_id"] == run_id
    assert link["resumes"] == 0 and link["status"] == "success"
    # Starting the same workflow id again returns the recorded result: no second run, no new calls.
    again = durable.start("wf-inproc", fx.fixit_workflow, TASK, {"seed": SEED})
    assert again["run_id"] == run_id
    with db.engine().connect() as c:
        assert c.execute(select(func.count()).select_from(schema.runs)).scalar() == 1
        assert c.execute(select(func.count()).select_from(schema.tool_calls)).scalar() == n_tools
    # The workspace is removed by the last step.
    assert not fx.workspace_root("wf-inproc").exists()
    rows = durable.list_workflows()
    assert rows[0]["workflow_id"] == "wf-inproc" and rows[0]["status"] == "SUCCESS"
    names = [s["function_name"] for s in durable.steps("wf-inproc")]
    assert names[:3] == ["agentsdoc.run.begin", "fixit.workspace", "model"]
    assert names[-2:] == ["fixit.verify", "fixit.cleanup"]


# --------------------------------------------------------------------------- crash and resume
def _env(agentsdoc_env: Path, sim_delay: str = "0") -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST")}
    env.update({"AGENTSDOC_SIM_DELAY": sim_delay, "PYTHONPATH": str(ROOT), "AGENTSDOC_DURABLE": "1"})
    return env


def _ops(sysdb: Path, wf: str) -> list[tuple[int, str]]:
    if not sysdb.exists():
        return []
    c = sqlite3.connect(sysdb, timeout=30)
    try:
        return c.execute("SELECT function_id, function_name FROM operation_outputs WHERE workflow_uuid=? "
                         "ORDER BY function_id", (wf,)).fetchall()
    except sqlite3.OperationalError:  # tables not created yet
        return []
    finally:
        c.close()


def _crash_after_tools(agentsdoc_env: Path, wf: str, k: int, *, pause: bool, sim_delay: str) -> list[tuple[int, str]]:
    """Start a durable Fixit run in a subprocess, SIGKILL it once the system DB shows k
    checkpointed tool steps, and return the checkpoints that existed at the moment of death."""
    sysdb = Path(f"{agentsdoc_env / 'agentsdoc.db'}.dbos.sqlite")
    cmd = [sys.executable, "-m", "examples.fixit.durable", "run", TASK, "--workflow-id", wf, "--seed", SEED]
    if pause:
        cmd += ["--pause-after-tools", str(k)]
    p = subprocess.Popen(cmd, cwd=ROOT, env=_env(agentsdoc_env, sim_delay), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 40
        while time.time() < deadline:
            if sum(1 for _, n in _ops(sysdb, wf) if n.startswith("tool:")) >= k:
                break
            if p.poll() is not None:
                pytest.fail("the run finished before it could be killed:\n" + p.stdout.read())
            time.sleep(0.01)
        else:
            pytest.fail("timed out waiting for tool steps")
        os.kill(p.pid, signal.SIGKILL)
        p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == -signal.SIGKILL
    return _ops(sysdb, wf)


def _resume_and_check(agentsdoc_env: Path, wf: str, before: list[tuple[int, str]], *, exact: bool) -> None:
    with db.engine().connect() as c:
        link = c.execute(select(schema.durable_runs).where(schema.durable_runs.c.workflow_id == wf)).mappings().one()
        run_id = link["run_id"]
        assert c.execute(select(schema.runs.c.status).where(schema.runs.c.id == run_id)).scalar() == "running"
        tools_before = c.execute(select(schema.tool_calls.c.step).where(schema.tool_calls.c.run_id == run_id)).scalars().all()
    k_done = sum(1 for _, n in before if n.startswith("tool:"))
    assert k_done >= 1

    # Restart: a new process launches DBOS, which recovers the pending workflow.
    out = subprocess.run([sys.executable, "-m", "examples.fixit.durable", "resume", wf], cwd=ROOT,
                         env=_env(agentsdoc_env), capture_output=True, text=True, timeout=60, check=False)
    assert out.returncode == 0, out.stdout + out.stderr
    assert f"run {run_id}" in out.stdout and "status success" in out.stdout and "[sim model]" in out.stdout

    after = _ops(Path(f"{agentsdoc_env / 'agentsdoc.db'}.dbos.sqlite"), wf)
    assert after[:len(before)] == before            # checkpoints were replayed, not rewritten
    with db.engine().connect() as c:
        runs = c.execute(select(schema.runs).where(schema.runs.c.task_id == TASK)).mappings().all()
        steps = c.execute(select(schema.tool_calls.c.step, schema.tool_calls.c.tool)
                          .where(schema.tool_calls.c.run_id == run_id).order_by(schema.tool_calls.c.id)).all()
        n_llm = c.execute(select(func.count()).select_from(schema.llm_calls)
                          .where(schema.llm_calls.c.run_id == run_id)).scalar()
        link = c.execute(select(schema.durable_runs).where(schema.durable_runs.c.workflow_id == wf)).mappings().one()

    # Same run id, one runs row, coherent final status and a correct result.
    assert len(runs) == 1 and runs[0]["id"] == run_id
    assert runs[0]["status"] == "success" and runs[0]["ended_at"] is not None
    assert all(ch["passed"] for ch in runs[0]["checks"].values()), runs[0]["checks"]
    assert link["resumes"] == 1 and link["status"] == "success" and link["replayed_steps"] == len(before)

    # Tool steps 1..K finished before the crash: each was executed exactly once.
    per_step: dict[int, int] = {}
    for s, _ in steps:
        per_step[s] = per_step.get(s, 0) + 1
    for s in range(1, k_done + 1):
        assert per_step[s] == 1, f"tool step {s} was re-executed: {steps}"
    # Only a step in flight at the kill (started, not checkpointed) may have run twice.
    twice = [s for s, n in per_step.items() if n > 1]
    assert len(twice) <= 1 and all(s == k_done + 1 for s in twice)
    assert sorted(per_step) == list(range(1, len(per_step) + 1))
    # Finished model calls were not repeated (no double cost); at most the in-flight one.
    model_total = sum(1 for _, n in after if n == "model")
    assert model_total <= n_llm <= model_total + 1
    if exact:
        assert len(tools_before) == k_done and twice == [] and n_llm == model_total

    # The final answer matches an uninterrupted run of the same task and seed.
    from examples.fixit import agent as fixit
    ref_id = fixit.run_task(fixit.get_task(TASK), seed=SEED, source="eval")
    with db.engine().connect() as c:
        ref = c.execute(select(schema.tool_calls.c.tool).where(schema.tool_calls.c.run_id == ref_id)
                        .order_by(schema.tool_calls.c.id)).scalars().all()
        ref_run = c.execute(select(schema.runs).where(schema.runs.c.id == ref_id)).mappings().one()
    dedup = [t for i, (s, t) in enumerate(steps) if i == 0 or steps[i - 1][0] != s]
    assert dedup == ref
    assert runs[0]["output"] == ref_run["output"] and runs[0]["steps"] == ref_run["steps"]


def test_crash_resume_sqlite_exact_point(agentsdoc_env):
    """Pause after 3 tool steps (detected through the DB), kill -9, restart: steps 1..3 are not re-run."""
    before = _crash_after_tools(agentsdoc_env, "wf-crash-exact", 3, pause=True, sim_delay="0")
    assert sum(1 for _, n in before if n.startswith("tool:")) == 3
    _resume_and_check(agentsdoc_env, "wf-crash-exact", before, exact=True)


def test_crash_resume_sqlite_while_running(agentsdoc_env):
    """No pause: kill -9 while the agent is mid-flight (slowed sim model), then restart."""
    before = _crash_after_tools(agentsdoc_env, "wf-crash-live", 2, pause=False, sim_delay="0.25")
    _resume_and_check(agentsdoc_env, "wf-crash-live", before, exact=False)
