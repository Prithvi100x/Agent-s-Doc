"""Fixit as a durable DBOS workflow: kill the process mid-task, start it again, and it resumes.

The agent code is the ordinary Fixit loop (examples/fixit/agent.py); its model calls and tool
calls go through agentsdoc.durable.call, which checkpoints them as DBOS steps when the loop runs
inside this workflow. What this module adds:

  * a workspace that survives the crash: <AGENTSDOC_DURABLE_DIR>/fixit/<workflow id>/repo, created
    in a checkpointed step (so it is copied once, and finished file edits stay on disk), and
    removed in the last step;
  * the platform checks (verify) as a checkpointed step;
  * the same Agent's Doc run id across the crash (agentsdoc.durable.run).

Usage:
    python -m examples.fixit.durable run bank-001 --workflow-id demo-1
    python -m examples.fixit.durable resume [demo-1]     # or: agentsdoc durable resume
    python -m examples.fixit.durable run bank-001 --workflow-id demo-2 --pause-after-tools 3
        (demo/test aid: after 3 tool calls have been checkpointed the process prints PAUSED and
         waits, so you can kill -9 it at a known point)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from dbos import DBOS
from sqlalchemy import select

from agentsdoc import db, durable
from agentsdoc.config import repo_root
from agentsdoc.db import schema
from examples.fixit import agent as fixit
from examples.fixit.tasks import get_task, load_tasks  # noqa: F401  (load_tasks is the registry API)

WORKFLOW_NAME = "fixit.task"

if __name__ == "__main__":
    # `python -m examples.fixit.durable`: run the CLI from the importable module, so the workflow
    # is registered with DBOS once, under the module name recovery imports (not as __main__).
    from examples.fixit.durable import main as _main
    sys.exit(_main())


def workspace_root(workflow_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in workflow_id)
    return durable.state_dir() / "fixit" / safe


def _prepare_workspace(workflow_id: str, repo_rel: str) -> str:
    """Fresh copy of the task repo. Runs once per workflow (checkpointed), redone only if the
    crash came before the checkpoint, when no tool has touched it yet."""
    root = workspace_root(workflow_id)
    repo = root / "repo"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    shutil.copytree(repo_root() / repo_rel, repo, ignore=fixit.IGNORE)
    return str(repo)


def _verify(repo: str, repo_rel: str, allowed: list[str], claimed: bool | None) -> dict[str, list]:
    checks = fixit.verify(Path(repo), repo_root() / repo_rel, allowed, claimed)
    return {k: [bool(v[0]), str(v[1])] for k, v in checks.items()}


def _cleanup(workflow_id: str) -> bool:
    shutil.rmtree(workspace_root(workflow_id), ignore_errors=True)
    return True


@DBOS.workflow(name=WORKFLOW_NAME)
def fixit_workflow(task_id: str, opts: dict[str, Any]) -> dict[str, Any]:
    """One Fixit task as a durable workflow. Returns {run_id, status, resumed, ...}."""
    task = get_task(task_id)
    task_input = task["input"]
    wf = DBOS.workflow_id
    kw = dict(opts)
    kw.setdefault("hint", task.get("hint"))
    kw["reraise"] = False
    resumed = False
    with durable.run(agent=fixit.AGENT, task_type=task.get("task_type", "bugfix"), task_id=task["id"],
                     task_input=task_input, **kw) as run:
        repo = durable.call("fixit.workspace", _prepare_workspace, wf, task_input["repo"])
        token = fixit._workspace.set(Path(repo))
        try:
            claimed, summary = None, ""
            stop_exc: BaseException | None = None
            try:
                claimed, summary = fixit.agent_loop(run, task_input)
            except (fixit.agentsdoc.StepLimitExceeded, fixit.agentsdoc.BudgetExceeded) as e:
                stop_exc = e
                summary = f"stopped: {e}"
            checks = durable.call("fixit.verify", _verify, repo, task_input["repo"],
                                  task_input["allowed_files"], claimed)
            for name, (passed, detail) in checks.items():
                run.check(name, passed, detail)
            run.meta["claimed_fixed"] = claimed
            run.set_output(summary or "(no summary)")
            st = durable.current()
            resumed = bool(st and st.resumed)
            if stop_exc is not None:
                raise stop_exc
        finally:
            fixit._workspace.reset(token)
    durable.call("fixit.cleanup", _cleanup, wf)
    with db.engine().connect() as c:
        status = c.execute(select(schema.runs.c.status).where(schema.runs.c.id == run.id)).scalar()
    return {"workflow_id": wf, "run_id": run.id, "task_id": task["id"], "status": status, "resumed": resumed,
            "passed": run.passed}


def new_workflow_id(task_id: str) -> str:
    return f"fixit-{task_id.split('/')[-1]}-{uuid.uuid4().hex[:8]}"


def run_task(task: dict, workflow_id: str | None = None, **run_kwargs: Any) -> str:
    """Registry-compatible entry point: durable when agentsdoc.durable.enabled(), else plain Fixit."""
    if not durable.enabled():
        return fixit.run_task(task, **run_kwargs)
    run_kwargs.pop("reraise", None)
    run_kwargs.pop("run_id", None)  # the workflow chooses (and keeps) the run id
    result = durable.start(workflow_id or new_workflow_id(task["id"]), fixit_workflow, task["id"], run_kwargs)
    return result["run_id"]


# --------------------------------------------------------------------------- CLI
def _pause_after(k: int) -> None:
    """Demo/test aid: once k tool calls have EXECUTED and been checkpointed in this process,
    announce it and block, so the process can be killed at a known point."""
    done = {"n": 0}

    def cb(name: str, executed: bool) -> None:
        if executed and name.startswith("tool:"):
            done["n"] += 1
            if done["n"] >= k:
                print(f"PAUSED after {done['n']} tool steps (pid {os.getpid()}); kill -9 me now", flush=True)
                threading.Event().wait()
    durable.on_step(cb)


def _print_result(res: dict[str, Any]) -> None:
    with db.engine().connect() as c:
        r = c.execute(select(schema.runs).where(schema.runs.c.id == res["run_id"])).mappings().first()
        link = c.execute(select(schema.durable_runs).where(
            schema.durable_runs.c.workflow_id == res["workflow_id"])).mappings().first()
        tools = c.execute(select(schema.tool_calls.c.step, schema.tool_calls.c.tool)
                          .where(schema.tool_calls.c.run_id == res["run_id"]).order_by(schema.tool_calls.c.id)).all()
    sim = "  [sim model]" if os.environ.get("AGENTSDOC_BACKEND") == "sim" else ""
    print(f"workflow {res['workflow_id']}  run {r['id']}  task {r['task_id']}  status {r['status']}  "
          f"cost ${r['cost_usd']:.5f}  steps {r['steps']}{sim}")
    if link:
        print(f"  durable: resumes={link['resumes']}  replayed_steps={link['replayed_steps']}  "
              f"(this process executed {durable.stats['executed']} steps, replayed {durable.stats['replayed']})")
    print("  tool calls: " + ", ".join(f"{s}:{t}" for s, t in tools))
    for name, chk in (r["checks"] or {}).items():
        print(f"  {'PASS' if chk['passed'] else 'FAIL'}  {name}: {chk['detail'].splitlines()[0] if chk['detail'] else ''}")
    print(f"  output: {r['output']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Fixit tasks as durable (crash-safe) DBOS workflows.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run", help="run one task as a durable workflow")
    rp.add_argument("task_id")
    rp.add_argument("--workflow-id", default=None)
    rp.add_argument("--seed", default=None)
    rp.add_argument("--hint", default=None)
    rp.add_argument("--source", default="real")
    rp.add_argument("--version", default=None)
    rp.add_argument("--pause-after-tools", type=int, default=0, help="demo/test aid, see module doc")
    sp = sub.add_parser("resume", help="resume pending workflows (all, or one id)")
    sp.add_argument("workflow_id", nargs="?")
    sp.add_argument("--pause-after-tools", type=int, default=0)
    a = ap.parse_args(argv)
    durable.enable()
    if a.pause_after_tools:
        _pause_after(a.pause_after_tools)
    t0 = time.perf_counter()
    try:
        if a.cmd == "run":
            task = get_task(a.task_id)
            wid = a.workflow_id or new_workflow_id(task["id"])
            print(f"starting workflow {wid} for {task['id']}", flush=True)
            opts = {k: v for k, v in {"seed": a.seed, "hint": a.hint, "version": a.version}.items() if v}
            opts["source"] = a.source
            res = durable.start(wid, fixit_workflow, task["id"], opts)
            _print_result(res)
            return 0
        results = durable.resume(a.workflow_id)
        if not results:
            print("no pending workflows")
        rc = 0
        for wid, res in results.items():
            if isinstance(res, dict) and res.get("run_id"):
                _print_result(res)
            else:
                print(f"workflow {wid}: {res}")
                rc = 1
        return rc
    finally:
        durable.shutdown()
        print(f"  ({time.perf_counter() - t0:.1f}s)", file=sys.stderr)

