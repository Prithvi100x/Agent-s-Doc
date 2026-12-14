"""Durable runs with DBOS: a crashed agent task resumes from its last finished step.

Opt-in. Mark a task as a DBOS workflow, open the run with ``durable.run(...)`` instead of
``agentsdoc.run(...)``, and send each model call and tool call through ``durable.call(...)``:

    from dbos import DBOS
    from agentsdoc import durable

    @DBOS.workflow(name="myagent.task")
    def task(task_id: str) -> dict:
        with durable.run(agent="myagent", task_id=task_id) as run:
            client = run.client()
            resp = durable.call("model", client.chat.completions.create, model="auto", messages=[...])
            out = durable.call("tool:search", search, "query")
            ...
        return {"run_id": run.id}

    durable.launch()                         # configures + launches DBOS; recovers pending workflows
    durable.start("myagent-42", task, "t1")  # runs task("t1") as workflow "myagent-42"

What a resume guarantees
  * Each ``durable.call`` is a DBOS step: its result is checkpointed in the DBOS system
    database when it returns. After a crash, the recovered workflow re-runs the agent code,
    but every checkpointed step returns its recorded result instead of executing again, so
    finished tool calls are not repeated and finished model calls are not paid for twice.
  * The step in flight at the moment of the crash (started, not checkpointed) runs again:
    DBOS steps are at-least-once. Tools should be idempotent or safe to repeat.
  * ``durable.run`` keeps the SAME Agent's Doc run id: the id (and the config version/arm) are
    chosen in the workflow's first step, and on resume the existing ``runs`` row is
    continued (``agentsdoc.run(resume=True)``), not duplicated. ``durable_runs`` links the
    workflow to the run and counts resumes and replayed steps; the run's span carries
    ``agentsdoc.durable.resumed``.
  * Run counters that live in memory (tool step number, spent cost used by budget checks)
    are saved with every step and restored on replay.

Where the checkpoints live
  * Postgres (production): the Agent's Doc database itself (AGENTSDOC_DB_URL), in DBOS's own schema
    ``dbos`` -- no extra service.
  * SQLite (tests, no-Docker mode): a sibling file ``<agentsdoc db>.dbos.sqlite`` (DBOS 3.x
    supports SQLite system databases). Override either with AGENTSDOC_DURABLE_DB_URL.

Environment: AGENTSDOC_DURABLE=1 turns durable mode on for code that asks ``durable.enabled()``;
AGENTSDOC_DURABLE_DB_URL overrides the system database; AGENTSDOC_DURABLE_DIR is where durable agents
keep state that must survive a crash (e.g. Fixit's workspaces).
"""
from __future__ import annotations

import contextvars
import importlib
import logging
import os
import pickle
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import make_url

from agentsdoc import db
from agentsdoc.config import settings
from agentsdoc.db import schema
from agentsdoc.sdk import core

# Pinned so recovery works whichever modules a process imported (DBOS's default version is a
# hash of the registered workflow code, which differs between e.g. the CLI and an agent).
# Bump it when a workflow's step order changes incompatibly.
APP_NAME = "agentsdoc"
APP_VERSION = os.environ.get("AGENTSDOC_DURABLE_APP_VERSION", "agentsdoc-durable-1")

# Modules that register durable workflows; imported before launch so recovery can find them.
WORKFLOW_MODULES = ["examples.fixit.durable"]

_explicit: bool | None = None
_launch_lock = threading.Lock()
_launched_url: str | None = None


class DurableUnavailable(RuntimeError):
    """DBOS is not installed (pip install 'agentsdoc[durable]')."""


# --------------------------------------------------------------------------- switches
def enabled() -> bool:
    """True when durable runs are on: enable() was called, or AGENTSDOC_DURABLE=1."""
    if _explicit is not None:
        return _explicit
    return os.environ.get("AGENTSDOC_DURABLE", "0").lower() in ("1", "true", "yes", "on")


def enable(on: bool = True) -> None:
    """Turn durable mode on or off for this process (overrides AGENTSDOC_DURABLE)."""
    global _explicit
    _explicit = on


def _dbos():
    try:
        import dbos
    except ImportError as e:  # pragma: no cover - dbos is installed in the dev venv
        raise DurableUnavailable("durable runs need DBOS: pip install 'agentsdoc[durable]'") from e
    return dbos


# --------------------------------------------------------------------------- configuration
def system_db_url() -> str:
    """The DBOS system database: the Agent's Doc Postgres DB (schema "dbos"), or a SQLite sibling file."""
    env = os.environ.get("AGENTSDOC_DURABLE_DB_URL")
    if env:
        return env
    url = settings().db_url
    if url.startswith("sqlite"):
        u = make_url(url)
        if not u.database or u.database == ":memory:":
            raise ValueError("durable runs need a file-backed SQLite database (or Postgres)")
        return f"sqlite:///{u.database}.dbos.sqlite"
    return url


def state_dir() -> Path:
    """Where durable agents keep on-disk state that must outlive a crash."""
    d = Path(os.environ.get("AGENTSDOC_DURABLE_DIR") or Path(tempfile.gettempdir()) / "agentsdoc-durable")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _import_workflows(extra: list[str] | None = None) -> None:
    for m in WORKFLOW_MODULES + list(extra or []):
        try:
            importlib.import_module(m)
        except ImportError as e:
            logging.getLogger("agentsdoc.durable").warning("could not import workflow module %s: %s", m, e)


def launch(*, modules: list[str] | None = None) -> None:
    """Configure and launch DBOS once per process (idempotent).

    Launching recovers every PENDING workflow of this executor in the background: that is
    how a crashed run resumes. Background load is small: a few daemon threads that poll the
    system database about once a second; no admin server, no Conductor, no OTLP export.
    """
    global _launched_url
    dbos = _dbos()
    url = system_db_url()
    with _launch_lock:
        if _launched_url == url:
            return
        if _launched_url is not None:
            shutdown()
        _import_workflows(modules)
        db.engine()  # creates the Agent's Doc tables (and the SQLite directory) first
        if url.startswith("sqlite") and make_url(url).database:
            Path(make_url(url).database).parent.mkdir(parents=True, exist_ok=True)
        logging.getLogger("dbos").setLevel(logging.WARNING)
        dbos.DBOS(config={
            "name": APP_NAME,
            "system_database_url": url,
            "application_version": APP_VERSION,
            "log_level": "WARNING",
            "sys_db_pool_size": 4,
            "enable_otlp": False,
        })
        dbos.DBOS.launch()
        _launched_url = url


def shutdown() -> None:
    """Stop DBOS in this process (keeps registered workflows, so it can be launched again)."""
    global _launched_url
    with _launch_lock:
        if _launched_url is None:
            return
        _dbos().DBOS.destroy(destroy_registry=False)
        _launched_url = None


def in_workflow() -> bool:
    """True inside a running DBOS workflow (and not inside one of its steps)."""
    if "dbos" not in sys.modules:
        return False
    DBOS = _dbos().DBOS
    return DBOS.workflow_id is not None and DBOS.step_id is None


# --------------------------------------------------------------------------- steps
@dataclass
class _WorkflowState:
    workflow_id: str
    resumed: bool = False
    executed: int = 0          # steps that ran their function in this process
    replayed: int = 0          # steps answered from a checkpoint
    by_name: dict[str, list[int]] = field(default_factory=dict)


_state: contextvars.ContextVar[_WorkflowState | None] = contextvars.ContextVar("agentsdoc_durable_wf", default=None)

# Process-wide counters (cheap; used by tests and the overhead benchmark).
stats = {"executed": 0, "replayed": 0}
_observers: list[Callable[[str, bool], None]] = []


def on_step(callback: Callable[[str, bool], None]) -> None:
    """Call callback(step_name, executed) after every durable step (executed=False: replayed)."""
    _observers.append(callback)


def _portable(exc: BaseException) -> BaseException:
    """An exception DBOS can checkpoint (pickle) that keeps the meaning the agent relies on.

    Budget/step-limit/guardrail exceptions are often wrapped (e.g. by the OpenAI client as
    the __cause__ of an APIConnectionError); pickling would drop the cause, so surface them.
    """
    from agentsdoc.guardrails import BudgetExceeded, ToolBlocked
    seen, e = set(), exc
    while e is not None and id(e) not in seen:
        if isinstance(e, (BudgetExceeded, ToolBlocked, core.StepLimitExceeded)):
            return e
        seen.add(id(e))
        e = e.__cause__ or e.__context__
    try:
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:  # noqa: BLE001 - unpicklable third-party exception
        return StepFailed(f"{type(exc).__name__}: {exc}")


class StepFailed(RuntimeError):
    """Stands in for a step exception that cannot be checkpointed as-is."""


def call(name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run fn(*args, **kwargs) as a checkpointed DBOS step named `name`.

    Outside a durable workflow this is exactly fn(*args, **kwargs), so agents can use it
    unconditionally. The return value must be picklable (OpenAI response objects are).
    """
    if not in_workflow():
        return fn(*args, **kwargs)
    DBOS = _dbos().DBOS
    run = core.current_run()
    ran = []

    def _step() -> dict:
        ran.append(True)
        try:
            out = fn(*args, **kwargs)
        except BaseException as e:  # noqa: BLE001 - checkpointed, then re-raised by DBOS
            raise _portable(e) from None
        rec: dict[str, Any] = {"v": out}
        if run is not None:
            rec["run"] = {"tool_step": run.tool_step, "cost_usd": run.cost_usd}
        return rec

    rec = DBOS.run_step({"name": name}, _step)
    st = _state.get()
    if ran:
        stats["executed"] += 1
        if st:
            st.executed += 1
    else:
        stats["replayed"] += 1
        if st:
            st.replayed += 1
            st.resumed = True
    if run is not None and rec.get("run"):
        run.tool_step = max(run.tool_step, int(rec["run"].get("tool_step", 0)))
        run.cost_usd = max(run.cost_usd, float(rec["run"].get("cost_usd", 0.0)))
    for cb in _observers:
        cb(name, bool(ran))
    return rec["v"]


def step(name: str | None = None) -> Callable[[Callable], Callable]:
    """Decorator form of call(): every invocation of the function is a durable step."""
    def deco(fn: Callable) -> Callable:
        import functools
        sname = name or fn.__qualname__

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return call(sname, fn, *args, **kwargs)
        return wrapper
    return deco


# --------------------------------------------------------------------------- the durable run
def _begin(workflow_id: str, agent: str, task_id: str | None, version: str | None,
           arm: str | None) -> dict:
    """First step of every durable run: choose the run id and config version, once."""
    from agentsdoc import release
    run_id = db.new_id()
    if version:
        arm = arm or "pinned"
    else:
        version, arm = release.pick_version(agent, run_id)
    with db.engine().begin() as c:
        # A crash after this insert but before the step's checkpoint re-runs the step: replace
        # the orphan link (its run id was never used, the runs row is inserted after this step).
        c.execute(schema.durable_runs.delete().where(schema.durable_runs.c.workflow_id == workflow_id))
        c.execute(schema.durable_runs.insert().values(
            workflow_id=workflow_id, run_id=run_id, agent=agent, task_id=task_id, status="running",
            resumes=0, replayed_steps=0, created_at=db.now()))
    return {"run_id": run_id, "version": version, "arm": arm}


@contextmanager
def run(agent: str, task_type: str | None = None, *, task_id: str | None = None, **run_kwargs: Any
        ) -> Iterator[core.Run]:
    """agentsdoc.run(...) that survives a crash when used inside a DBOS workflow.

    Outside a workflow it is plain agentsdoc.run(...). Inside one, the run id/version come from a
    checkpointed first step, so a recovered workflow continues the same runs row.
    """
    if not in_workflow():
        with core.run(agent, task_type, task_id=task_id, **run_kwargs) as r:
            yield r
        return
    DBOS = _dbos().DBOS
    wf = DBOS.workflow_id
    st = _WorkflowState(workflow_id=wf)
    tok = _state.set(st)
    try:
        info = call("agentsdoc.run.begin", _begin, wf, agent, task_id, run_kwargs.pop("version", None),
                    run_kwargs.pop("arm", None))
        resumed = st.replayed > 0
        st.resumed = resumed
        if resumed:
            with db.engine().begin() as c:
                c.execute(schema.durable_runs.update().where(schema.durable_runs.c.workflow_id == wf)
                          .values(resumes=schema.durable_runs.c.resumes + 1, last_resumed_at=db.now(),
                                  status="running", ended_at=None))
        run_kwargs.pop("run_id", None)
        status = "error"
        try:
            with core.run(agent, task_type, task_id=task_id, run_id=info["run_id"], version=info["version"],
                          arm=info["arm"], resume=resumed, **run_kwargs) as r:
                r.meta["durable"] = {"workflow_id": wf, "resumed": resumed}
                if r.span is not None:
                    r.span.set_attributes({"agentsdoc.durable.workflow_id": wf, "agentsdoc.durable.resumed": resumed})
                yield r
                if r.span is not None:
                    r.span.set_attribute("agentsdoc.durable.replayed_steps", st.replayed)
        finally:
            with db.engine().begin() as c:
                row = c.execute(select(schema.runs.c.status).where(schema.runs.c.id == info["run_id"])).first()
                status = row[0] if row else status
                c.execute(schema.durable_runs.update().where(schema.durable_runs.c.workflow_id == wf).values(
                    status=status, ended_at=db.now(),
                    replayed_steps=schema.durable_runs.c.replayed_steps + st.replayed))
    finally:
        _state.reset(tok)


def current() -> _WorkflowState | None:
    """Bookkeeping for the durable run executing in this context (resumed?, step counts)."""
    return _state.get()


# --------------------------------------------------------------------------- workflow management
def start(workflow_id: str, workflow: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run `workflow` under `workflow_id` and wait for its result.

    If the id already exists, DBOS does not start a second copy: a finished workflow returns
    its recorded result; a pending one (crashed earlier) is being recovered by launch(), so
    this waits for it.
    """
    launch()
    DBOS = _dbos().DBOS
    st = DBOS.get_workflow_status(workflow_id)
    if st is not None:
        return DBOS.retrieve_workflow(workflow_id).get_result()
    with _dbos().SetWorkflowID(workflow_id):
        handle = DBOS.start_workflow(workflow, *args, **kwargs)
    return handle.get_result()


def resume(workflow_id: str | None = None) -> dict[str, Any]:
    """Launch DBOS (which recovers pending workflows) and wait for them to finish.

    With an id, waits for that workflow (resuming it if it was cancelled/errored-out of
    recovery attempts); without, waits for every workflow that was pending at launch.
    Returns {workflow_id: result or error string}.
    """
    pending = [w["workflow_id"] for w in list_workflows(status=["PENDING"])] if workflow_id is None else [workflow_id]
    launch()
    DBOS = _dbos().DBOS
    out: dict[str, Any] = {}
    for wid in pending:
        st = DBOS.get_workflow_status(wid)
        if st is None:
            out[wid] = "error: no such workflow"
            continue
        if st.app_version and st.app_version != APP_VERSION:
            out[wid] = (f"error: recorded with application version {st.app_version!r}, this process runs "
                        f"{APP_VERSION!r} (set AGENTSDOC_DURABLE_APP_VERSION to match)")
            continue
        if st.status in ("CANCELLED", "MAX_RECOVERY_ATTEMPTS_EXCEEDED"):
            DBOS.resume_workflow(wid)
        try:
            out[wid] = DBOS.retrieve_workflow(wid).get_result()
        except Exception as e:  # noqa: BLE001 - reported per workflow
            out[wid] = f"error: {type(e).__name__}: {e}"
    return out


def list_workflows(status: list[str] | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Workflows in the system database, newest first, joined with their Agent's Doc run.

    Uses a DBOSClient, so listing never launches DBOS (launching would start recovery).
    """
    dbos = _dbos()
    url = system_db_url()
    if url.startswith("sqlite") and not Path(make_url(url).database or "").exists():
        return []
    client = dbos.DBOSClient(system_database_url=url, application_name=APP_NAME)
    try:
        wfs = client.list_workflows(status=status, limit=limit, sort_desc=True, load_input=False,
                                    load_output=False)
    finally:
        client.destroy()
    ids = [w.workflow_id for w in wfs]
    links: dict[str, dict] = {}
    if ids:
        with db.engine().connect() as c:
            for r in c.execute(select(schema.durable_runs).where(schema.durable_runs.c.workflow_id.in_(ids))).mappings():
                links[r["workflow_id"]] = dict(r)
    out = []
    for w in wfs:
        link = links.get(w.workflow_id, {})
        out.append({"workflow_id": w.workflow_id, "name": w.name, "status": w.status,
                    "app_version": w.app_version, "created_at": w.created_at, "updated_at": w.updated_at,
                    "run_id": link.get("run_id"), "agent": link.get("agent"), "task_id": link.get("task_id"),
                    "run_status": link.get("status"), "resumes": link.get("resumes", 0),
                    "replayed_steps": link.get("replayed_steps", 0)})
    return out


def steps(workflow_id: str) -> list[dict[str, Any]]:
    """The checkpointed steps of one workflow (name, start/finish time), via a DBOSClient."""
    dbos = _dbos()
    client = dbos.DBOSClient(system_database_url=system_db_url(), application_name=APP_NAME)
    try:
        return [dict(s) for s in client.list_workflow_steps(workflow_id, load_output=False)]
    finally:
        client.destroy()


# --------------------------------------------------------------------------- overhead
_bench_wf: Callable[..., Any] | None = None


def _rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KB on Linux, bytes on macOS
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def benchmark(n_steps: int = 200, payload_bytes: int = 2000) -> dict[str, float]:
    """Measure what durability costs: per-step checkpoint latency, launch time, memory, threads.

    Runs one workflow of `n_steps` trivial steps (each returning `payload_bytes` of text, about
    a tool output) against the configured system database, and the same calls undecorated.
    """
    import time
    global _bench_wf
    rss0, threads0 = _rss_mb(), threading.active_count()
    dbos = _dbos()  # importing DBOS is part of the memory cost
    payload = "x" * payload_bytes

    def work(i: int) -> str:
        return payload

    if _bench_wf is None:
        @dbos.DBOS.workflow(name="agentsdoc.durable.bench")
        def _wf(n: int) -> int:
            for i in range(n):
                call("bench", work, i)
            return n
        _bench_wf = _wf

    t = time.perf_counter()
    launch()
    launch_s = time.perf_counter() - t
    rss1, threads1 = _rss_mb(), threading.active_count()

    t = time.perf_counter()
    for i in range(n_steps):
        work(i)
    plain = time.perf_counter() - t

    wid = f"bench-{db.new_id()[:12]}"
    t = time.perf_counter()
    with dbos.SetWorkflowID(wid):
        _bench_wf(n_steps)
    durable_s = time.perf_counter() - t
    return {"steps": n_steps, "per_step_ms": (durable_s - plain) / n_steps * 1000,
            "workflow_total_s": durable_s, "launch_s": launch_s, "rss_before_mb": rss0,
            "rss_after_launch_mb": rss1, "rss_after_run_mb": _rss_mb(),
            "threads_before": threads0, "threads_after_launch": threads1, "workflow_id": wid}
