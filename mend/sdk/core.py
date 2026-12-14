"""The Mend SDK: mend.run(...), @mend.tool, prompts from versioned config, and an
OpenAI client pointed at the gateway.

    import mend

    @mend.tool(risk="high")
    def run_tests(path: str) -> str: ...

    with mend.run(agent="fixit", task_type="bugfix") as run:
        client = run.client()            # OpenAI client -> Mend gateway
        system = run.prompt("fixit/system")
        ...
        run.check("tests_pass", passed)
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import json
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import httpx
from opentelemetry import trace
from sqlalchemy import func, select

from mend import chaos, db, guardrails, release, versioning
from mend.config import settings
from mend.db import schema
from mend.guardrails import BudgetExceeded, ToolBlocked
from mend.telemetry import ATTR_COST, inject_headers, tracer

_current: contextvars.ContextVar["Run | None"] = contextvars.ContextVar("mend_run", default=None)


class StepLimitExceeded(Exception):
    pass


def current_run() -> "Run | None":
    return _current.get()


_embedded_lock = threading.Lock()
_embedded_app = None


def _embedded_http_client(event_hooks: dict) -> httpx.Client:
    global _embedded_app
    from starlette.testclient import TestClient
    with _embedded_lock:
        if _embedded_app is None:
            from mend.gateway.app import app
            _embedded_app = app
    tc = TestClient(_embedded_app, base_url="http://mend-gateway")
    tc.event_hooks = event_hooks
    return tc


def gateway_base_url() -> str:
    url = settings().gateway_url
    return "http://mend-gateway/v1" if url == "embedded" else url.rstrip("/") + "/v1"


class Run:
    def __init__(self, agent: str, task_type: str | None, task_id: str | None, task_input: Any,
                 source: str, version: str | None, arm: str | None, seed: str | None,
                 max_steps: int | None, budget_usd: float | None, hint: str | None, run_id: str | None):
        self.id = run_id or db.new_id()
        self.agent = agent
        self.task_type = task_type
        self.task_id = task_id
        self.task_input = task_input
        self.source = source
        if version:
            self.version, self.arm = version, arm or "pinned"
        else:
            self.version, self.arm = release.pick_version(agent, self.id)
        budgets = guardrails.budget(self.version)
        self.max_steps = max_steps or int(budgets.get("max_steps", 50))
        self.budget_usd = budget_usd if budget_usd is not None else budgets.get("per_run_usd")
        self.seed = seed
        self.hint = hint
        self.checks: dict[str, dict] = {}
        self.output: str | None = None
        self.steps = 0
        self.cost_usd = 0.0
        self.tool_step = 0
        self.span: trace.Span | None = None
        self.trace_id: str | None = None
        self.meta: dict[str, Any] = {}

    # ---- config -------------------------------------------------------------------
    def prompt(self, name: str, **fmt: Any) -> str:
        text = versioning.get_text(self.version, f"prompts/{name}.md")
        return text.format(**fmt) if fmt else text

    def config(self, path: str) -> Any:
        return versioning.get_yaml(self.version, path)

    # ---- model client ----------------------------------------------------------------
    def headers(self) -> dict[str, str]:
        h = {"X-Mend-Run-Id": self.id, "X-Mend-Agent": self.agent, "X-Mend-Version": self.version,
             "X-Mend-Arm": self.arm or ""}
        if self.task_type:
            h["X-Mend-Task-Type"] = self.task_type
        if self.seed:
            h["X-Mend-Seed"] = str(self.seed)
        if self.hint:
            h["X-Mend-Hint"] = self.hint
        return h

    def _hooks(self) -> dict:
        def on_request(req: httpx.Request):
            if self.budget_usd is not None and self.cost_usd >= float(self.budget_usd):
                raise BudgetExceeded(f"run budget ${self.budget_usd} reached (spent ${self.cost_usd:.4f})")
            carrier: dict[str, str] = {}
            inject_headers(carrier)
            for k, v in carrier.items():
                req.headers[k] = v

        def on_response(resp: httpx.Response):
            try:
                self.cost_usd += float(resp.headers.get("x-mend-cost-usd", 0))
            except ValueError:
                pass
        return {"request": [on_request], "response": [on_response]}

    def http_client(self) -> httpx.Client:
        if settings().gateway_url == "embedded":
            return _embedded_http_client(self._hooks())
        return httpx.Client(timeout=httpx.Timeout(300.0, connect=5.0), event_hooks=self._hooks())

    def client(self):
        """An OpenAI client that sends every call through the Mend gateway for this run."""
        import openai
        return openai.OpenAI(base_url=gateway_base_url(), api_key=os.environ.get("MEND_API_KEY", "mend"),
                             default_headers=self.headers(), http_client=self.http_client(), max_retries=0)

    # ---- results --------------------------------------------------------------------
    def check(self, name: str, passed: bool, detail: str = "") -> bool:
        self.checks[name] = {"passed": bool(passed), "detail": str(detail)[:2000]}
        if self.span is not None:
            self.span.set_attribute(f"mend.check.{name}", bool(passed))
        return bool(passed)

    def set_output(self, text: Any) -> None:
        self.output = text if isinstance(text, str) else json.dumps(text, default=str)

    def step(self) -> int:
        self.steps += 1
        if self.steps > self.max_steps:
            raise StepLimitExceeded(f"step limit of {self.max_steps} reached")
        return self.steps

    @property
    def passed(self) -> bool:
        return all(c["passed"] for c in self.checks.values())


@contextmanager
def run(agent: str, task_type: str | None = None, *, task_id: str | None = None, task_input: Any = None,
        source: str | None = None, version: str | None = None, arm: str | None = None,
        seed: str | None = None, max_steps: int | None = None, budget_usd: float | None = None,
        hint: str | None = None, run_id: str | None = None, reraise: bool = True,
        resume: bool = False) -> Iterator[Run]:
    """One agent task = one run = one trace with an invoke_agent span.

    resume=True (used by mend.durable when a crashed workflow is recovered) continues the
    existing runs row with this run_id instead of inserting a new one: the row keeps its
    started_at, goes back to status "running", and latency is measured from the first start.
    """
    r = Run(agent, task_type, task_id, task_input, source or os.environ.get("MEND_SOURCE", "real"),
            version, arm, seed, max_steps, budget_usd, hint, run_id)
    started = db.now()
    t0 = time.perf_counter()
    with db.engine().begin() as c:
        prev = None
        if resume:
            prev = c.execute(select(schema.runs.c.started_at).where(schema.runs.c.id == r.id)).first()
        if prev is not None:
            first = db.as_utc(prev[0]) or started
            t0 -= max(0.0, (started - first).total_seconds())
            c.execute(schema.runs.update().where(schema.runs.c.id == r.id).values(
                status="running", error_type=None, error=None, ended_at=None))
        else:
            c.execute(schema.runs.insert().values(
                id=r.id, agent=agent, version=r.version, task_type=task_type, task_id=task_id,
                task_input=_jsonable(task_input), status="running", source=r.source, arm=r.arm,
                cost_usd=0.0, input_tokens=0, output_tokens=0, steps=0, started_at=started))
    tok = _current.set(r)
    status, err_type, err = "success", None, None
    with tracer("mend.sdk").start_as_current_span(f"invoke_agent {agent}", kind=trace.SpanKind.INTERNAL) as span:
        r.span = span
        r.trace_id = format(span.get_span_context().trace_id, "032x")
        span.set_attributes({"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": agent,
                             "mend.run.id": r.id, "mend.version": r.version, "mend.arm": r.arm or "",
                             "mend.source": r.source})
        if task_type:
            span.set_attribute("mend.task.type", task_type)
        if task_id:
            span.set_attribute("mend.task.id", task_id)
        exc: BaseException | None = None
        try:
            yield r
        except BaseException as e:  # noqa: BLE001 - recorded, then re-raised
            exc = e
            status, err_type, err = "error", type(e).__name__, str(e)[:4000]
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR, err_type))
        finally:
            _current.reset(tok)
            if status == "success" and not r.passed:
                status = "failed"
            with db.engine().connect() as c:
                agg = c.execute(select(
                    func.coalesce(func.sum(schema.llm_calls.c.cost_usd), 0.0),
                    func.coalesce(func.sum(schema.llm_calls.c.input_tokens), 0),
                    func.coalesce(func.sum(schema.llm_calls.c.output_tokens), 0),
                ).where(schema.llm_calls.c.run_id == r.id)).first()
            cost, tin, tout = float(agg[0]), int(agg[1]), int(agg[2])
            latency = (time.perf_counter() - t0) * 1000
            span.set_attributes({"gen_ai.usage.input_tokens": tin, "gen_ai.usage.output_tokens": tout,
                                 ATTR_COST: cost, "mend.status": status, "mend.steps": r.steps})
            with db.engine().begin() as c:
                c.execute(schema.runs.update().where(schema.runs.c.id == r.id).values(
                    status=status, error_type=err_type, error=err, output=r.output, checks=r.checks,
                    cost_usd=cost, input_tokens=tin, output_tokens=tout, latency_ms=latency, steps=r.steps,
                    trace_id=r.trace_id, ended_at=db.now()))
        if exc is not None and reraise:
            raise exc


def _jsonable(x: Any) -> Any:
    if x is None:
        return None
    try:
        json.dumps(x)
        return x
    except TypeError:
        return json.loads(json.dumps(x, default=str))


def tool(fn: Callable | None = None, *, name: str | None = None, risk: str = "low",
         budget_usd: float | None = None, validator: Callable[..., dict] | None = None):
    """Wrap a tool: execute_tool span, guardrails, budget check, chaos faults, tool_calls row.

    validator(*args, **kwargs) -> {"check_name": bool} supplies preconditions that
    guardrails.yaml can require for high-risk tools (e.g. valid_order for refunds).
    """
    def deco(f: Callable) -> Callable:
        tname = name or f.__name__
        sig = inspect.signature(f)

        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            r = current_run()
            if r is None:
                return f(*args, **kwargs)
            try:
                bound = sig.bind_partial(*args, **kwargs)
                call_args = {k: v for k, v in bound.arguments.items()}
            except TypeError:
                call_args = {"args": list(args), **kwargs}
            r.tool_step += 1
            t0 = time.perf_counter()
            status, error, out, chaos_id = "ok", None, None, None
            with tracer("mend.sdk").start_as_current_span(f"execute_tool {tname}") as span:
                span.set_attributes({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tname,
                                     "mend.tool.risk": risk, "mend.run.id": r.id})
                try:
                    if budget_usd is not None and r.cost_usd > budget_usd:
                        raise BudgetExceeded(f"{tname}: run cost ${r.cost_usd:.4f} over tool budget ${budget_usd}")
                    checks = validator(*args, **kwargs) if validator else None
                    guardrails.check_tool_call(r.version, tname, _jsonable(call_args) or {}, risk, checks)
                    out, chaos_id = chaos.call_tool(r.agent, tname, f, args, kwargs)
                    out, hits = guardrails.filter_tool_output(r.version, out)
                    if hits:
                        span.set_attribute("mend.guardrail.injection", len(hits))
                    return out
                except ToolBlocked as e:
                    status, error = "blocked", str(e)
                    span.set_status(trace.Status(trace.StatusCode.ERROR, "blocked"))
                    raise
                except BaseException as e:
                    status, error = "error", f"{type(e).__name__}: {e}"
                    span.record_exception(e)
                    span.set_status(trace.Status(trace.StatusCode.ERROR, type(e).__name__))
                    raise
                finally:
                    if chaos_id:
                        span.set_attribute("mend.chaos.event_id", chaos_id)
                    preview = out if isinstance(out, str) else (json.dumps(out, default=str) if out is not None else None)
                    with db.engine().begin() as c:
                        c.execute(schema.tool_calls.insert().values(
                            run_id=r.id, step=r.tool_step, tool=tname, args=_jsonable(call_args), status=status,
                            error=error, output_preview=(preview or "")[:2000] if preview is not None else None,
                            latency_ms=(time.perf_counter() - t0) * 1000, chaos_event_id=chaos_id,
                            created_at=db.now()))
        wrapper.mend_tool = {"name": tname, "risk": risk}  # type: ignore[attr-defined]
        return wrapper
    return deco(fn) if fn is not None else deco


def mark_bad(run_id: str, note: str | None = None) -> bool:
    with db.engine().begin() as c:
        n = c.execute(schema.runs.update().where(schema.runs.c.id.like(run_id + "%"))
                      .values(user_label="bad", user_note=note)).rowcount
    return n > 0
