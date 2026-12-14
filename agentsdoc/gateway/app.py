"""The gateway: one OpenAI-compatible endpoint for every model call.

Agents point their OpenAI client's base_url here. Headers carry run context:
  X-Agentsdoc-Run-Id, X-Agentsdoc-Agent, X-Agentsdoc-Task-Type, X-Agentsdoc-Version, X-Agentsdoc-Arm, X-Agentsdoc-Hint
The canary split happens at run start in the SDK (see agentsdoc/release/__init__.py for why);
the gateway honours the run's X-Agentsdoc-Version / X-Agentsdoc-Arm and refuses inconsistent ones.
The gateway routes ("auto" -> router), applies chaos faults, falls back across
providers, counts tokens and cost, writes an llm_calls row, emits a GenAI "chat"
span, and exposes Prometheus metrics on /metrics.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import func, select
from starlette.concurrency import run_in_threadpool

from agentsdoc import chaos, db, guardrails, llm, release, versioning
from agentsdoc.config import settings
from agentsdoc.db import schema
from agentsdoc.gateway import router, router_v2
from agentsdoc.telemetry import ATTR_COST, extract_context, tracer

REQS = Counter("agentsdoc_llm_requests_total", "Model calls", ["agent", "model", "status", "arm"])
LAT = Histogram("agentsdoc_llm_latency_seconds", "Model call latency", ["model"],
                buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120))
OVERHEAD = Histogram("agentsdoc_gateway_overhead_seconds", "Gateway time excluding the model call",
                     buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5))
COST = Counter("agentsdoc_llm_cost_usd_total", "Cost in USD", ["agent", "model"])
TOKENS = Counter("agentsdoc_llm_tokens_total", "Tokens", ["agent", "model", "direction"])

log = logging.getLogger("agentsdoc.gateway")
app = FastAPI(title="Agent’s Doc gateway", version="0.1.0")


def _features(body: dict, headers: dict) -> dict[str, Any]:
    msgs = body.get("messages") or []
    return {
        "prompt_tokens": llm.approx_tokens(msgs),
        "turn": sum(1 for m in msgs if m.get("role") == "assistant"),
        "tools": len(body.get("tools") or []),
        "hint": headers.get("x-agentsdoc-hint"),
        # Router v2 signals (tool use and recent tool errors in the conversation so far).
        **router_v2.message_signals(msgs),
    }


_ROUTING_CACHE: dict[tuple[str, str], dict] = {}


def _routing_cfg(version: str | None) -> dict:
    """routing.yaml of a config version (parsed once per version: versions are immutable)."""
    vid = version or versioning.sync_disk()
    key = (settings().db_url, vid)
    hit = _ROUTING_CACHE.get(key)
    if hit is None:
        hit = _parse_routing_cfg(vid)
        if len(_ROUTING_CACHE) > 256:
            _ROUTING_CACHE.clear()
        _ROUTING_CACHE[key] = hit
    return hit


def _parse_routing_cfg(vid: str) -> dict:
    try:
        cfg = versioning.get_yaml(vid, "routing.yaml")
    except KeyError:
        return {}
    # Router v2: a classifier file named in routing.yaml is read from the SAME config version,
    # so a canary or an eval variant pins the exact model it was tested with.
    clf = (cfg or {}).get("classifier")
    if isinstance(clf, str) and clf.endswith(".json"):
        try:
            cfg = {**cfg, "classifier": json.loads(versioning.get_text(vid, clf))}
        except (KeyError, ValueError, TypeError):
            pass  # not in this version: router_v2 looks on disk, then falls back to the rules
    return cfg


_MODELS_CACHE: dict[str, tuple[tuple[int, int], dict]] = {}


def _models_cfg() -> dict:
    """config/models.yaml, re-parsed only when the file changes (it used to be parsed on every call)."""
    path = settings().config_dir / "models.yaml"
    try:
        st = path.stat()
    except OSError:
        return llm.load_models_config()
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _MODELS_CACHE.get(str(path))
    if hit is None or hit[0] != stamp:
        hit = (stamp, llm.load_models_config())
        _MODELS_CACHE[str(path)] = hit
    return hit[1]


def _day_spend() -> float:
    start = db.now().replace(hour=0, minute=0, second=0, microsecond=0)
    with db.engine().connect() as c:
        v = c.execute(select(func.coalesce(func.sum(schema.llm_calls.c.cost_usd), 0.0))
                      .where(schema.llm_calls.c.created_at >= start)).scalar()
    return float(v or 0)


def _record_call(row: dict, feats: dict | None) -> None:
    """Write the llm_calls row and, for routed calls in a run, the router's training features
    (route_features, read by `agentsdoc router train`) in ONE transaction: one commit per call.
    If the features insert fails (e.g. a DB role without INSERT on route_features), the call
    row is still written on its own; the features are best effort."""
    call = schema.llm_calls.insert().values(**row)
    if feats is not None:
        rf = schema.route_features.insert().values(
            run_id=row["run_id"], task_type=row["task_type"], model=row["model"],
            route_reason=(row["route_reason"] or "")[:256], features=dict(feats), created_at=row["created_at"])
        try:
            with db.engine().begin() as c:
                c.execute(call)
                c.execute(rf)
            return
        except Exception as e:  # noqa: BLE001 - fall back to the call row alone
            log.debug("route_features not written: %s", e)
    with db.engine().begin() as c:
        c.execute(call)


@app.get("/healthz")
def healthz():
    return {"ok": True, "backend": settings().backend}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models")
def models():
    cfg = llm.load_models_config()
    data = [{"id": a, "object": "model", "owned_by": "agentsdoc"} for a in (cfg.get("aliases") or {})]
    data.append({"id": "auto", "object": "model", "owned_by": "agentsdoc"})
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    t_start = time.perf_counter()
    body = await request.json()
    headers = {k.lower(): v for k, v in request.headers.items()}
    if body.get("stream"):
        return JSONResponse({"error": {"message": "streaming is not supported by the Agent’s Doc gateway yet",
                                       "type": "invalid_request_error"}}, status_code=400)
    run_id = headers.get("x-agentsdoc-run-id")
    agent = headers.get("x-agentsdoc-agent", "")
    task_type = headers.get("x-agentsdoc-task-type")
    version = headers.get("x-agentsdoc-version")
    arm = headers.get("x-agentsdoc-arm", "")
    requested = body.get("model") or "auto"
    bad = release.validate_headers(agent, version, arm)
    if bad:
        REQS.labels(agent, requested, "rejected", "invalid").inc()
        return JSONResponse({"error": {"message": bad, "type": "invalid_request_error"}}, status_code=400)

    cfg = _models_cfg()
    feats = None
    if requested in ("auto", "agentsdoc-auto", "router"):
        feats = _features(body, headers)
        alias, reason = router.route(task_type, feats, _routing_cfg(version))
    else:
        alias, reason = requested, "requested"

    # Daily budget: only spend from counted sources (real + traffic by default) counts, and only
    # calls from counted sources are refused, so evals, replays and sim work never block.
    blocked = guardrails.day_budget_block(version, run_id, agent) if version else None
    if blocked:
        return JSONResponse({"error": {"message": blocked, "type": "budget_exceeded"}}, status_code=429)

    alias, body, chaos_id = chaos.apply_model_faults(agent, alias, body, run_id=run_id)
    if chaos_id:
        reason += f";chaos:{chaos_id[:8]}"

    ctx = extract_context(request.headers)
    span = tracer("agentsdoc.gateway").start_span(f"chat {alias}", context=ctx, kind=trace.SpanKind.CLIENT)
    span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": alias,
                         "agentsdoc.route.reason": reason, "agentsdoc.agent": agent})
    if run_id:
        span.set_attribute("agentsdoc.run.id", run_id)
    status, err, result = "ok", None, None
    t_model = 0.0
    try:
        t0 = time.perf_counter()
        # Blocking (sync httpx to the provider): run it in the threadpool so one slow model call
        # does not stall every other request on this worker (docs/results/loadtest.md).
        result = await run_in_threadpool(llm.complete, alias, body, headers, cfg)
        t_model = time.perf_counter() - t0
    except llm.ModelUnavailable as e:
        status, err = "error", str(e)
        span.set_status(trace.Status(trace.StatusCode.ERROR, err))
    finally:
        if result:
            span.set_attributes({
                "gen_ai.response.model": result.provider_model,
                "gen_ai.usage.input_tokens": result.input_tokens,
                "gen_ai.usage.output_tokens": result.output_tokens,
                ATTR_COST: result.cost_usd,
                "agentsdoc.fallback_used": result.fallback_used,
            })
        span.end()

    row = {
        "run_id": run_id, "version": version, "task_type": task_type, "requested_model": requested,
        "model": alias, "provider_model": result.provider_model if result else None, "route_reason": reason,
        "input_tokens": result.input_tokens if result else 0,
        "output_tokens": result.output_tokens if result else 0,
        "cost_usd": result.cost_usd if result else 0.0,
        "latency_ms": result.latency_ms if result else 0.0,
        "status": status, "error": err, "fallback_used": bool(result and result.fallback_used),
        "created_at": db.now()}
    await run_in_threadpool(_record_call, row, feats if (feats is not None and run_id) else None)

    REQS.labels(agent, alias, status, arm).inc()
    if result is None:
        OVERHEAD.observe(time.perf_counter() - t_start)
        return JSONResponse({"error": {"message": err, "type": "model_unavailable"}}, status_code=503)
    LAT.labels(alias).observe(result.latency_ms / 1000)
    COST.labels(agent, alias).inc(result.cost_usd)
    TOKENS.labels(agent, alias, "input").inc(result.input_tokens)
    TOKENS.labels(agent, alias, "output").inc(result.output_tokens)
    OVERHEAD.observe(max(0.0, time.perf_counter() - t_start - t_model))
    return JSONResponse(result.response, headers={
        "x-agentsdoc-model": alias, "x-agentsdoc-provider-model": result.provider_model,
        "x-agentsdoc-cost-usd": f"{result.cost_usd:.8f}", "x-agentsdoc-route-reason": reason})


def main() -> None:  # pragma: no cover
    import uvicorn
    import os
    uvicorn.run(app, host=os.environ.get("AGENTSDOC_GATEWAY_HOST", "127.0.0.1"),
                port=int(os.environ.get("AGENTSDOC_GATEWAY_PORT", "8787")), log_level="warning")


if __name__ == "__main__":  # pragma: no cover
    main()
