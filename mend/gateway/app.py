"""The gateway: one OpenAI-compatible endpoint for every model call.

Agents point their OpenAI client's base_url here. Headers carry run context:
  X-Mend-Run-Id, X-Mend-Agent, X-Mend-Task-Type, X-Mend-Version, X-Mend-Hint
The gateway routes ("auto" -> router), applies chaos faults, falls back across
providers, counts tokens and cost, writes an llm_calls row, emits a GenAI "chat"
span, and exposes Prometheus metrics on /metrics.
"""
from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import func, select

from mend import chaos, db, llm, versioning
from mend.config import settings
from mend.db import schema
from mend.gateway import router
from mend.telemetry import ATTR_COST, extract_context, tracer

REQS = Counter("mend_llm_requests_total", "Model calls", ["agent", "model", "status", "arm"])
LAT = Histogram("mend_llm_latency_seconds", "Model call latency", ["model"],
                buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120))
OVERHEAD = Histogram("mend_gateway_overhead_seconds", "Gateway time excluding the model call",
                     buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5))
COST = Counter("mend_llm_cost_usd_total", "Cost in USD", ["agent", "model"])
TOKENS = Counter("mend_llm_tokens_total", "Tokens", ["agent", "model", "direction"])

app = FastAPI(title="Mend gateway", version="0.1.0")


def _features(body: dict, headers: dict) -> dict[str, Any]:
    msgs = body.get("messages") or []
    return {
        "prompt_tokens": llm.approx_tokens(msgs),
        "turn": sum(1 for m in msgs if m.get("role") == "assistant"),
        "tools": len(body.get("tools") or []),
        "hint": headers.get("x-mend-hint"),
    }


def _routing_cfg(version: str | None) -> dict:
    vid = version or versioning.sync_disk()
    try:
        return versioning.get_yaml(vid, "routing.yaml")
    except KeyError:
        return {}


def _day_spend() -> float:
    start = db.now().replace(hour=0, minute=0, second=0, microsecond=0)
    with db.engine().connect() as c:
        v = c.execute(select(func.coalesce(func.sum(schema.llm_calls.c.cost_usd), 0.0))
                      .where(schema.llm_calls.c.created_at >= start)).scalar()
    return float(v or 0)


@app.get("/healthz")
def healthz():
    return {"ok": True, "backend": settings().backend}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models")
def models():
    cfg = llm.load_models_config()
    data = [{"id": a, "object": "model", "owned_by": "mend"} for a in (cfg.get("aliases") or {})]
    data.append({"id": "auto", "object": "model", "owned_by": "mend"})
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    t_start = time.perf_counter()
    body = await request.json()
    headers = {k.lower(): v for k, v in request.headers.items()}
    if body.get("stream"):
        return JSONResponse({"error": {"message": "streaming is not supported by the Mend gateway yet",
                                       "type": "invalid_request_error"}}, status_code=400)
    run_id = headers.get("x-mend-run-id")
    agent = headers.get("x-mend-agent", "")
    task_type = headers.get("x-mend-task-type")
    version = headers.get("x-mend-version")
    arm = headers.get("x-mend-arm", "")
    requested = body.get("model") or "auto"

    cfg = llm.load_models_config()
    if requested in ("auto", "mend-auto", "router"):
        alias, reason = router.route(task_type, _features(body, headers), _routing_cfg(version))
    else:
        alias, reason = requested, "requested"

    # Daily budget across all agents.
    per_day = None
    if version:
        try:
            per_day = (versioning.get_yaml(version, "guardrails.yaml").get("budgets") or {}).get("per_day_usd")
        except Exception:
            per_day = None
    if per_day is not None and _day_spend() >= float(per_day):
        return JSONResponse({"error": {"message": f"daily budget of ${per_day} reached", "type": "budget_exceeded"}},
                            status_code=429)

    alias, body, chaos_id = chaos.apply_model_faults(agent, alias, body, run_id=run_id)
    if chaos_id:
        reason += f";chaos:{chaos_id[:8]}"

    ctx = extract_context(request.headers)
    span = tracer("mend.gateway").start_span(f"chat {alias}", context=ctx, kind=trace.SpanKind.CLIENT)
    span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": alias,
                         "mend.route.reason": reason, "mend.agent": agent})
    if run_id:
        span.set_attribute("mend.run.id", run_id)
    status, err, result = "ok", None, None
    t_model = 0.0
    try:
        t0 = time.perf_counter()
        result = llm.complete(alias, body, headers, cfg)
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
                "mend.fallback_used": result.fallback_used,
            })
        span.end()

    with db.engine().begin() as c:
        c.execute(schema.llm_calls.insert().values(
            run_id=run_id, version=version, task_type=task_type, requested_model=requested, model=alias,
            provider_model=result.provider_model if result else None, route_reason=reason,
            input_tokens=result.input_tokens if result else 0,
            output_tokens=result.output_tokens if result else 0,
            cost_usd=result.cost_usd if result else 0.0,
            latency_ms=result.latency_ms if result else 0.0,
            status=status, error=err, fallback_used=bool(result and result.fallback_used),
            created_at=db.now()))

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
        "x-mend-model": alias, "x-mend-provider-model": result.provider_model,
        "x-mend-cost-usd": f"{result.cost_usd:.8f}", "x-mend-route-reason": reason})


def main() -> None:  # pragma: no cover
    import uvicorn
    import os
    uvicorn.run(app, host=os.environ.get("MEND_GATEWAY_HOST", "127.0.0.1"),
                port=int(os.environ.get("MEND_GATEWAY_PORT", "8787")), log_level="warning")


if __name__ == "__main__":  # pragma: no cover
    main()
