"""A bare OpenAI-compatible model server: the baseline the gateway is compared against.

It answers /v1/chat/completions with the sim model (the generic policy, cheap) and does
nothing else: no routing, no DB, no metrics, no tracing. Two uses in the load test:

* "direct" baseline: the same request corpus sent straight here, over the same HTTP stack and
  the same single uvicorn worker as the gateway, so (gateway - direct) is what Agent’s Doc adds.
* upstream "model provider" with realistic latency: MOCK_LATENCY_S=0.3 makes every answer
  take 300 ms, served concurrently (asyncio.sleep) like a hosted API or a busy Ollama. The
  gateway is pointed at it with AGENTSDOC_BACKEND=local and OLLAMA_URL=http://127.0.0.1:<port>/v1.

    MOCK_LATENCY_S=0.3 uvicorn loadtest.sim_server:app --port 8791
"""
from __future__ import annotations

import asyncio
import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from agentsdoc.llm import approx_tokens, sim

app = FastAPI(title="bare sim model server (load-test baseline)")


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    delay = float(os.environ.get("MOCK_LATENCY_S", "0") or 0)
    if delay:
        await asyncio.sleep(delay)
    model = str(body.get("model") or "small")
    tier = "big" if "big" in model or "8b" in model or "120b" in model else "small"
    resp = sim.complete(tier, {"messages": body.get("messages") or [], "tools": body.get("tools") or []},
                        {"x-agentsdoc-agent": "loadtest"})
    tin = approx_tokens(body.get("messages"))
    resp["usage"] = {"prompt_tokens": tin, "completion_tokens": 20, "total_tokens": tin + 20}
    return JSONResponse(resp)


@app.get("/healthz")
def healthz():
    return {"ok": True}
