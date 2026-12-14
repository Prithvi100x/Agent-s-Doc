"""Time each step of the gateway's chat handler on its own (the "where the time went" table in
docs/results/loadtest.md). Needs the corpus and a database (AGENTSDOC_DB_URL, e.g. the load-test Postgres).

    AGENTSDOC_DB_URL=postgresql+psycopg://agentsdoc:agentsdoc@127.0.0.1:5433/agentsdoc python -m loadtest.profile_steps
"""
from __future__ import annotations

import os
import time
from collections.abc import Callable

os.environ.setdefault("AGENTSDOC_BACKEND", "sim")
os.environ.setdefault("AGENTSDOC_TRACING", "0")


def timeit(name: str, fn: Callable[[int], object], n: int = 300) -> float:
    fn(0)
    t0 = time.perf_counter()
    for i in range(n):
        fn(i)
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"  {name:<44} {ms:8.3f} ms")
    return ms


def main() -> None:
    from loadtest import loadgen
    from agentsdoc import db, guardrails, llm, release, versioning
    from agentsdoc.gateway import app as g
    vid = versioning.sync_disk()
    reqs = [loadgen.request_for(r, {}) for r in loadgen.load_corpus()[:300]]
    hdrs = [{k.lower(): v for k, v in h.items()} | {"x-agentsdoc-version": vid} for _, h in reqs]
    cfg = llm.load_models_config()
    row = {"run_id": "p" * 32, "version": vid, "task_type": "t", "requested_model": "auto", "model": "small",
           "provider_model": "sim/small", "route_reason": "default", "input_tokens": 1, "output_tokens": 1,
           "cost_usd": 0.0, "latency_ms": 1.0, "status": "ok", "error": None, "fallback_used": False,
           "created_at": db.now()}
    print(f"gateway steps against {os.environ.get('AGENTSDOC_DB_URL', 'default DB')} [sim model]")
    timeit("llm.load_models_config (uncached parse)", lambda i: llm.load_models_config())
    timeit("_models_cfg (cached by mtime)", lambda i: g._models_cfg())
    timeit("_parse_routing_cfg (uncached)", lambda i: g._parse_routing_cfg(vid))
    timeit("_routing_cfg (cached per version)", lambda i: g._routing_cfg(vid))
    timeit("_routing_cfg(None) -> versioning.sync_disk", lambda i: g._routing_cfg(None), 100)
    timeit("_features + router.route", lambda i: g.router.route("bugfix", g._features(reqs[i][0], hdrs[i]),
                                                                 g._routing_cfg(vid)))
    timeit("release.validate_headers", lambda i: release.validate_headers("loadtest", vid, ""))
    timeit("guardrails.day_budget_block", lambda i: guardrails.day_budget_block(vid, "x" * 32, "loadtest"))
    timeit("llm.complete (sim, generic policy)", lambda i: llm.complete("small", reqs[i][0],
                                                                         {"x-agentsdoc-agent": "loadtest"}, cfg))
    timeit("_record_call: llm_calls only (1 commit)", lambda i: g._record_call(row, None))
    timeit("_record_call: + route_features (1 commit)",
           lambda i: g._record_call(row, g._features(reqs[i][0], hdrs[i])))


if __name__ == "__main__":
    main()
