"""Smoke test for the gateway load generator (tiny n, in-process servers on free ports)."""
from __future__ import annotations

import json
import socket
import threading
import time

import pytest

from loadtest import loadgen


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def servers():
    uvicorn = pytest.importorskip("uvicorn")
    from agentsdoc.gateway.app import app as gw_app
    from loadtest.sim_server import app as sim_app
    started = []
    for app in (gw_app, sim_app):
        port = _free_port()
        srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        th = threading.Thread(target=srv.run, daemon=True)
        th.start()
        started.append((srv, th, f"http://127.0.0.1:{port}"))
    for srv, _, _ in started:
        t0 = time.time()
        while not srv.started and time.time() - t0 < 20:
            time.sleep(0.05)
    yield [u for _, _, u in started]
    for srv, th, _ in started:
        srv.should_exit = True
        th.join(10)


def _corpus(n=6):
    msgs = [{"role": "system", "content": "You are a test."}, {"role": "user", "content": "hello " * 50}]
    return [{"body": {"messages": msgs, "tools": []}, "agent": "fixit", "run": f"r{i % 2}",
             "headers": {"x-agentsdoc-task-type": "bugfix"}} for i in range(n)]


def test_stats_helpers():
    assert loadgen.pct([1, 2, 3, 4], 0.5) == 2.5
    assert loadgen.pct([5], 0.99) == 5
    body, headers = loadgen.request_for(_corpus()[0], {})
    assert body["model"] == "auto" and headers["X-Agentsdoc-Agent"] == "loadtest" and len(headers["X-Agentsdoc-Run-Id"]) == 32


def test_bench_and_ramp_smoke(servers, tmp_path):
    gw, bare = servers
    corpus = _corpus()
    r = loadgen.bench(gw, corpus, concurrency=2, n=8).summary()
    assert r["ok"] == 8 and r["errors"] == 0 and r["p50_ms"] > 0
    assert r["server_overhead_mean_ms"] is not None and r["server_overhead_mean_ms"] > 0
    b = loadgen.bench(bare, corpus, concurrency=2, n=8).summary()
    assert b["ok"] == 8 and b["server_overhead_mean_ms"] is None
    rows, broke = loadgen.ramp(gw, corpus, [1, 2], n_per_level=4, say=lambda s: None)
    assert [x["concurrency"] for x in rows] == [1, 2]
    d = loadgen.direct(corpus, n=5).summary()
    assert d["ok"] == 5
    # the bench result is JSON-serialisable (run_all writes it)
    json.dumps({"rows": rows, "broke": broke})


def test_corpus_roundtrip(tmp_path, monkeypatch):
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _corpus(3)) + "\n")
    assert len(loadgen.load_corpus(p)) == 3
    with pytest.raises(SystemExit):
        loadgen.load_corpus(tmp_path / "missing.jsonl")
