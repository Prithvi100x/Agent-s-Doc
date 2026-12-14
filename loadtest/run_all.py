"""Run the whole gateway load test and write a JSON result (docs/results/loadtest.md reports it).

    docker run -d --name agentsdoc-loadtest-pg -p 127.0.0.1:5433:5432 -e POSTGRES_USER=agentsdoc \
        -e POSTGRES_PASSWORD=agentsdoc -e POSTGRES_DB=agentsdoc postgres:16.16-alpine
    python -m loadtest.loadgen corpus --n 1000
    python -m loadtest.run_all --db-url postgresql+psycopg://agentsdoc:agentsdoc@127.0.0.1:5433/agentsdoc \
        --out loadtest/out/result.json [--workers 1] [--label before]

Phases (each server is a real uvicorn process, one worker unless --workers):
  A. overhead, no model latency (AGENTSDOC_BACKEND=sim): 1,000 requests at concurrency 1 to
     (1) the sim called in-process, (2) the bare sim HTTP server, (3) the gateway.
     Added latency = gateway - bare server (same HTTP stack, same worker count).
  B. ramp the gateway (sim, no latency) to find its CPU ceiling.
  C. realistic model latency: an upstream mock provider that answers in MOCK_LATENCY_S (default
     0.3 s) concurrently; the gateway (AGENTSDOC_BACKEND=local, OLLAMA_URL -> mock) vs the mock
     called directly, ramped from 1 to 64 concurrent requests.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import httpx

from loadtest import loadgen

ROOT = Path(__file__).resolve().parent.parent


def _wait(url: str, timeout: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(url + "/healthz", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"{url} did not come up")


def _serve(app: str, port: int, env: dict, workers: int = 1) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "uvicorn", app, "--host", "127.0.0.1", "--port", str(port), "--log-level",
           "warning", "--no-access-log"]
    if workers > 1:
        cmd += ["--workers", str(workers)]
    with open(ROOT / "loadtest" / "out" / f"server-{port}.log", "w") as log:   # Popen keeps its own copy
        p = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env}, stdout=subprocess.DEVNULL, stderr=log)
    _wait(f"http://127.0.0.1:{port}")
    return p


def _register_version(db_url: str) -> str:
    """Register the on-disk config in the gateway's DB, so requests can carry X-Agentsdoc-Version like SDK runs."""
    out = subprocess.run([sys.executable, "-c", "from agentsdoc import versioning; print(versioning.sync_disk())"],
                         cwd=ROOT, env={**os.environ, "AGENTSDOC_DB_URL": db_url}, capture_output=True, text=True,
                         check=True)
    return out.stdout.strip().splitlines()[-1]


def _with_version(corpus: list[dict], vid: str) -> list[dict]:
    return [{**r, "headers": {**r["headers"], "x-agentsdoc-version": vid}} for r in corpus]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-url", default="postgresql+psycopg://agentsdoc:agentsdoc@127.0.0.1:5433/agentsdoc")
    ap.add_argument("--out", type=Path, default=ROOT / "loadtest" / "out" / "result.json")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--ramp-n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--latency", type=float, default=0.3)
    ap.add_argument("--levels", default="1,2,4,8,16,32,64,128")
    ap.add_argument("--latency-levels", default="1,2,4,8,16,32,64")
    ap.add_argument("--phases", default="A,B,C")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    (ROOT / "loadtest" / "out").mkdir(exist_ok=True)
    corpus = loadgen.load_corpus()
    vid = _register_version(a.db_url)
    corpus = _with_version(corpus, vid)
    base_env = {"AGENTSDOC_DB_URL": a.db_url, "AGENTSDOC_TRACING": "0", "AGENTSDOC_SIM_DELAY": "0", "PYTHONUNBUFFERED": "1"}
    res: dict = {"label": a.label, "workers": a.workers, "machine": f"{platform.machine()} {os.cpu_count()} cores, "
                 f"{platform.system()}", "python": platform.python_version(), "n": a.n, "version": vid,
                 "db": a.db_url.split("@")[-1], "phases": {}}
    procs: list[subprocess.Popen] = []
    phases = set(a.phases.split(","))
    try:
        if phases & {"A", "B"}:
            procs.append(_serve("loadtest.sim_server:app", 8791, {**base_env, "MOCK_LATENCY_S": "0"}))
            procs.append(_serve("agentsdoc.gateway.app:app", 8790, {**base_env, "AGENTSDOC_BACKEND": "sim"}, a.workers))
            for url in ("http://127.0.0.1:8791", "http://127.0.0.1:8790"):
                loadgen.bench(url, corpus, 4, 100)   # warm up (imports, DB pool, caches)
        if "A" in phases:
            print("A. overhead at concurrency 1")
            d = loadgen.direct(corpus, a.n).summary()
            bare = loadgen.bench("http://127.0.0.1:8791", corpus, 1, a.n).summary()
            gw = loadgen.bench("http://127.0.0.1:8790", corpus, 1, a.n).summary()
            added = {k: round(gw[k] - bare[k], 2) for k in ("p50_ms", "p95_ms", "p99_ms", "mean_ms")}
            res["phases"]["A"] = {"in_process_sim": d, "bare_http": bare, "gateway": gw, "added_vs_bare": added}
            for name, r in (("in-process sim", d), ("bare HTTP", bare), ("gateway", gw)):
                print(f"  {name:<15} p50 {r['p50_ms']:>7} p95 {r['p95_ms']:>7} p99 {r['p99_ms']:>7} ms  "
                      f"errors {r['errors']}  server overhead {r.get('server_overhead_mean_ms')}")
            print(f"  added by the gateway: {added}")
        if "B" in phases:
            print("B. ramp, gateway, no model latency")
            levels = [int(x) for x in a.levels.split(",")]
            rows, broke = loadgen.ramp("http://127.0.0.1:8790", corpus, levels, a.ramp_n)
            res["phases"]["B"] = {"levels": rows, "breaking_point": broke}
        for p in procs:
            p.terminate()
            p.wait(10)
        procs.clear()
        if "C" in phases:
            print(f"C. model latency {a.latency}s: direct to the mock provider vs through the gateway")
            procs.append(_serve("loadtest.sim_server:app", 8792, {**base_env, "MOCK_LATENCY_S": str(a.latency)}))
            procs.append(_serve("agentsdoc.gateway.app:app", 8793, {**base_env, "AGENTSDOC_BACKEND": "local",
                                                                "OLLAMA_URL": "http://127.0.0.1:8792/v1"}, a.workers))
            loadgen.bench("http://127.0.0.1:8793", corpus, 2, 20)
            levels = [int(x) for x in a.latency_levels.split(",")]
            print(" direct:")
            d_rows, d_broke = loadgen.ramp("http://127.0.0.1:8792", corpus, levels, a.ramp_n // 2)
            print(" gateway:")
            g_rows, g_broke = loadgen.ramp("http://127.0.0.1:8793", corpus, levels, a.ramp_n // 2)
            res["phases"]["C"] = {"latency_s": a.latency, "direct": d_rows, "direct_breaking_point": d_broke,
                                  "gateway": g_rows, "gateway_breaking_point": g_broke}
    finally:
        for p in procs:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {a.out}  [sim model: deterministic test double, not a real LLM]")


if __name__ == "__main__":
    main()
