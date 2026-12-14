"""Self-contained asyncio + httpx load generator for the Agent's Doc gateway (no extra dependencies).

    python -m loadtest.loadgen corpus --n 1000                      # record real agent requests
    python -m loadtest.loadgen bench  --url http://127.0.0.1:8790 -c 8 --n 1000
    python -m loadtest.loadgen ramp   --url http://127.0.0.1:8790 --levels 1,2,4,8,16,32,64
    python -m loadtest.loadgen direct --n 1000                      # in-process sim, no HTTP

Why not Locust or k6: Locust pulls in ~25 packages (gevent, Flask, pyzmq) and monkey-patches the
interpreter; k6 is a separate Go binary and would need the corpus re-encoded for JS. This file
uses only httpx (already an Agent's Doc dependency), records every request's latency exactly, and runs in
the same venv. loadtest/locustfile.py replays the same corpus for people who prefer Locust.

The corpus is ~1,000 chat requests captured from real agent runs (Fixit, Helpdesk and the
OpenAI-Agents-SDK Ledger agent, sim model): real message histories, tool schemas and sizes.
On replay the agent header is rewritten to "loadtest", so the sim answers with its cheap generic
policy: the load test measures the gateway, not the Fixit sim's pytest subprocesses.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
DEFAULT_CORPUS = HERE / "out" / "corpus.jsonl"
KEEP_HEADERS = ("x-agentsdoc-task-type", "x-agentsdoc-hint")


# ----------------------------------------------------------------------------------------------- corpus
def build_corpus(n: int = 1000, out: Path = DEFAULT_CORPUS, seed: int = 7) -> Path:
    """Run agents in-process (sim model) and record every model request the gateway receives."""
    os.environ.setdefault("AGENTSDOC_BACKEND", "sim")
    os.environ.setdefault("AGENTSDOC_GATEWAY_URL", "embedded")
    os.environ.setdefault("AGENTSDOC_TRACING", "0")
    os.environ.setdefault("AGENTSDOC_DB_URL", f"sqlite:///{HERE / 'out' / 'corpus.db'}")
    (HERE / "out").mkdir(exist_ok=True)
    from agentsdoc import agents, llm

    captured: list[dict] = []
    orig = llm.complete

    def capture(alias, body, headers=None, cfg=None):
        h = {k.lower(): v for k, v in (headers or {}).items()}
        captured.append({"body": {k: v for k, v in body.items() if k in ("messages", "tools", "tool_choice",
                                                                          "temperature")},
                         "agent": h.get("x-agentsdoc-agent", ""), "run": h.get("x-agentsdoc-run-id", ""),
                         "headers": {k: h[k] for k in KEEP_HEADERS if h.get(k)}})
        return orig(alias, body, headers, cfg)

    llm.complete = capture
    try:
        rng = random.Random(seed)
        plan = [(a, w) for a, w in (("fixit", 0.45), ("helpdesk", 0.4), ("oss", 0.15)) if a in agents.available()]
        banks = {a: agents.get(a).load_tasks() for a, _ in plan}
        i = 0
        while len(captured) < n:
            a = rng.choices([p[0] for p in plan], weights=[p[1] for p in plan])[0]
            task = rng.choice(banks[a])
            agents.get(a).run_task(task, seed=f"loadtest:{i}", source="eval")
            i += 1
    finally:
        llm.complete = orig
    with out.open("w") as f:
        for rec in captured[:n]:
            f.write(json.dumps(rec) + "\n")
    return out


def load_corpus(path: Path = DEFAULT_CORPUS) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"no corpus at {path}; run: python -m loadtest.loadgen corpus --n 1000")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def request_for(rec: dict, run_ids: dict[str, str]) -> tuple[dict, dict]:
    """(json body, headers) for one replayed request; each recorded run gets a fresh run id."""
    rid = run_ids.setdefault(rec.get("run") or "", uuid.uuid4().hex)
    body = {**rec["body"], "model": "auto"}
    headers = {"X-Agentsdoc-Agent": "loadtest", "X-Agentsdoc-Run-Id": rid, **{k: v for k, v in rec["headers"].items()}}
    return body, headers


# ----------------------------------------------------------------------------------------------- stats
def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


@dataclass
class BenchResult:
    target: str
    concurrency: int
    n: int
    ok: int = 0
    errors: int = 0
    error_kinds: dict[str, int] = field(default_factory=dict)
    duration_s: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)
    server_overhead_ms: float | None = None      # mean, from the gateway's own histogram

    @property
    def throughput(self) -> float:
        return self.ok / self.duration_s if self.duration_s else 0.0

    def summary(self) -> dict:
        lat = self.latencies_ms
        return {"target": self.target, "concurrency": self.concurrency, "n": self.n, "ok": self.ok,
                "errors": self.errors, "error_rate": round(self.errors / self.n, 4) if self.n else 0.0,
                "error_kinds": self.error_kinds, "duration_s": round(self.duration_s, 2),
                "throughput_rps": round(self.throughput, 1),
                "p50_ms": round(pct(lat, 0.5), 2), "p95_ms": round(pct(lat, 0.95), 2),
                "p99_ms": round(pct(lat, 0.99), 2), "mean_ms": round(sum(lat) / len(lat), 2) if lat else None,
                "server_overhead_mean_ms": None if self.server_overhead_ms is None
                else round(self.server_overhead_ms, 3)}


def scrape_overhead(url: str) -> tuple[float, float] | None:
    """(sum, count) of agentsdoc_gateway_overhead_seconds from the gateway's /metrics, if it is a gateway."""
    try:
        text = httpx.get(url.rstrip("/") + "/metrics", timeout=10).text
    except httpx.HTTPError:
        return None
    s = re.search(r"^agentsdoc_gateway_overhead_seconds_sum (\S+)", text, re.MULTILINE)
    c = re.search(r"^agentsdoc_gateway_overhead_seconds_count (\S+)", text, re.MULTILINE)
    return (float(s.group(1)), float(c.group(1))) if s and c else None


# ----------------------------------------------------------------------------------------------- load
async def _bench(url: str, corpus: list[dict], concurrency: int, n: int, timeout: float, offset: int) -> BenchResult:
    res = BenchResult(target=url, concurrency=concurrency, n=n)
    run_ids: dict[str, str] = {}
    reqs = [request_for(corpus[(offset + i) % len(corpus)], run_ids) for i in range(n)]
    queue: asyncio.Queue = asyncio.Queue()
    for r in reqs:
        queue.put_nowait(r)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0), limits=limits) as client:
        async def worker() -> None:
            while True:
                try:
                    body, headers = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                t0 = time.perf_counter()
                try:
                    r = await client.post(endpoint, json=body, headers=headers)
                    dt = (time.perf_counter() - t0) * 1000
                    if r.status_code == 200:
                        res.ok += 1
                        res.latencies_ms.append(dt)
                    else:
                        res.errors += 1
                        k = f"HTTP {r.status_code}"
                        res.error_kinds[k] = res.error_kinds.get(k, 0) + 1
                except httpx.HTTPError as e:
                    res.errors += 1
                    k = type(e).__name__
                    res.error_kinds[k] = res.error_kinds.get(k, 0) + 1

        before = scrape_overhead(url)
        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        res.duration_s = time.perf_counter() - t0
        after = scrape_overhead(url)
        if before and after and after[1] > before[1]:
            res.server_overhead_ms = (after[0] - before[0]) / (after[1] - before[1]) * 1000
    return res


def bench(url: str, corpus: list[dict], concurrency: int = 1, n: int = 1000, timeout: float = 60.0,
          offset: int = 0) -> BenchResult:
    return asyncio.run(_bench(url, corpus, concurrency, n, timeout, offset))


def direct(corpus: list[dict], n: int = 1000) -> BenchResult:
    """Latency of the sim model called in-process (no HTTP, no gateway): the model's own time."""
    os.environ.setdefault("AGENTSDOC_BACKEND", "sim")
    from agentsdoc.llm import sim
    res = BenchResult(target="in-process sim", concurrency=1, n=n)
    t_all = time.perf_counter()
    for i in range(n):
        rec = corpus[i % len(corpus)]
        t0 = time.perf_counter()
        sim.complete("small", rec["body"], {"x-agentsdoc-agent": "loadtest"})
        res.latencies_ms.append((time.perf_counter() - t0) * 1000)
        res.ok += 1
    res.duration_s = time.perf_counter() - t_all
    return res


def ramp(url: str, corpus: list[dict], levels: list[int], n_per_level: int, timeout: float = 60.0,
         p95_factor: float = 10.0, max_error_rate: float = 0.01, say=print) -> tuple[list[dict], dict | None]:
    """Increase concurrency until errors > max_error_rate or p95 > p95_factor x the lowest level's p95."""
    out, broke, base_p95 = [], None, None
    for i, c in enumerate(levels):
        r = bench(url, corpus, c, max(n_per_level, c * 4), timeout, offset=i * 997).summary()
        out.append(r)
        say(f"  c={c:<4} rps {r['throughput_rps']:>7}  p50 {r['p50_ms']:>8} ms  p95 {r['p95_ms']:>8} ms  "
            f"p99 {r['p99_ms']:>8} ms  errors {r['errors']}/{r['n']} {r['error_kinds'] or ''}")
        base_p95 = base_p95 or r["p95_ms"]
        if broke is None and (r["error_rate"] > max_error_rate or r["p95_ms"] > p95_factor * base_p95):
            broke = {"concurrency": c, "reason": "errors" if r["error_rate"] > max_error_rate else
                     f"p95 > {p95_factor:g}x the c={levels[0]} p95", **r}
    return out, broke


# ----------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus")
    c.add_argument("--n", type=int, default=1000)
    c.add_argument("--out", type=Path, default=DEFAULT_CORPUS)
    for name in ("bench", "ramp"):
        b = sub.add_parser(name)
        b.add_argument("--url", default="http://127.0.0.1:8790")
        b.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
        b.add_argument("--n", type=int, default=1000)
        b.add_argument("--timeout", type=float, default=60.0)
        b.add_argument("--json", type=Path, default=None)
        if name == "bench":
            b.add_argument("-c", "--concurrency", type=int, default=1)
        else:
            b.add_argument("--levels", default="1,2,4,8,16,32,64,128")
    d = sub.add_parser("direct")
    d.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    d.add_argument("--n", type=int, default=1000)
    a = ap.parse_args(argv)
    if a.cmd == "corpus":
        p = build_corpus(a.n, a.out)
        print(f"wrote {a.n} requests to {p}")
        return
    corpus = load_corpus(a.corpus)
    if a.cmd == "direct":
        print(json.dumps(direct(corpus, a.n).summary(), indent=1))
    elif a.cmd == "bench":
        r = bench(a.url, corpus, a.concurrency, a.n, a.timeout).summary()
        print(json.dumps(r, indent=1))
        if a.json:
            a.json.write_text(json.dumps(r, indent=1))
    else:
        rows, broke = ramp(a.url, corpus, [int(x) for x in a.levels.split(",")], a.n, a.timeout)
        print("breaking point:", json.dumps(broke) if broke else "none within the tested levels")
        if a.json:
            a.json.write_text(json.dumps({"levels": rows, "breaking_point": broke}, indent=1))
    if os.environ.get("AGENTSDOC_BACKEND", "sim") == "sim":
        print("[sim model: deterministic test double, not a real LLM]", file=sys.stderr)


if __name__ == "__main__":
    main()

