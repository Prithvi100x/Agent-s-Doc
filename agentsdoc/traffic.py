"""Synthetic traffic: run a seeded random mix of tasks from the demo agents.

Dashboards and weekly charts need a steady history of runs, so a scheduler (launchd or
cron, see deploy/schedule/) runs this every night. Every run it starts is tagged
source="traffic" so charts can label it as generated, never as real usage.

    from agentsdoc import traffic
    summary = traffic.run_traffic(n=20, agents=["fixit"], concurrency=2, seed=7)
    print(summary.text())
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
import random
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from sqlalchemy import select

from agentsdoc import agents as registry
from agentsdoc import db
from agentsdoc.config import settings
from agentsdoc.db import schema

log = logging.getLogger("agentsdoc.traffic")

SOURCE = "traffic"


@dataclass
class TrafficSummary:
    seed: int
    run_ids: list[str] = field(default_factory=list)
    statuses: dict[str, int] = field(default_factory=dict)
    by_agent: dict[str, dict[str, int]] = field(default_factory=dict)
    crashed: list[str] = field(default_factory=list)   # task ids whose run_task raised
    cost_usd: float = 0.0
    latency_ms: list[float] = field(default_factory=list)
    backend: str = ""
    seconds: float = 0.0

    @property
    def runs(self) -> int:
        return len(self.run_ids) + len(self.crashed)

    @property
    def passed(self) -> int:
        return self.statuses.get("success", 0)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.runs if self.runs else 0.0

    def text(self) -> str:
        label = " [sim test-double model]" if self.backend == "sim" else ""
        lines = [f"synthetic traffic (source=traffic){label}: {self.runs} runs in {self.seconds:.0f}s, "
                 f"pass rate {self.pass_rate:.0%}, cost ${self.cost_usd:.4f}, seed {self.seed}"]
        for agent, st in sorted(self.by_agent.items()):
            n = sum(st.values())
            lines.append(f"  {agent:<10} {n:>4} runs  " + "  ".join(f"{k} {v}" for k, v in sorted(st.items())))
        if self.crashed:
            lines.append(f"  {len(self.crashed)} task(s) crashed before a run was recorded: {self.crashed[:5]}")
        if self.latency_ms:
            lat = sorted(self.latency_ms)
            p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))]
            lines.append(f"  latency p50 {lat[len(lat) // 2]:.0f} ms, p95 {p95:.0f} ms")
        return "\n".join(lines)


def task_pool(agents: Iterable[str] | None = None, exclude_sets: Iterable[str] = ()) -> dict[str, list[dict]]:
    """Tasks per agent from each agent's load_tasks(), minus the excluded sets."""
    names = list(agents) if agents else registry.available()
    excluded = set(exclude_sets or ())
    pool: dict[str, list[dict]] = {}
    for name in names:
        try:
            tasks = registry.get(name).load_tasks()
        except Exception as e:  # noqa: BLE001 - one broken agent must not stop the night's traffic
            log.warning("skipping agent %s: cannot load tasks (%s: %s)", name, type(e).__name__, e)
            continue
        tasks = [t for t in tasks if t.get("set") not in excluded]
        if tasks:
            pool[name] = tasks
    return pool


def _warm_up(agents: list[str]) -> None:
    """Create tables and register the live config once, in this thread, before the workers start.

    On a fresh database, concurrent first use would race on table creation and on
    registering the config version.
    """
    from agentsdoc import release
    db.engine()
    for a in agents:
        try:
            release.pick_version(a, "warm-up")
        except Exception as e:  # noqa: BLE001
            log.warning("warm-up for %s failed: %s", a, e)


def pick(pool: dict[str, list[dict]], n: int, rng: random.Random) -> list[tuple[str, dict]]:
    """n (agent, task) pairs: an agent uniformly at random, then one of its tasks."""
    agents = sorted(pool)
    if not agents:
        return []
    out = []
    for _ in range(n):
        a = rng.choice(agents)
        out.append((a, rng.choice(pool[a])))
    return out


def run_traffic(n: int = 20, agents: Iterable[str] | None = None, concurrency: int = 2, seed: int | None = None,
                exclude_sets: Iterable[str] = (), source: str = SOURCE,
                on_run: Callable[[str, dict, str | None], None] | None = None) -> TrafficSummary:
    """Run one batch of n tasks with `concurrency` worker threads and summarise it."""
    seed = seed if seed is not None else random.SystemRandom().randrange(1, 10**9)
    rng = random.Random(seed)
    summary = TrafficSummary(seed=seed, backend=settings().backend)
    pool = task_pool(agents, exclude_sets)
    jobs = pick(pool, n, rng)
    if not jobs:
        log.warning("no tasks to run (agents=%s, exclude_sets=%s)", agents, list(exclude_sets))
        return summary
    _warm_up(sorted(pool))
    t0 = time.perf_counter()

    def one(i: int, agent: str, task: dict) -> str | None:
        mod = registry.get(agent)
        try:
            rid = mod.run_task(task, source=source, seed=f"traffic:{seed}:{i}")
        except Exception as e:  # noqa: BLE001 - recorded runs already carry their own error
            log.warning("task %s raised %s: %s", task.get("id"), type(e).__name__, e)
            rid = None
        if on_run:
            on_run(agent, task, rid)
        return rid

    with cf.ThreadPoolExecutor(max(1, int(concurrency))) as ex:
        futs = [ex.submit(one, i, a, t) for i, (a, t) in enumerate(jobs)]
        results = [f.result() for f in futs]
    summary.seconds = time.perf_counter() - t0

    for (agent, task), rid in zip(jobs, results):
        if rid is None:
            summary.crashed.append(task.get("id", "?"))
            summary.by_agent.setdefault(agent, {}).setdefault("crashed", 0)
            summary.by_agent[agent]["crashed"] += 1
        else:
            summary.run_ids.append(rid)
    if summary.run_ids:
        t = schema.runs
        with db.engine().connect() as c:
            rows = c.execute(select(t.c.id, t.c.agent, t.c.status, t.c.cost_usd, t.c.latency_ms)
                             .where(t.c.id.in_(summary.run_ids))).mappings().all()
        for r in rows:
            summary.statuses[r["status"]] = summary.statuses.get(r["status"], 0) + 1
            st = summary.by_agent.setdefault(r["agent"], {})
            st[r["status"]] = st.get(r["status"], 0) + 1
            summary.cost_usd += float(r["cost_usd"] or 0.0)
            if r["latency_ms"] is not None:
                summary.latency_ms.append(float(r["latency_ms"]))
    if summary.crashed:
        summary.statuses["crashed"] = len(summary.crashed)
    return summary


def run_loop(n: int = 10, interval_s: float = 600, duration_s: float | None = None, max_batches: int | None = None,
             seed: int | None = None, report: Callable[[TrafficSummary], None] | None = None,
             sleep: Callable[[float], None] = time.sleep, **kw) -> list[TrafficSummary]:
    """Long-running mode: a batch every `interval_s` seconds until duration or max_batches is reached."""
    base = seed if seed is not None else random.SystemRandom().randrange(1, 10**9)
    start = time.monotonic()
    out: list[TrafficSummary] = []
    i = 0
    while True:
        batch_start = time.monotonic()
        s = run_traffic(n=n, seed=base + i, **kw)
        out.append(s)
        if report:
            report(s)
        i += 1
        if max_batches is not None and i >= max_batches:
            break
        if duration_s is not None and time.monotonic() - start + interval_s > duration_s:
            break
        sleep(max(0.0, interval_s - (time.monotonic() - batch_start)))
    return out
