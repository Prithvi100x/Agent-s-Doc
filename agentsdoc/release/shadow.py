"""Shadow replay: recent real tasks, replayed on BOTH the baseline and the candidate.

Why: demo traffic is small and synthetic. A 5% canary sees a handful of runs a day, far
too few for a failure-rate test to say anything. Shadow replay takes the last N tasks the
agent saw in production-like use (source real or traffic), runs each one on the baseline
and on the candidate with the SAME seed, and compares the two outcomes task by task. A
paired comparison cancels most of the per-task difficulty noise, so a few dozen pairs
carry as much evidence as hundreds of unpaired canary runs (exact McNemar test on the
discordant pairs; paired t-test on cost).

What it is not: it is not live traffic. The tasks are re-runs of past inputs, so a
change that only matters for new kinds of input is invisible to it, and with the sim
model a fixed seed makes both arms deterministic. The controller therefore still
requires live canary runs at every step; shadow evidence only lowers how many, and can
trigger a rollback on its own when the paired difference is clear.

Safety: replay runs are tagged source="replay", arm "shadow-baseline" / "shadow-canary",
and run with dry_run=True: tools declared risk="high" (Helpdesk's refund) do not execute;
their dry_run handler answers instead (see agentsdoc.tool). Validators and guardrails still
run, so both arms take the same path a live run would. Fixit's tools work on a throwaway
copy of the repository, so they have no side effects to suppress.
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select

from agentsdoc import agents as registry
from agentsdoc import db
from agentsdoc.config import settings
from agentsdoc.db import schema
from agentsdoc.release import ARM_SHADOW_BASELINE, ARM_SHADOW_CANARY

log = logging.getLogger("agentsdoc.release.shadow")

SOURCE = "replay"
TASK_SOURCES = ("real", "traffic")
R = schema.runs


@dataclass
class ShadowResult:
    release_id: str | None
    agent: str
    baseline_version: str
    candidate_version: str
    requested: int
    tasks: list[str] = field(default_factory=list)
    reconstructed: int = 0                  # tasks not in the bank, rebuilt from the stored run input
    pairs: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)   # tasks where one side recorded no run

    def stats(self):
        from agentsdoc.release.controller import shadow_stats
        return shadow_stats(self.pairs)

    def text(self) -> str:
        sim = " [sim model]" if settings().backend == "sim" else ""
        if not self.tasks:
            return f"no real/traffic runs of {self.agent} to replay{sim}"
        s = self.stats()
        out = (f"{s.pairs} paired task(s) replayed on both versions (dry-run){sim}: baseline failed "
               f"{s.baseline_failures}, canary failed {s.canary_failures}; only-canary failures {s.worse}, "
               f"only-baseline failures {s.better} (McNemar one-sided p={s.p_failure:.3f}); "
               f"cost ${s.canary_cost:.5f} vs ${s.baseline_cost:.5f} per task")
        if self.skipped:
            out += f"; {len(self.skipped)} task(s) skipped (no run recorded)"
        if self.reconstructed:
            out += f"; {self.reconstructed} task(s) rebuilt from stored inputs"
        return out


def recent_tasks(agent: str, n: int) -> tuple[list[dict], int]:
    """The agent's last n distinct tasks from real/traffic runs, newest first.
    Returns (tasks, how many were rebuilt from the stored run input)."""
    if n <= 0:
        return [], 0
    with db.engine().connect() as c:
        rows = c.execute(select(R.c.task_id, R.c.task_type, R.c.task_input)
                         .where(R.c.agent == agent, R.c.source.in_(TASK_SOURCES), R.c.task_id.is_not(None),
                                R.c.status.in_(("success", "failed", "error")))
                         .order_by(R.c.started_at.desc()).limit(max(50, n * 20))).mappings().all()
    seen: dict[str, dict] = {}
    for r in rows:
        if r["task_id"] not in seen:
            seen[r["task_id"]] = dict(r)
        if len(seen) >= n:
            break
    try:
        bank = {t["id"]: t for t in registry.get(agent).load_tasks()}
    except Exception as e:  # noqa: BLE001
        log.warning("cannot load the task bank of %s: %s", agent, e)
        bank = {}
    out, rebuilt = [], 0
    for tid, r in seen.items():
        if tid in bank:
            out.append(bank[tid])
        elif r["task_input"] is not None:
            rebuilt += 1
            out.append({"id": tid, "agent": agent, "task_type": r["task_type"], "input": r["task_input"],
                        "checks": [], "set": "replay"})
    return out, rebuilt


def _run_one(agent: str, task: dict, version: str, arm: str, seed: str) -> str | None:
    mod = registry.get(agent)
    run_id = db.new_id()
    try:
        rid = mod.run_task(task, version=version, arm=arm, source=SOURCE, seed=seed, run_id=run_id, dry_run=True)
        run_id = rid if isinstance(rid, str) and rid else run_id
    except Exception as e:  # noqa: BLE001 - the run row records it
        log.warning("shadow %s run of %s raised %s: %s", arm, task.get("id"), type(e).__name__, e)
    with db.engine().connect() as c:
        ok = c.execute(select(R.c.id).where(R.c.id == run_id)).first()
    return run_id if ok else None


def replay_versions(agent: str, baseline: str, candidate: str, tasks: list[dict], *, seed_prefix: str = "shadow",
                    concurrency: int = 4) -> tuple[list[dict], list[str]]:
    """Run every task on both versions with the same seed. Returns (pairs, skipped task ids)."""
    jobs: list[tuple[int, str, str, str]] = []
    for i, t in enumerate(tasks):
        seed = f"{seed_prefix}:{t['id']}"
        jobs.append((i, baseline, ARM_SHADOW_BASELINE, seed))
        jobs.append((i, candidate, ARM_SHADOW_CANARY, seed))
    results: dict[tuple[int, str], str | None] = {}
    with cf.ThreadPoolExecutor(max(1, int(concurrency)), thread_name_prefix="agentsdoc-shadow") as ex:
        futs = {ex.submit(_run_one, agent, tasks[i], v, arm, seed): (i, arm) for i, v, arm, seed in jobs}
        for f in cf.as_completed(futs):
            results[futs[f]] = f.result()
    pairs, skipped = [], []
    for i, t in enumerate(tasks):
        b, k = results.get((i, ARM_SHADOW_BASELINE)), results.get((i, ARM_SHADOW_CANARY))
        if b and k:
            pairs.append({"task_id": t["id"], "baseline_run": b, "canary_run": k})
        else:
            skipped.append(t["id"])
    return pairs, skipped


def replay_release(release_id: str, n: int = 30, concurrency: int = 4) -> ShadowResult:
    """Shadow-replay the agent's last n tasks for a release and store the pairs on it
    (releases.metrics_snapshot["shadow_replay"]); the controller reads them at every tick."""
    from agentsdoc.release.controller import get_release
    rel = get_release(release_id)
    agent = rel["agent"]
    tasks, rebuilt = recent_tasks(agent, n)
    res = ShadowResult(rel["id"], agent, rel["baseline_version"], rel["candidate_version"], n,
                       tasks=[t["id"] for t in tasks], reconstructed=rebuilt)
    prev = ((rel.get("metrics_snapshot") or {}).get("shadow_replay") or {})
    batch = len(prev.get("batches") or [])
    if tasks:
        res.pairs, res.skipped = replay_versions(agent, rel["baseline_version"], rel["candidate_version"], tasks,
                                                 seed_prefix=f"shadow:{rel['id'][:8]}:{batch}",
                                                 concurrency=concurrency)
    T = schema.releases
    with db.engine().begin() as c:
        snap = c.execute(select(T.c.metrics_snapshot).where(T.c.id == rel["id"])).scalar()
        snap = dict(snap) if isinstance(snap, dict) else {}
        rec: dict[str, Any] = dict(snap.get("shadow_replay") or {})
        rec["pairs"] = list(rec.get("pairs") or []) + res.pairs
        rec["batches"] = list(rec.get("batches") or []) + [{
            "at": db.now().isoformat(), "percent": int(rel["canary_percent"] or 0), "requested": n,
            "tasks": len(tasks), "pairs": len(res.pairs), "skipped": len(res.skipped), "rebuilt": rebuilt}]
        rec["percent"] = int(rel["canary_percent"] or 0)
        snap["shadow_replay"] = rec
        c.execute(T.update().where(T.c.id == rel["id"]).values(metrics_snapshot=snap))
    return res
