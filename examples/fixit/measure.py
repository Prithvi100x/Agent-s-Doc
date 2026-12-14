"""Measure Fixit's pass rate on a task set with the router pinned to one model alias.

    python -m examples.fixit.measure --tier small --set golden
    python -m examples.fixit.measure --tier big --set golden --workers 4

It registers a candidate config version (the live config with routing.yaml replaced by
`default: <tier>` and no rules) and runs every task pinned to that version, so no
canary or live config change is involved. With AGENTSDOC_BACKEND=sim the numbers describe
the sim test double, not a real model, and are labelled as such.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
from collections import defaultdict

import yaml
from sqlalchemy import select

from agentsdoc import db, versioning
from agentsdoc.config import settings
from agentsdoc.db import schema


def pinned_version(alias: str, agent: str = "fixit") -> str:
    """A config version identical to the live one except that the router always picks `alias`."""
    base = versioning.active_version(agent)
    files = versioning.apply_changes(versioning.load_files(base),
                                     {"routing.yaml": yaml.safe_dump({"default": alias, "rules": []})})
    return versioning.register(files, parent=base, note=f"measure: route everything to {alias}")


def measure(alias: str, sets: list[str] | None = ("golden",), workers: int = 4, seed: str = "measure",
            source: str = "eval", tasks: list[dict] | None = None) -> dict:
    from examples.fixit.agent import run_task
    from examples.fixit.tasks import load_tasks
    tasks = tasks if tasks is not None else load_tasks(sets=list(sets) if sets else None)
    version = pinned_version(alias)
    with cf.ThreadPoolExecutor(max(1, workers)) as ex:
        run_ids = list(ex.map(lambda t: run_task(t, version=version, seed=f"{seed}:{t['id']}", source=source),
                              tasks))
    with db.engine().connect() as c:
        rows = {r["id"]: r for r in c.execute(select(schema.runs).where(schema.runs.c.id.in_(run_ids))).mappings()}
    by = defaultdict(lambda: [0, 0])
    checks = defaultdict(lambda: [0, 0])
    cost = 0.0
    for t, rid in zip(tasks, run_ids):
        r = rows[rid]
        ok = r["status"] == "success"
        for key in ("all", t.get("difficulty") or "?"):
            by[key][0] += ok
            by[key][1] += 1
        for name, chk in (r["checks"] or {}).items():
            checks[name][0] += bool(chk["passed"])
            checks[name][1] += 1
        cost += r["cost_usd"] or 0.0
    return {"alias": alias, "version": version, "backend": settings().backend, "n": len(tasks),
            "pass_rate": by["all"][0] / max(1, by["all"][1]),
            "by_difficulty": {k: (v[0], v[1]) for k, v in by.items() if k != "all"},
            "checks": {k: (v[0], v[1]) for k, v in checks.items()}, "cost_usd": cost, "run_ids": run_ids}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", default="small", help="model alias to pin (small, big)")
    ap.add_argument("--set", dest="sets", action="append", help="task set (default golden); repeatable")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", default="measure")
    a = ap.parse_args()
    res = measure(a.tier, a.sets or ["golden"], a.workers, a.seed)
    label = " [SIM test double, not a real model]" if res["backend"] == "sim" or os.environ.get(
        "AGENTSDOC_BACKEND") == "sim" else ""
    print(f"Fixit pass rate with router pinned to {res['alias']!r}{label}: "
          f"{res['pass_rate']:.0%} of {res['n']} tasks  (cost ${res['cost_usd']:.4f}, version {res['version']})")
    for d in ("easy", "medium", "hard"):
        if d in res["by_difficulty"]:
            ok, n = res["by_difficulty"][d]
            print(f"  {d:<7} {ok}/{n}")
    for name, (ok, n) in sorted(res["checks"].items()):
        print(f"  check {name:<14} {ok}/{n}")


if __name__ == "__main__":
    main()
