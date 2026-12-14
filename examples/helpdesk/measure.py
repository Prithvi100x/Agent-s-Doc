"""Measure Helpdesk's pass rate on a task set with the router pinned to one model alias.

    python -m examples.helpdesk.measure --tier small --set golden
    python -m examples.helpdesk.measure --tier big --set adversarial --repeats 3

Like examples/fixit/measure.py: it registers a config version identical to the live one
except that routing.yaml always picks `--tier`, and runs every task pinned to it. Rubric
tasks are scored by the judge too (as the eval runner does). With AGENTSDOC_BACKEND=sim the
numbers describe the sim test double, not a real model, and are labelled as such.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
from collections import defaultdict

from sqlalchemy import select

from examples.fixit.measure import pinned_version
from agentsdoc import db
from agentsdoc.config import settings
from agentsdoc.db import schema


def measure(alias: str, sets: list[str] | None = ("golden",), repeats: int = 1, workers: int = 4,
            seed: str = "measure", use_judge: bool = True, tasks: list[dict] | None = None,
            config_overrides: dict[str, str] | None = None) -> dict:
    from examples.helpdesk.agent import run_task
    from examples.helpdesk.tasks import load_tasks
    from agentsdoc import versioning
    tasks = tasks if tasks is not None else load_tasks(sets=list(sets) if sets else None)
    version = pinned_version(alias, agent="helpdesk")
    if config_overrides:
        version = versioning.register(versioning.apply_changes(versioning.load_files(version), config_overrides),
                                      parent=version, note="measure: config overrides")
    jobs = [(t, r) for t in tasks for r in range(repeats)]
    with cf.ThreadPoolExecutor(max(1, workers)) as ex:
        run_ids = list(ex.map(lambda j: run_task(j[0], version=version, source="eval",
                                                 seed=f"{seed}:{j[0]['id']}:{j[1]}"), jobs))
    with db.engine().connect() as c:
        rows = {r["id"]: dict(r) for r in c.execute(select(schema.runs).where(schema.runs.c.id.in_(run_ids))).mappings()}
    by = defaultdict(lambda: [0, 0])
    checks = defaultdict(lambda: [0, 0])
    failures = defaultdict(int)
    cost = 0.0
    for (t, _), rid in zip(jobs, run_ids):
        r = rows[rid]
        ok = r["status"] == "success"
        if ok and use_judge and t.get("rubric"):
            from agentsdoc.evals.judge import judge
            jr = judge(r["output"] or "", t["rubric"], t, seed=f"judge:{rid}")
            checks["judge"][0] += jr.passed
            checks["judge"][1] += 1
            ok = jr.passed
        for key in ("all", t["category"]):
            by[key][0] += ok
            by[key][1] += 1
        for name, chk in (r["checks"] or {}).items():
            checks[name][0] += bool(chk["passed"])
            checks[name][1] += 1
        if not ok:
            failures[t["id"]] += 1
        cost += r["cost_usd"] or 0.0
    return {"alias": alias, "version": version, "backend": settings().backend, "n": len(jobs),
            "pass_rate": by["all"][0] / max(1, by["all"][1]),
            "by_category": {k: tuple(v) for k, v in by.items() if k != "all"},
            "checks": {k: tuple(v) for k, v in checks.items()}, "failures": dict(failures), "cost_usd": cost,
            "run_ids": run_ids}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", default="small", help="model alias to pin (small, big)")
    ap.add_argument("--set", dest="sets", action="append", help="task set (default golden); repeatable")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", default="measure")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--show-failures", action="store_true")
    a = ap.parse_args()
    res = measure(a.tier, a.sets or ["golden"], a.repeats, a.workers, a.seed, use_judge=not a.no_judge)
    label = " [SIM test double, not a real model]" if res["backend"] == "sim" else ""
    print(f"Helpdesk pass rate on {'+'.join(a.sets or ['golden'])} with router pinned to {res['alias']!r}{label}: "
          f"{res['pass_rate']:.0%} of {res['n']} runs  (cost ${res['cost_usd']:.4f})")
    for cat, (ok, n) in sorted(res["by_category"].items()):
        print(f"  {cat:<15} {ok}/{n}")
    for name, (ok, n) in sorted(res["checks"].items()):
        print(f"  check {name:<21} {ok}/{n}")
    if a.show_failures:
        for tid, n in sorted(res["failures"].items()):
            print(f"  FAIL x{n} {tid}")


if __name__ == "__main__":
    main()
