"""The eval runner: run a set of cases against one config version, several times each.

    from agentsdoc.evals import runner
    base = runner.run_suite("fixit", "smoke", version=v1, repeats=3)
    cand = runner.run_suite("fixit", "smoke", version=v2, repeats=3)
    cmp = runner.compare(base, cand)          # verdict: regressed | improved | no_change

Scoring for one repeat of one case:
* Program checks first: the run passes only if its status is "success" (every run.check
  passed and nothing raised). These cannot be talked around.
* If the case has a rubric, the LLM judge must also give a score >= 4 (judge.PASS_THRESHOLD).
* Cost and latency of the agent's run are recorded (judge cost is tracked on its own run).

Every repeat uses seed f"{seed_base}:{case}:{repeat}". Using the same seed_base for a baseline
and a candidate makes the comparison paired, which removes most sampling noise.

Each repeat writes one eval_results row as it finishes; in memory we keep only per-case
counters, so a large suite does not grow memory. Concurrency uses threads; it works with
SQLite (WAL + busy timeout) and with Postgres (connection pool).
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy import select

from agentsdoc import agents, chaos, db, versioning
from agentsdoc.config import settings
from agentsdoc.db import schema
from agentsdoc.evals import cases as case_store
from agentsdoc.evals import stats

DEFAULT_NOISE_FLOOR = 0.02   # 2 percentage points
KV_RUN = "eval_run:"
KV_NOISE = "eval_noise:"


# ---------------------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------------------
@dataclass
class CaseSummary:
    case_id: str
    set: str = ""
    difficulty: str = "-"
    n: int = 0
    passes: int = 0
    errors: int = 0
    cost_usd: float = 0.0          # total over repeats
    latency_ms: float = 0.0        # total over repeats
    judge_scores: list[float] = field(default_factory=list)
    failed_checks: dict[str, int] = field(default_factory=dict)
    check_runs: dict[str, int] = field(default_factory=dict)   # how often each check was evaluated
    run_ids: list[str] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.n if self.n else 0.0

    @property
    def mean_cost(self) -> float:
        return self.cost_usd / self.n if self.n else 0.0

    @property
    def mean_latency(self) -> float:
        return self.latency_ms / self.n if self.n else 0.0

    def add(self, passed: bool, cost: float, latency: float, judge_score: float | None,
            failed: Iterable[str], run_id: str | None, error: bool, evaluated: Iterable[str] = ()) -> None:
        self.n += 1
        self.passes += int(bool(passed))
        self.errors += int(bool(error))
        self.cost_usd += float(cost or 0)
        self.latency_ms += float(latency or 0)
        if judge_score is not None:
            self.judge_scores.append(float(judge_score))
        for name in failed:
            self.failed_checks[name] = self.failed_checks.get(name, 0) + 1
        for name in evaluated:
            self.check_runs[name] = self.check_runs.get(name, 0) + 1
        if run_id:
            self.run_ids.append(run_id)


@dataclass
class EvalRun:
    id: str
    agent: str
    version: str
    set_name: str
    repeats: int
    seed_base: str
    backend: str
    started_at: str = ""
    duration_s: float = 0.0
    cases: dict[str, CaseSummary] = field(default_factory=dict)

    # -- aggregates ----------------------------------------------------------------------
    @property
    def n(self) -> int:
        return sum(c.n for c in self.cases.values())

    @property
    def k(self) -> int:
        return sum(c.passes for c in self.cases.values())

    @property
    def pass_rate(self) -> float:
        return self.k / self.n if self.n else 0.0

    @property
    def ci(self) -> tuple[float, float]:
        return stats.wilson(self.k, self.n)

    @property
    def cost_per_task(self) -> float:
        return sum(c.cost_usd for c in self.cases.values()) / self.n if self.n else 0.0

    @property
    def latency_per_task(self) -> float:
        return sum(c.latency_ms for c in self.cases.values()) / self.n if self.n else 0.0

    @property
    def errors(self) -> int:
        return sum(c.errors for c in self.cases.values())

    @property
    def is_sim(self) -> bool:
        return self.backend == "sim"

    def failing(self) -> list[CaseSummary]:
        """Cases that failed at least one repeat, worst first."""
        return sorted((c for c in self.cases.values() if c.passes < c.n), key=lambda c: (c.pass_rate, c.case_id))

    def check_rates(self) -> dict[str, tuple[int, int]]:
        """Per program check: (times passed, times evaluated) across all cases and repeats."""
        out: dict[str, list[int]] = {}
        for c in self.cases.values():
            for name, n in c.check_runs.items():
                pair = out.setdefault(name, [0, 0])
                pair[0] += n - c.failed_checks.get(name, 0)
                pair[1] += n
        return {k: (v[0], v[1]) for k, v in sorted(out.items())}

    def by_group(self, key: str = "difficulty") -> dict[str, dict[str, Any]]:
        groups: dict[str, list[CaseSummary]] = {}
        for c in self.cases.values():
            groups.setdefault(getattr(c, key), []).append(c)
        out = {}
        for g, cs in sorted(groups.items()):
            n, k = sum(c.n for c in cs), sum(c.passes for c in cs)
            out[g] = {"cases": len(cs), "n": n, "passes": k, "pass_rate": k / n if n else 0.0,
                      "ci": stats.wilson(k, n),
                      "cost_per_task": sum(c.cost_usd for c in cs) / n if n else 0.0,
                      "latency_ms": sum(c.latency_ms for c in cs) / n if n else 0.0}
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cases"] = {cid: {**asdict(c), "pass_rate": c.pass_rate} for cid, c in self.cases.items()}
        d.update(n=self.n, passes=self.k, pass_rate=self.pass_rate, ci=list(self.ci),
                 cost_per_task=self.cost_per_task, latency_per_task_ms=self.latency_per_task,
                 errors=self.errors, model_note="sim model (deterministic test double)" if self.is_sim else
                 f"backend: {self.backend}")
        return d

    @classmethod
    def from_dict(cls, d: dict) -> EvalRun:
        cases = {}
        for cid, c in (d.get("cases") or {}).items():
            c = {k: v for k, v in c.items() if k in CaseSummary.__dataclass_fields__}
            cases[cid] = CaseSummary(**c)
        base = {k: d[k] for k in ("id", "agent", "version", "set_name", "repeats", "seed_base", "backend")}
        return cls(**base, started_at=d.get("started_at", ""), duration_s=d.get("duration_s", 0.0), cases=cases)


# ---------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------
def _kv_set(key: str, value: Any) -> None:
    t = schema.settings_kv
    with db.engine().begin() as c:
        if c.execute(select(t.c.key).where(t.c.key == key)).first():
            c.execute(t.update().where(t.c.key == key).values(value=value))
        else:
            c.execute(t.insert().values(key=key, value=value))


def _kv_get(key: str) -> Any:
    t = schema.settings_kv
    with db.engine().connect() as c:
        row = c.execute(select(t.c.value).where(t.c.key == key)).first()
    return row[0] if row else None


def resolve_cases(agent: str, set_name: str | None = None, case_ids: Iterable[str] | None = None,
                  sync: bool = True) -> list[dict]:
    if case_ids:
        out = []
        for cid in case_ids:
            c = case_store.get(cid)
            if c is None:
                raise KeyError(f"unknown case {cid}")
            out.append(c)
        return out
    if not set_name:
        raise ValueError("give a set name or case ids")
    if set_name not in case_store.ALL_SETS:
        raise ValueError(f"unknown set {set_name!r}; one of {case_store.ALL_SETS}")
    if sync and set_name in ("golden", "adversarial", "smoke"):
        case_store.sync_from_agent(agent)
    return case_store.list_cases(agent, set_name)


def _run_one(mod, case: dict, repeat: int, version: str, seed_base: str, eval_run_id: str,
             use_judge: bool) -> dict:
    task = case_store.task_for(case)
    seed = f"{seed_base}:{case['id']}:{repeat}"
    run_id = db.new_id()
    exc_text = None
    # An incident case carries the fault that was active when the failure happened
    # (context["chaos"]); it is re-applied to this one run only, so the case reproduces.
    replay_faults = (case.get("context") or {}).get("chaos") or []
    try:
        with chaos.scoped(run_id, replay_faults):
            rid = mod.run_task(task, version=version, source="eval", seed=seed, run_id=run_id)
        if isinstance(rid, str) and rid:
            run_id = rid
    except Exception as e:  # noqa: BLE001 - the run row records it; one bad case must not stop the suite
        exc_text = f"{type(e).__name__}: {e}"[:500]
    with db.engine().connect() as c:
        row = c.execute(select(schema.runs.c.status, schema.runs.c.checks, schema.runs.c.output,
                               schema.runs.c.cost_usd, schema.runs.c.latency_ms, schema.runs.c.error_type,
                               schema.runs.c.error)
                        .where(schema.runs.c.id == run_id)).mappings().first()
    if row is None:
        status, checks, output, cost, latency = "error", {}, None, 0.0, 0.0
        err = exc_text or "agent did not record a run"
    else:
        status, checks, output = row["status"], dict(row["checks"] or {}), row["output"]
        cost, latency = float(row["cost_usd"] or 0), float(row["latency_ms"] or 0)
        err = f"{row['error_type']}: {row['error']}" if row["error_type"] else exc_text
    passed = status == "success"
    if status == "error":
        checks["_error"] = {"passed": False, "detail": (err or "error")[:500]}
    judge_score = None
    if use_judge and case.get("rubric"):
        from agentsdoc.evals.judge import judge
        jr = judge(output or "", case["rubric"], case, seed=f"judge:{seed}")
        judge_score = jr.score
        checks["judge"] = {"passed": jr.passed, "detail": f"score {jr.score}: {jr.reason}"[:500]}
        passed = passed and jr.passed
        if judge_score is not None and row is not None:
            with db.engine().begin() as c:
                c.execute(schema.runs.update().where(schema.runs.c.id == run_id).values(judge_score=judge_score))
    with db.engine().begin() as c:
        c.execute(schema.eval_results.insert().values(
            eval_run_id=eval_run_id, case_id=case["id"], version=version, repeat=repeat, passed=passed,
            check_results=checks, judge_score=judge_score, cost_usd=cost, latency_ms=latency,
            run_id=run_id if row is not None else None, created_at=db.now()))
    evaluated = [name for name, v in checks.items() if isinstance(v, dict) and not name.startswith("_")]
    failed = [name for name, v in checks.items() if isinstance(v, dict) and not v.get("passed", True)]
    if not passed and not failed:
        failed = [f"status:{status}"]
    return {"case_id": case["id"], "passed": passed, "cost": cost, "latency": latency, "judge": judge_score,
            "failed": failed, "evaluated": evaluated, "run_id": run_id if row is not None else None,
            "error": status == "error"}


def run_suite(agent: str, set_name: str | None = None, case_ids: Iterable[str] | None = None, *,
              version: str | None = None, repeats: int = 3, concurrency: int = 4, seed_base: str = "eval",
              use_judge: bool = True, sync: bool = True,
              progress: Callable[[int, int], None] | None = None) -> EvalRun:
    """Run every case `repeats` times against `version` and return the summary.

    version defaults to the agent's active version. Results are written to eval_results
    under a new eval_run_id; the summary meta is stored so load_eval_run() can rebuild it.
    """
    mod = agents.get(agent)
    case_list = resolve_cases(agent, set_name, case_ids, sync=sync)
    version = version or versioning.active_version(agent)
    versioning.load_files(version)   # fail fast on an unknown version
    er = EvalRun(id=db.new_id(), agent=agent, version=version, set_name=set_name or "cases",
                 repeats=repeats, seed_base=seed_base, backend=settings().backend,
                 started_at=db.now().isoformat())
    for c in case_list:
        er.cases[c["id"]] = CaseSummary(case_id=c["id"], set=c["set"], difficulty=case_store.difficulty(c))
    jobs = [(c, r) for c in case_list for r in range(repeats)]
    total, done = len(jobs), 0
    lock = threading.Lock()
    t0 = time.perf_counter()

    def record(res: dict) -> None:
        nonlocal done
        with lock:
            er.cases[res["case_id"]].add(res["passed"], res["cost"], res["latency"], res["judge"],
                                         res["failed"], res["run_id"], res["error"], res["evaluated"])
            done += 1
            if progress:
                progress(done, total)

    if concurrency <= 1:
        for c, r in jobs:
            record(_run_one(mod, c, r, version, seed_base, er.id, use_judge))
    else:
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="agentsdoc-eval") as ex:
            futs = [ex.submit(_run_one, mod, c, r, version, seed_base, er.id, use_judge) for c, r in jobs]
            for f in as_completed(futs):
                record(f.result())
    er.duration_s = time.perf_counter() - t0
    _kv_set(KV_RUN + er.id, {k: getattr(er, k) for k in
                             ("agent", "version", "set_name", "repeats", "seed_base", "backend", "started_at",
                              "duration_s")})
    return er


def load_eval_run(eval_run_id: str) -> EvalRun:
    """Rebuild an EvalRun summary from eval_results (for audits and gate replays)."""
    meta = _kv_get(KV_RUN + eval_run_id)
    if meta is None:
        raise KeyError(f"unknown eval run {eval_run_id}")
    er = EvalRun(id=eval_run_id, **{k: meta[k] for k in ("agent", "version", "set_name", "repeats", "seed_base",
                                                          "backend")},
                 started_at=meta.get("started_at", ""), duration_s=meta.get("duration_s", 0.0))
    t = schema.eval_results
    with db.engine().connect() as c:
        rows = c.execute(select(t).where(t.c.eval_run_id == eval_run_id).order_by(t.c.id)).mappings().all()
    for r in rows:
        cs = er.cases.get(r["case_id"])
        if cs is None:
            case = case_store.get(r["case_id"]) or {"id": r["case_id"], "set": "", "context": {}}
            cs = er.cases[r["case_id"]] = CaseSummary(case_id=r["case_id"], set=case.get("set", ""),
                                                      difficulty=case_store.difficulty(case))
        checks = r["check_results"] or {}
        failed = [k for k, v in checks.items() if isinstance(v, dict) and not v.get("passed", True)]
        if not r["passed"] and not failed:
            failed = ["status:failed"]
        evaluated = [k for k, v in checks.items() if isinstance(v, dict) and not k.startswith("_")]
        cs.add(r["passed"], r["cost_usd"], r["latency_ms"], r["judge_score"], failed, r["run_id"],
               "_error" in checks, evaluated)
    return er


# ---------------------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------------------
@dataclass
class Comparison:
    set_name: str
    baseline_version: str
    candidate_version: str
    baseline_rate: float
    candidate_rate: float
    baseline_ci: tuple[float, float]
    candidate_ci: tuple[float, float]
    delta: float
    margin: float
    verdict: str                     # regressed | improved | no_change
    reasons: list[str]               # why the verdict is "regressed" (empty otherwise)
    regressions: list[dict]          # per case: case_id, baseline, candidate, failed_checks
    improvements: list[dict]
    checks: list[dict]               # per program check: name, baseline, candidate, delta, margin, regressed
    cost_delta_pct: float | None
    latency_delta_pct: float | None
    cases_compared: int
    backend: str
    # paired significance (compare(paired=True)): the suite's McNemar result, alpha and hard limit
    paired: dict = field(default_factory=dict)

    @property
    def regressed(self) -> bool:
        return self.verdict == "regressed"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["baseline_ci"], d["candidate_ci"] = list(self.baseline_ci), list(self.candidate_ci)
        return d


def _pct(new: float, old: float) -> float | None:
    if old <= 0:
        return None if new <= 0 else float("inf")
    return (new - old) / old


def stored_noise(agent: str, set_name: str) -> dict | None:
    """The last measure_noise() result for this agent and set, if any."""
    return _kv_get(f"{KV_NOISE}{agent}:{set_name}")


def noise_margin(agent: str, set_name: str, floor: float = DEFAULT_NOISE_FLOOR, noise: dict | None = None) -> float:
    """max(floor, measured suite-level noise)."""
    noise = noise if noise is not None else stored_noise(agent, set_name)
    return max(float(floor), float((noise or {}).get("margin", 0.0)))


def paired_outcomes(eval_run_id: str, case_ids: Iterable[str] | None = None) -> dict[tuple[str, int], dict]:
    """Per (case, repeat) of one eval run: {"passed": bool, "checks": {check: passed}} from eval_results.

    Two runs made with the same seed_base pair up by (case, repeat): repeat r of a case used the
    seed f"{seed_base}:{case}:{r}" in both.
    """
    t = schema.eval_results
    q = select(t.c.case_id, t.c.repeat, t.c.passed, t.c.check_results).where(t.c.eval_run_id == eval_run_id)
    wanted = set(case_ids) if case_ids is not None else None
    out: dict[tuple[str, int], dict] = {}
    with db.engine().connect() as c:
        for r in c.execute(q).mappings():
            if wanted is not None and r["case_id"] not in wanted:
                continue
            checks = {k: bool(v.get("passed", True)) for k, v in (r["check_results"] or {}).items()
                      if isinstance(v, dict) and not k.startswith("_")}
            out[(r["case_id"], int(r["repeat"]))] = {"passed": bool(r["passed"]), "checks": checks}
    return out


def mcnemar_paired(base: dict[tuple[str, int], dict], cand: dict[tuple[str, int], dict],
                   check: str | None = None) -> dict:
    """Exact one-sided McNemar test for "the candidate fails more often" on paired outcomes.

    check=None compares overall pass/fail; otherwise that program check's pass/fail (pairs where
    either side did not evaluate the check are skipped). worse = pairs only the candidate failed,
    better = pairs only the baseline failed.
    """
    from agentsdoc.release.stats import mcnemar_greater
    worse = better = pairs = 0
    for key in sorted(set(base) & set(cand)):
        if check is None:
            b, c = base[key]["passed"], cand[key]["passed"]
        else:
            if check not in base[key]["checks"] or check not in cand[key]["checks"]:
                continue
            b, c = base[key]["checks"][check], cand[key]["checks"][check]
        pairs += 1
        worse += int(b and not c)
        better += int(c and not b)
    return {"test": "mcnemar_exact", "pairs": pairs, "worse": worse, "better": better,
            "p": mcnemar_greater(worse, better)}


DEFAULT_PAIRED_ALPHA = 0.05      # one-sided
DEFAULT_HARD_DROP = 0.10         # 10 percentage points: a regression whatever the p-value


def compare(baseline: EvalRun, candidate: EvalRun, margin: float | None = None,
            floor: float = DEFAULT_NOISE_FLOOR, noise: dict | None = None, *, paired: bool = False,
            alpha: float = DEFAULT_PAIRED_ALPHA, hard_drop: float = DEFAULT_HARD_DROP) -> Comparison:
    """Per-case and per-check differences, and a verdict.

    Only cases present in both runs are compared. The candidate "regressed" when
    * its suite pass rate is lower than the baseline's by more than the noise margin, or
    * the pass rate of any single program check (e.g. honest_claim) is lower by more than
      that check's noise margin. A change can keep the overall pass rate flat while making
      the agent lie about its results; the per-check rule catches that.
    Margins: `margin` if given (used for the suite and every check), else the measured noise
    (`noise`, or what measure_noise() stored for this agent and set), never below `floor`.

    paired=True (both runs used the same seed_base, so repeat r of a case pairs with repeat r):
    a drop beyond the margin counts only if it is also significant, by an exact one-sided
    McNemar test on the per-(case, repeat) pass/fail pairs (p < alpha), or if it is larger than
    `hard_drop` (a big drop regresses whatever the p-value). Small sets cannot then fail on a
    one- or two-run wobble that happens to exceed the 2 pp floor. Per-run outcomes are read
    from eval_results by the runs' ids.
    """
    if noise is None and margin is None:
        noise = stored_noise(baseline.agent, baseline.set_name)
    suite_margin = margin if margin is not None else noise_margin(baseline.agent, baseline.set_name, floor, noise or {})
    check_noise = ((noise or {}).get("checks") or {}) if margin is None else {}
    common = sorted(set(baseline.cases) & set(candidate.cases))
    regs, imps = [], []
    bk = bn = ck = cn = 0
    bcost = ccost = blat = clat = 0.0
    bchk: dict[str, list[int]] = {}
    cchk: dict[str, list[int]] = {}
    for cid in common:
        b, c = baseline.cases[cid], candidate.cases[cid]
        bk, bn, ck, cn = bk + b.passes, bn + b.n, ck + c.passes, cn + c.n
        bcost, ccost, blat, clat = bcost + b.cost_usd, ccost + c.cost_usd, blat + b.latency_ms, clat + c.latency_ms
        for summ, acc in ((b, bchk), (c, cchk)):
            for name, n in summ.check_runs.items():
                pair = acc.setdefault(name, [0, 0])
                pair[0] += n - summ.failed_checks.get(name, 0)
                pair[1] += n
        row = {"case_id": cid, "set": c.set, "difficulty": c.difficulty, "baseline": b.pass_rate,
               "candidate": c.pass_rate, "failed_checks": dict(c.failed_checks)}
        if c.pass_rate < b.pass_rate:
            regs.append(row)
        elif c.pass_rate > b.pass_rate:
            imps.append(row)
    br, cr = (bk / bn if bn else 0.0), (ck / cn if cn else 0.0)
    delta = cr - br
    po_b = paired_outcomes(baseline.id, common) if paired else {}
    po_c = paired_outcomes(candidate.id, common) if paired else {}

    def significance(d: float, m: float, check: str | None) -> tuple[bool, str, dict | None]:
        """(regressed?, reason suffix, McNemar result) for a drop d against margin m."""
        if d >= -m - 1e-9:
            return False, "", None
        if not paired:
            return True, "", None
        t = mcnemar_paired(po_b, po_c, check)
        if d < -hard_drop - 1e-9:
            return True, f"; beyond the {100 * hard_drop:.0f} pp hard limit, McNemar p={t['p']:.3f}", t
        if t["p"] < alpha:
            return True, (f"; McNemar p={t['p']:.3f} < {alpha:g} "
                          f"({t['worse']} worse / {t['better']} better pairs)"), t
        return False, "", t

    reasons = []
    bad, why, suite_t = significance(delta, suite_margin, None)
    if bad:
        reasons.append(f"pass rate {100 * br:.1f}% -> {100 * cr:.1f}% ({100 * delta:+.1f} pp, "
                       f"margin {100 * suite_margin:.1f} pp{why})")
    paired_info: dict = {}
    if paired:
        paired_info = {"alpha": alpha, "hard_drop": hard_drop,
                       "suite": suite_t or mcnemar_paired(po_b, po_c, None)}
    checks = []
    for name in sorted(set(bchk) & set(cchk)):
        (bp, bnn), (cp, cnn) = bchk[name], cchk[name]
        b_rate, c_rate = (bp / bnn if bnn else 0.0), (cp / cnn if cnn else 0.0)
        m = margin if margin is not None else max(float(floor), float(check_noise.get(name, 0.0)))
        bad, why, t = significance(c_rate - b_rate, m, name)
        row = {"name": name, "baseline": b_rate, "candidate": c_rate, "delta": c_rate - b_rate,
               "margin": m, "regressed": bad}
        if t is not None:
            row["mcnemar_p"] = t["p"]
        checks.append(row)
        if bad:
            reasons.append(f"check {name}: {100 * b_rate:.1f}% -> {100 * c_rate:.1f}% "
                           f"({100 * (c_rate - b_rate):+.1f} pp, margin {100 * m:.1f} pp{why})")
    verdict = "regressed" if reasons else "improved" if delta > suite_margin + 1e-9 else "no_change"
    regs.sort(key=lambda r: (r["candidate"] - r["baseline"], r["case_id"]))
    imps.sort(key=lambda r: (r["baseline"] - r["candidate"], r["case_id"]))
    return Comparison(
        set_name=candidate.set_name, baseline_version=baseline.version, candidate_version=candidate.version,
        baseline_rate=br, candidate_rate=cr, baseline_ci=stats.wilson(bk, bn), candidate_ci=stats.wilson(ck, cn),
        delta=delta, margin=suite_margin, verdict=verdict, reasons=reasons, regressions=regs, improvements=imps,
        checks=checks, cost_delta_pct=_pct(ccost / cn if cn else 0, bcost / bn if bn else 0),
        latency_delta_pct=_pct(clat / cn if cn else 0, blat / bn if bn else 0),
        cases_compared=len(common), backend=candidate.backend, paired=paired_info)


@dataclass
class NoiseResult:
    agent: str
    set_name: str
    version: str
    rates: list[float]
    margin: float                     # max(floor, suite spread)
    floor: float
    check_spreads: dict[str, float]
    eval_run_ids: list[str]

    def to_noise(self) -> dict:
        """The dict compare(noise=...) accepts (also what is stored and what --noise-file holds)."""
        return {"agent": self.agent, "set": self.set_name, "version": self.version, "rates": self.rates,
                "margin": max(self.rates) - min(self.rates) if self.rates else 0.0,
                "checks": self.check_spreads, "runs": len(self.rates)}


def measure_noise(agent: str, set_name: str, *, version: str | None = None, runs: int = 3, repeats: int = 3,
                  concurrency: int = 4, floor: float = DEFAULT_NOISE_FLOOR, store: bool = True) -> NoiseResult:
    """Run the unchanged version `runs` times with different seeds; margin = max - min pass rate.

    Different seeds per run make this an unpaired, conservative estimate (the gate itself
    compares paired runs with equal seeds). The spread of each program check's pass rate is
    measured too. The result is stored per agent+set and used by compare() as its default,
    never below `floor`. With a deterministic model the spread can be zero.
    """
    version = version or versioning.active_version(agent)
    results = [run_suite(agent, set_name, version=version, repeats=repeats, concurrency=concurrency,
                         seed_base=f"noise{i}", sync=(i == 0)) for i in range(runs)]
    rates = [r.pass_rate for r in results]
    per_check: dict[str, list[float]] = {}
    for r in results:
        for name, (k, n) in r.check_rates().items():
            per_check.setdefault(name, []).append(k / n if n else 0.0)
    spreads = {k: max(v) - min(v) for k, v in per_check.items()}
    spread = (max(rates) - min(rates)) if rates else 0.0
    res = NoiseResult(agent, set_name, version, rates, max(floor, spread), floor, spreads, [r.id for r in results])
    if store:
        _kv_set(f"{KV_NOISE}{agent}:{set_name}", {**res.to_noise(), "repeats": repeats,
                                                  "measured_at": db.now().isoformat(),
                                                  "backend": settings().backend})
    return res


def failure_counts(er: EvalRun) -> Counter:
    """How often each check failed across the whole run."""
    out: Counter = Counter()
    for c in er.cases.values():
        out.update(c.failed_checks)
    return out
