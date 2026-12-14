"""Train and evaluate router v2 (agentsdoc/gateway/router_v2.py) from eval runs.

    agentsdoc router train --agent fixit                # collect, fit, sweep threshold, evaluate, report
    agentsdoc router train --agent fixit --apply        # ... and switch routing.yaml to v2 if it wins

Pipeline (every step uses only TRAIN tasks until step 5):
1. Data. On the train split (tasks whose set is not the eval set, e.g. Fixit's "bank"), run three
   routing variants of the current config: small-only, big-only, and "explore" (each auto call
   goes to small or big at random, deterministically from the request). The gateway stores the
   features it saw for each routed call (table route_features); a call's label is whether its
   run succeeded (program checks). Small-only/big-only runs give the two ends; explore runs are
   what make per-call credit possible: they show what happens to a run when ONE call is small
   while its neighbours vary, which small-only data alone cannot separate.
2. Fit. Logistic regression of run success on the features of calls that went to the small
   model (weight 1/#small calls of the run, so every run counts once).
3. Threshold. Sweep thresholds on the train tasks (fresh seeds, paired with a big-only bar run on
   the same seeds); pick the cheapest whose pass rate is within the noise margin of big-only.
4. Model file. Write config/router_v2.json (weights, spec, threshold, provenance, sweep table).
5. Held-out evaluation on the eval set (default "golden", tasks never seen in 1-3): router v1
   (current routing.yaml), router v2, small-only, big-only, same seeds, 95% Wilson CIs.
6. Adopt only if v2 beats v1 on the held-out set (lower cost with pass rate not worse beyond the
   noise margin, or a better pass rate beyond the margin at no extra cost). --apply then writes
   routing.yaml with `classifier: router_v2.json` (task-specific rules removed, generic rules kept).

Results with AGENTSDOC_BACKEND=sim are labelled as sim everywhere.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from agentsdoc import agents, db, versioning
from agentsdoc.config import settings
from agentsdoc.db import schema
from agentsdoc.evals import stats
from agentsdoc.evals.routing_compare import variant_files
from agentsdoc.gateway import router_v2

log = logging.getLogger("agentsdoc.router_train")
MODEL_FILE = "router_v2.json"
DEFAULT_THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_MARGIN = 0.03       # measured suite noise for Fixit is ~3 pp (docs/results/routing-v1.md)


# ----------------------------------------------------------------------------------------------
# Running tasks (the train split is not an eval set, so this is a small runner of its own)
# ----------------------------------------------------------------------------------------------
@dataclass
class Outcome:
    agent: str
    task_id: str
    variant: str
    repeat: int
    run_id: str
    passed: bool
    cost_usd: float
    latency_ms: float


@dataclass
class VariantStats:
    name: str
    n: int = 0
    k: int = 0
    cost: float = 0.0
    latency: float = 0.0
    version: str = ""

    def add(self, o: Outcome) -> None:
        self.n += 1
        self.k += int(o.passed)
        self.cost += o.cost_usd
        self.latency += o.latency_ms

    @property
    def pass_rate(self) -> float:
        return self.k / self.n if self.n else 0.0

    @property
    def ci(self) -> tuple[float, float]:
        return stats.wilson(self.k, self.n)

    @property
    def cost_per_task(self) -> float:
        return self.cost / self.n if self.n else 0.0


def run_tasks(agent: str, tasks: list[dict], version: str, variant: str, *, repeats: int = 1,
              seed_base: str = "router-train", concurrency: int = 4,
              progress: Callable[[str], None] | None = None) -> list[Outcome]:
    """Run each task `repeats` times on `version`; seeds f"{seed_base}:{task}:{repeat}" (paired across variants)."""
    mod = agents.get(agent)
    jobs = [(t, r) for t in tasks for r in range(repeats)]
    out: list[Outcome] = []
    lock = threading.Lock()

    def one(task: dict, rep: int) -> Outcome:
        run_id = db.new_id()
        try:
            rid = mod.run_task(task, version=version, source="eval", seed=f"{seed_base}:{task['id']}:{rep}",
                               run_id=run_id)
            run_id = rid if isinstance(rid, str) and rid else run_id
        except Exception as e:  # noqa: BLE001 - the run row (or its absence) records the failure
            log.debug("router-train run %s failed: %s", run_id, e)
        with db.engine().connect() as c:
            row = c.execute(select(schema.runs.c.status, schema.runs.c.cost_usd, schema.runs.c.latency_ms)
                            .where(schema.runs.c.id == run_id)).first()
        if row is None:
            return Outcome(agent, task["id"], variant, rep, run_id, False, 0.0, 0.0)
        return Outcome(agent, task["id"], variant, rep, run_id, row[0] == "success", float(row[1] or 0),
                       float(row[2] or 0))

    with ThreadPoolExecutor(max_workers=max(1, concurrency), thread_name_prefix="agentsdoc-rtrain") as ex:
        futs = [ex.submit(one, t, r) for t, r in jobs]
        for f in as_completed(futs):
            o = f.result()
            with lock:
                out.append(o)
    if progress:
        s = summarize(out)[variant]
        progress(f"  {agent:<9} {variant:<14} {s.n:>4} runs  pass {100 * s.pass_rate:5.1f}%  "
                 f"cost/task ${s.cost_per_task:.5f}")
    return out


def summarize(outcomes: list[Outcome]) -> dict[str, VariantStats]:
    res: dict[str, VariantStats] = {}
    for o in outcomes:
        res.setdefault(o.variant, VariantStats(o.variant)).add(o)
    return res


# ----------------------------------------------------------------------------------------------
# Config variants
# ----------------------------------------------------------------------------------------------
def _routing(files: dict[str, str]) -> dict:
    return yaml.safe_load(files.get("routing.yaml", "")) or {}


def generic_rules(cfg: dict) -> list[dict]:
    """Rules that do not name a task type (long context, hint, stuck): kept in front of v2."""
    return [r for r in (cfg.get("rules") or []) if "task_type" not in (r.get("when") or {})]


def v2_routing_yaml(cfg: dict, classifier: Any, note: str) -> str:
    out = dict(cfg)
    out["rules"] = generic_rules(cfg)
    out.pop("task_types", None)
    out["classifier"] = classifier
    out.setdefault("default", "small")
    return note + yaml.safe_dump(out, sort_keys=False, width=110)


def explore_files(files: dict[str, str], p_big: float = 0.5) -> dict[str, str]:
    cfg = _routing(files)
    cfg["rules"], cfg["default"] = [], "small"
    cfg.pop("task_types", None)
    cfg["classifier"] = {"kind": "explore", "p_big": p_big, "salt": "router-train"}
    return {**files, "routing.yaml": "# Training-data variant: random small/big per call (agentsdoc router train).\n"
            + yaml.safe_dump(cfg, sort_keys=False)}


def v2_files(files: dict[str, str], model: dict, *, inline: bool) -> dict[str, str]:
    """Config with router v2: inline model (sweep variants) or router_v2.json + classifier key."""
    cfg = _routing(files)
    if inline:
        text = v2_routing_yaml(cfg, model, f"# Router v2 sweep variant, threshold {model['threshold']}.\n")
        return {**files, "routing.yaml": text}
    head = ("# Router v2: a classifier trained on eval results (agentsdoc router train) decides per call whether\n"
            "# the small model is enough; see docs/results/routing-v2.md. Generic rules still run first.\n")
    return {**files, "routing.yaml": v2_routing_yaml(cfg, MODEL_FILE, head),
            MODEL_FILE: json.dumps(model, indent=1, sort_keys=False) + "\n"}


# ----------------------------------------------------------------------------------------------
# Training data and fitting
# ----------------------------------------------------------------------------------------------
def training_rows(outcomes: list[Outcome], model_alias: str = "small") -> list[tuple[str | None, dict, int, float, str]]:
    """(task_type, features, label, weight, task_id) for every routed call that went to `model_alias`."""
    by_run = {o.run_id: o for o in outcomes}
    rows: list[tuple[str | None, dict, str]] = []
    t = schema.route_features
    ids = list(by_run)
    with db.engine().connect() as c:
        for i in range(0, len(ids), 500):
            for r in c.execute(select(t.c.run_id, t.c.task_type, t.c.model, t.c.features)
                               .where(t.c.run_id.in_(ids[i:i + 500]))).mappings():
                if r["model"] == model_alias:
                    rows.append((r["task_type"], dict(r["features"] or {}), r["run_id"]))
    per_run: dict[str, int] = defaultdict(int)
    for _, _, rid in rows:
        per_run[rid] += 1
    return [(tt, f, int(by_run[rid].passed), 1.0 / per_run[rid], by_run[rid].task_id) for tt, f, rid in rows]


def fit(rows: list[tuple], *, l2: float = 1.0, epochs: int = 400,
        threshold: float = 0.5, min_count: int = 5) -> dict:
    spec = router_v2.build_spec([(r[0], r[1]) for r in rows], min_count=min_count)
    X = [router_v2.featurize(r[0], r[1], spec) for r in rows]
    y = [int(r[2]) for r in rows]
    w = [float(r[3]) if len(r) > 3 else 1.0 for r in rows]
    weights, bias = router_v2.fit_logreg(X, y, w, l2=l2, epochs=epochs)
    return {"kind": router_v2.MODEL_KIND, "format": router_v2.FORMAT_VERSION, "small": "small", "big": "big",
            "threshold": threshold, "spec": spec, "bias": bias, "weights": weights}


def cv_log_loss(rows_by_task: dict[str, list], folds: int = 5, **kw) -> tuple[float, float]:
    """Task-grouped k-fold log loss of the model vs a constant (base-rate) predictor."""
    tasks = sorted(rows_by_task)
    ll_m = ll_c = 0.0
    n = 0
    for k in range(folds):
        test_t = set(tasks[k::folds])
        train = [r for t in tasks if t not in test_t for r in rows_by_task[t]]
        test = [r for t in test_t for r in rows_by_task[t]]
        if not train or not test:
            continue
        m = fit(train, **kw)
        base = sum(r[2] * r[3] for r in train) / sum(r[3] for r in train)
        for tt, f, yv, *_ in test:
            p = min(max(router_v2.probability(m, tt, f), 1e-6), 1 - 1e-6)
            q = min(max(base, 1e-6), 1 - 1e-6)
            ll_m -= yv * math.log(p) + (1 - yv) * math.log(1 - p)
            ll_c -= yv * math.log(q) + (1 - yv) * math.log(1 - q)
            n += 1
    return (ll_m / n, ll_c / n) if n else (float("nan"), float("nan"))


# ----------------------------------------------------------------------------------------------
# The pipeline
# ----------------------------------------------------------------------------------------------
@dataclass
class TrainResult:
    agents: list[str]
    backend: str
    model: dict
    data: dict[str, Any]
    sweep: list[dict]
    chosen_threshold: float
    eval_set: str = "golden"
    heldout: dict[str, dict[str, Any]] = field(default_factory=dict)   # agent -> variant -> stats
    adopt: bool = False
    adopt_reason: str = ""
    versions: dict[str, str] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _split(agent: str, eval_set: str, max_train: int | None) -> tuple[list[dict], list[dict]]:
    tasks = agents.get(agent).load_tasks()
    train = [t for t in tasks if t.get("set") not in (eval_set, "adversarial")]
    test = [t for t in tasks if t.get("set") == eval_set]
    if max_train:
        train = train[:max_train]
    return train, test


def choose_threshold(sweep: list[dict], bar: float, margin: float) -> tuple[float, str]:
    ok = [s for s in sweep if s["pass_rate"] >= bar - margin]
    if ok:
        best = min(ok, key=lambda s: (s["cost_per_task"], -s["pass_rate"]))
        return best["threshold"], (f"cheapest threshold with pass rate within {100 * margin:.0f} pp of big-only "
                                   f"({100 * bar:.1f}%)")
    best = max(sweep, key=lambda s: (s["pass_rate"], -s["cost_per_task"]))
    return best["threshold"], "no threshold reached big-only minus the margin; took the best pass rate"


def adoption(v1: dict, v2: dict, big: dict, margin: float) -> tuple[bool, str]:
    """Does v2 beat v1 on the held-out set? (pass rates and cost per task of one agent)

    Beats = pass rate not lower than v1's by more than the noise margin, AND either cheaper than v1
    or better than v1 by more than the margin. A remaining gap to big-only is reported, not a veto:
    the question is whether v2 should replace v1.
    """
    d_pass = v2["pass_rate"] - v1["pass_rate"]
    cheaper = v2["cost_per_task"] < v1["cost_per_task"]
    gap = big["pass_rate"] - v2["pass_rate"]
    note = (f"; still {100 * gap:.1f} pp below big-only (more than the {100 * margin:.0f} pp margin)"
            if gap > margin else "")
    if d_pass < -margin:
        return False, f"v2 pass rate is {100 * -d_pass:.1f} pp below v1 (more than the {100 * margin:.0f} pp margin)"
    if cheaper:
        return True, (f"v2 costs {100 * (1 - v2['cost_per_task'] / v1['cost_per_task']):.0f}% less than v1 with a "
                      f"pass rate {100 * d_pass:+.1f} pp (within the {100 * margin:.0f} pp margin){note}")
    if d_pass > margin:
        return True, (f"v2 passes {100 * d_pass:.1f} pp more than v1 at {v2['cost_per_task'] / v1['cost_per_task']:.0%}"
                      f" of its cost{note}")
    return False, (f"v2 is not cheaper than v1 (${v2['cost_per_task']:.5f} vs ${v1['cost_per_task']:.5f}) and not "
                   f"better beyond the margin ({100 * d_pass:+.1f} pp)")


def train_router(agent_names: list[str], *, eval_set: str = "golden", explore_repeats: int = 2,
                 sweep_repeats: int = 1, eval_repeats: int = 3, thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
                 margin: float = DEFAULT_MARGIN, concurrency: int = 4, max_train: int | None = None,
                 l2: float = 1.0, epochs: int = 400, evaluate: bool = True,
                 progress: Callable[[str], None] | None = None) -> TrainResult:
    say = progress or (lambda s: None)
    t0 = time.perf_counter()
    base = versioning.sync_disk()
    files = versioning.load_files(base)
    vids = {
        "small-only": versioning.register(variant_files(files, "small"), parent=base, note="router-train: small-only"),
        "big-only": versioning.register(variant_files(files, "big"), parent=base, note="router-train: big-only"),
        "explore": versioning.register(explore_files(files), parent=base, note="router-train: explore"),
    }
    splits = {a: _split(a, eval_set, max_train) for a in agent_names}

    # 1. training data
    say("1. collecting training data on the train split")
    data_out: list[Outcome] = []
    for a in agent_names:
        train, _ = splits[a]
        for name, reps in (("small-only", 1), ("big-only", 1), ("explore", explore_repeats)):
            data_out += run_tasks(a, train, vids[name], name, repeats=reps, seed_base="rt-data",
                                  concurrency=concurrency, progress=say)
    rows = training_rows([o for o in data_out if o.variant in ("small-only", "explore")])
    if not rows:
        raise RuntimeError("no routed small-model calls were recorded; is the agent using model='auto'?")

    # 2. fit
    say(f"2. fitting logistic regression on {len(rows)} small-model calls")
    model = fit(rows, l2=l2, epochs=epochs)
    by_task: dict[str, list] = defaultdict(list)
    for r in rows:
        by_task[r[4]].append(r)
    cv_m, cv_c = cv_log_loss(by_task, l2=l2, epochs=max(100, epochs // 2)) if len(by_task) >= 5 else (None, None)

    # 3. threshold sweep on the train tasks (fresh seeds, paired with a big-only bar)
    say("3. threshold sweep on the train split")
    sweep_out: list[Outcome] = []
    for a in agent_names:
        train, _ = splits[a]
        sweep_out += run_tasks(a, train, vids["big-only"], "big-only", repeats=sweep_repeats, seed_base="rt-sweep",
                               concurrency=concurrency, progress=say)
        sweep_out += run_tasks(a, train, vids["small-only"], "small-only", repeats=sweep_repeats,
                               seed_base="rt-sweep", concurrency=concurrency, progress=say)
    sweep: list[dict] = []
    for th in thresholds:
        m = {**model, "threshold": th}
        vid = versioning.register(v2_files(files, m, inline=True), parent=base, note=f"router-train: v2 t={th}")
        outs: list[Outcome] = []
        for a in agent_names:
            outs += run_tasks(a, splits[a][0], vid, f"v2@{th}", repeats=sweep_repeats, seed_base="rt-sweep",
                              concurrency=concurrency, progress=say)
        sweep_out += outs
        s = summarize(outs)[f"v2@{th}"]
        sweep.append({"threshold": th, "version": vid, "n": s.n, "pass_rate": s.pass_rate, "ci": list(s.ci),
                      "cost_per_task": s.cost_per_task, "big_share": _big_share([o.run_id for o in outs])})
    ss = summarize(sweep_out)
    bar = ss["big-only"].pass_rate
    chosen, why = choose_threshold(sweep, bar, margin)
    say(f"   chosen threshold {chosen}: {why}")

    model.update({
        "threshold": chosen,
        "trained_at": db.now().isoformat(timespec="seconds"),
        "backend": settings().backend,
        "agents": agent_names,
        "train_split": {a: f"{len(splits[a][0])} tasks (sets != {eval_set})" for a in agent_names},
        "rows": len(rows),
        "positive_rate": round(sum(r[2] * r[3] for r in rows) / sum(r[3] for r in rows), 4),
        "cv_log_loss": None if cv_m is None else {"model": round(cv_m, 4), "base_rate": round(cv_c, 4)},
        "threshold_rule": f"small unless P(success | small) < threshold; {why}",
        "sweep": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items() if k != "version"}
                  for s in sweep],
        "sweep_bar": {"big-only": round(bar, 4), "small-only": round(ss["small-only"].pass_rate, 4),
                      "big_only_cost": round(ss["big-only"].cost_per_task, 6),
                      "small_only_cost": round(ss["small-only"].cost_per_task, 6), "margin": margin},
    })
    res = TrainResult(agents=agent_names, backend=settings().backend, model=model,
                      data={**{k: {"n": v.n, "pass_rate": v.pass_rate, "cost_per_task": v.cost_per_task}
                               for k, v in summarize(data_out).items()}, "rows": len(rows),
                            "cv_log_loss": model["cv_log_loss"]},
                      sweep=sweep, chosen_threshold=chosen, eval_set=eval_set)
    res.versions = {"v1": base, **vids}

    # 5. held-out evaluation
    if evaluate:
        v2vid = versioning.register(v2_files(files, model, inline=False), parent=base, note="router v2")
        res.versions["v2"] = v2vid
        say(f"5. held-out evaluation on '{eval_set}'")
        from agentsdoc.evals import runner
        adopt_all, reasons = True, []
        for a in agent_names:
            res.heldout[a] = {}
            for name, vid in (("router v1", base), ("router v2", v2vid), ("small-only", vids["small-only"]),
                              ("big-only", vids["big-only"])):
                er = runner.run_suite(a, eval_set, version=vid, repeats=eval_repeats, concurrency=concurrency,
                                      seed_base="rt-heldout", sync=True)
                res.heldout[a][name] = {"version": vid, "n": er.n, "passes": er.k, "pass_rate": er.pass_rate,
                                        "ci": list(er.ci), "cost_per_task": er.cost_per_task,
                                        "latency_per_task": er.latency_per_task,
                                        "big_share": _big_share([rid for c in er.cases.values() for rid in c.run_ids]),
                                        "by_group": er.by_group()}
                say(f"  {a:<9} {name:<11} pass {100 * er.pass_rate:5.1f}%  cost/task ${er.cost_per_task:.5f}")
            ok, why = adoption(res.heldout[a]["router v1"], res.heldout[a]["router v2"], res.heldout[a]["big-only"],
                               margin)
            adopt_all &= ok
            reasons.append(f"{a}: {why}")
        res.adopt, res.adopt_reason = adopt_all, "; ".join(reasons)
        model["heldout"] = {a: {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv)
                                    for kk, vv in v.items() if kk in ("n", "pass_rate", "cost_per_task")}
                                for k, v in d.items()} for a, d in res.heldout.items()}
        model["adopted"] = res.adopt
    res.duration_s = time.perf_counter() - t0
    return res


def _big_share(run_ids: list[str]) -> float | None:
    """Share of routed calls that went to the big model in these runs."""
    if not run_ids:
        return None
    t = schema.llm_calls
    n = big = 0
    with db.engine().connect() as c:
        for i in range(0, len(run_ids), 500):
            for (m,) in c.execute(select(t.c.model).where(t.c.run_id.in_(run_ids[i:i + 500]))):
                n += 1
                big += int(m == "big")
    return round(big / n, 4) if n else None


# ----------------------------------------------------------------------------------------------
# Writing results
# ----------------------------------------------------------------------------------------------
def write_model(model: dict, config_dir: Path | None = None) -> Path:
    p = Path(config_dir or settings().config_dir) / MODEL_FILE
    p.write_text(json.dumps(model, indent=1) + "\n")
    return p


def apply_to_config(config_dir: Path | None = None) -> Path:
    """Switch routing.yaml on disk to v2 (generic rules + classifier: router_v2.json)."""
    d = Path(config_dir or settings().config_dir)
    p = d / "routing.yaml"
    cfg = yaml.safe_load(p.read_text()) or {}
    head = ("# Router v2: a classifier trained on eval results (agentsdoc router train) decides per call whether\n"
            "# the small model is enough; see docs/results/routing-v2.md. Generic rules still run first; if\n"
            "# router_v2.json is missing or unreadable the gateway falls back to these rules and `default`.\n")
    p.write_text(v2_routing_yaml(cfg, MODEL_FILE, head))
    return p


def top_weights(model: dict, n: int = 12) -> list[tuple[str, float]]:
    return sorted((model.get("weights") or {}).items(), key=lambda kv: -abs(kv[1]))[:n]


def report_markdown(res: TrainResult) -> str:
    """Tables for docs/results/routing-v2.md (the narrative is written around them)."""
    from agentsdoc.evals.report import model_note
    m = res.model
    lines = [(f"_{model_note(res.backend)}; agents {', '.join(f'`{a}`' for a in res.agents)}; "
              f"trained on {', '.join(f'{a}: {v}' for a, v in m.get('train_split', {}).items())}; "
              f"evaluated on the held-out `{res.eval_set}` set._"), ""]
    for a, d in res.heldout.items():
        big = d.get("big-only", {})
        lines += [f"### {a}: held-out golden set", "",
                  "| routing | pass rate | 95% CI | cost/task | cost vs big-only | calls to big |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, s in d.items():
            rel = f"{100 * s['cost_per_task'] / big['cost_per_task']:.0f}%" if big.get("cost_per_task") else "n/a"
            bs = f"{100 * s['big_share']:.0f}%" if s.get("big_share") is not None else "-"
            lines.append(f"| {name} | {100 * s['pass_rate']:.1f}% ({s['passes']}/{s['n']}) | "
                         f"[{100 * s['ci'][0]:.0f}-{100 * s['ci'][1]:.0f}%] | ${s['cost_per_task']:.5f} | {rel} | {bs} |")
        groups = sorted({g for s in d.values() for g in (s.get("by_group") or {})})
        if groups and groups != ["-"]:
            lines += ["", "| difficulty | " + " | ".join(d) + " |", "|---|" + "---:|" * len(d)]
            for g in groups:
                cells = []
                for s in d.values():
                    bg = (s.get("by_group") or {}).get(g)
                    cells.append(f"{100 * bg['pass_rate']:.0f}% / ${bg['cost_per_task']:.5f}" if bg else "-")
                lines.append(f"| {g} | " + " | ".join(cells) + " |")
        lines.append("")
    bar = m.get("sweep_bar", {})
    lines += ["### Threshold sweep (train split, fresh seeds)", "",
              (f"Bar: big-only {100 * bar.get('big-only', 0):.1f}% at ${bar.get('big_only_cost', 0):.5f}/task; "
               f"small-only {100 * bar.get('small-only', 0):.1f}% at ${bar.get('small_only_cost', 0):.5f}/task; "
               f"margin {100 * bar.get('margin', 0):.0f} pp."), "",
              "| threshold | pass rate | 95% CI | cost/task | calls to big |", "|---:|---:|---:|---:|---:|"]
    for s in res.sweep:
        mark = " **(chosen)**" if s["threshold"] == res.chosen_threshold else ""
        bs = f"{100 * s['big_share']:.0f}%" if s.get("big_share") is not None else "-"
        lines.append(f"| {s['threshold']}{mark} | {100 * s['pass_rate']:.1f}% | [{100 * s['ci'][0]:.0f}-"
                     f"{100 * s['ci'][1]:.0f}%] | ${s['cost_per_task']:.5f} | {bs} |")
    lines += ["", "### Training data (train split)", "",
              "| variant | runs | pass rate | cost/task |", "|---|---:|---:|---:|"]
    for k, v in res.data.items():
        if isinstance(v, dict) and "n" in v:
            lines.append(f"| {k} | {v['n']} | {100 * v['pass_rate']:.1f}% | ${v['cost_per_task']:.5f} |")
    cv = m.get("cv_log_loss") or {}
    lines += ["", (f"{m.get('rows')} small-model calls; weighted success rate "
                   f"{100 * m.get('positive_rate', 0):.1f}%; task-grouped 5-fold CV log loss "
                   f"{cv.get('model', 'n/a')} (model) vs {cv.get('base_rate', 'n/a')} (constant base rate)."), "", "Largest weights (log-odds of success when the call goes small):", "",
              "| feature | weight |", "|---|---:|"]
    lines += [f"| `{k}` | {v:+.3f} |" for k, v in top_weights(m, 14)]
    lines += ["", f"**Decision: {'adopt v2' if res.adopt else 'keep v1'}.** {res.adopt_reason}"]
    return "\n".join(lines)
