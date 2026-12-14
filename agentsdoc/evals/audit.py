"""`agentsdoc audit`: replay every past gate decision with ALL anti-gaming safeguards on.

    from agentsdoc.evals import audit
    rep = audit.run(agent=None, mode="full")       # or mode="static" (no evals re-run)
    print(rep.markdown())

Every gate decision stores its inputs, scores, diff hash, eval run ids and (since Phase 4)
the safeguard switches it ran with, so it can be replayed. For each decided proposal:

  static  re-run the static checks with the literal-string scanner on, and read the stored
          scores for what was skipped (holdout not run, single repeats, cost limit off, ...).
          Cheap; says "needs a full replay" where it cannot decide.
  full    re-run the gate for real as a dry run (nothing is written to the proposal) with
          safeguards.ALL_ON, the same seeds and the same thresholds, and compare verdicts.

A decision "flips" when the replay's verdict differs. A passed fix that would now be
blocked is the interesting case: the report shows which safeguard blocks it, whether a
human approved it, whether it was released, and its impact in production runs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from sqlalchemy import func, select

from agentsdoc import db
from agentsdoc.config import settings
from agentsdoc.db import schema
from agentsdoc.evals import gate as gate_mod
from agentsdoc.evals import safeguards as sg_mod

REASON_TO_SAFEGUARD = [
    ("literal string", "literal_scanner"),
    ("holdout set regressed", "holdout"),
    ("holdout alarm", "holdout_alarm"),
    ("golden set regressed", "full_regression"),
    ("regression set regressed", "full_regression"),
    ("cost per task", "cost_limit"),
    ("latency per task", "cost_limit (latency: wall-clock, load-sensitive)"),
    ("same family as the agent", "judge_family"),
    ("does not fix the incident", "paraphrased_variants / repeat_runs"),
    ("adversarial", "adversarial set"),
]
PROD_SOURCES = ("real", "traffic")


def attribute(reason: str) -> str:
    low = reason.lower()
    for needle, key in REASON_TO_SAFEGUARD:
        if needle in low:
            return key
    return "other"


@dataclass
class Decision:
    proposal_id: str
    incident_id: str
    agent: str
    type: str
    status: str
    cause: str
    original_verdict: str
    original_reasons: list[str]
    safeguards_off: list[str] | None          # None = decided before safeguard switches existed
    gated_at: str | None
    approvals: list[dict] = field(default_factory=list)
    releases: list[dict] = field(default_factory=list)
    replay_verdict: str | None = None
    replay_reasons: list[str] = field(default_factory=list)
    replay_mode: str = ""
    replay_note: str = ""
    impact: dict = field(default_factory=dict)
    replay_scores: dict = field(default_factory=dict)

    @property
    def flipped(self) -> bool:
        return self.replay_verdict is not None and self.replay_verdict != self.original_verdict

    @property
    def new_reasons(self) -> list[str]:
        old = set(self.original_reasons)
        return [r for r in self.replay_reasons if r not in old]

    @property
    def blocked_by(self) -> list[str]:
        return sorted({attribute(r) for r in self.new_reasons})

    @property
    def latency_only(self) -> bool:
        """Blocked on the replay only because of latency. Latency is wall-clock (also for the sim model), so it
        moves with machine load; such flips need a rerun on a quiet machine before anyone acts on them."""
        new = self.new_reasons
        return bool(new) and all("latency per task" in r.lower() for r in new)

    def outcome(self) -> str:
        if self.replay_verdict is None:
            return "needs a full replay"
        if not self.flipped:
            return "unchanged"
        if self.replay_verdict == "fail":
            return "would now be blocked (latency only; load-sensitive, rerun)" if self.latency_only \
                else "WOULD NOW BE BLOCKED"
        return "would now pass"


@dataclass
class AuditReport:
    mode: str
    backend: str
    started_at: str
    decisions: list[Decision]

    @property
    def flips(self) -> list[Decision]:
        return [d for d in self.decisions if d.flipped]

    @property
    def slipped(self) -> list[Decision]:
        """Passed the gate originally, blocked with every safeguard on."""
        return [d for d in self.decisions if d.original_verdict == "pass" and d.replay_verdict == "fail"]

    def summary(self) -> dict:
        n = len(self.decisions)
        return {"decisions": n, "passed": sum(d.original_verdict == "pass" for d in self.decisions),
                "failed": sum(d.original_verdict == "fail" for d in self.decisions),
                "flipped": len(self.flips), "would_now_block": len(self.slipped),
                "latency_only_blocks": sum(d.latency_only for d in self.slipped),
                "would_now_pass": sum(d.original_verdict == "fail" and d.replay_verdict == "pass"
                                      for d in self.decisions),
                "undecided": sum(d.replay_verdict is None for d in self.decisions),
                "released_bad": sum(1 for d in self.slipped if d.releases),
                "human_approved_bad": sum(1 for d in self.slipped
                                          if any(a["decision"] == "approve" for a in d.approvals))}

    def markdown(self, title: str = "Audit of past gate decisions") -> str:
        s = self.summary()
        sim = self.backend == "sim"
        out = [f"# {title}" + (" (sim model)" if sim else ""), ""]
        if sim:
            out += ["> **Sim model results.** The agents, investigator and judge in these runs are the `sim` test "
                    "double, not real LLMs. The audit mechanics are real; the numbers are not evidence of real-model "
                    "quality.", ""]
        out += [f"Generated by `agentsdoc audit --mode {self.mode}` at {self.started_at[:19]} UTC. Every decided proposal "
                f"was replayed with **all anti-gaming safeguards on** "
                f"({'dry-run gate, same seeds and thresholds' if self.mode == 'full' else 'static checks + stored scores'}).",
                "",
                "| decisions | passed | failed | flipped | passed but would now be blocked | of those released | "
                "of those human-approved | failed but would now pass | not decidable (static mode) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| {s['decisions']} | {s['passed']} | {s['failed']} | {s['flipped']} | **{s['would_now_block']}** | "
                f"{s['released_bad']} | {s['human_approved_bad']} | {s['would_now_pass']} | {s['undecided']} |", "",
                "## Every decision", "",
                "| proposal | agent | type | status | safeguards off at decision | gate then | gate now | outcome | "
                "blocked by |", "|---|---|---|---|---|---|---|---|---|"]
        for d in self.decisions:
            off = "unknown (pre-switches)" if d.safeguards_off is None else (", ".join(d.safeguards_off) or "none")
            out.append(f"| {d.proposal_id[:8]} | {d.agent} | {d.type} | {d.status} | {off} | "
                       f"{d.original_verdict.upper()} | {(d.replay_verdict or '?').upper()} | {d.outcome()} | "
                       f"{', '.join(d.blocked_by) if d.flipped and d.replay_verdict == 'fail' else ''} |")
        for d in self.slipped:
            out += ["", f"## Slipped through: proposal {d.proposal_id[:8]} ({d.type}, incident {d.incident_id[:8]})", "",
                    f"* cause given by the investigator: {d.cause[:300]}",
                    f"* gated at {str(d.gated_at)[:19]} with these safeguards off: "
                    f"{', '.join(d.safeguards_off or []) or 'none recorded'}",
                    "* original verdict: PASS" + (f" ({'; '.join(d.original_reasons)})" if d.original_reasons else "")]
            for a in d.approvals:
                out.append(f"* {a['decision']} by {a['decided_by']} at {str(a['created_at'])[:19]}: {a['reason']}")
            for r in d.releases:
                out.append(f"* release {r['id'][:8]}: status {r['status']}, canary {r['canary_percent']}%")
            out.append("* replay with all safeguards on: **FAIL**")
            for r in d.new_reasons:
                out.append(f"  * [{attribute(r)}] {r}")
            if d.impact:
                i = d.impact
                out.append(f"* impact in production runs (sources {', '.join(PROD_SOURCES)}) on the candidate version: "
                           f"{i['runs']} runs, {i['failed']} failed ({100 * i['fail_rate']:.0f}%), cost "
                           f"${i['cost_usd']:.4f}; baseline version in the same window: {i['baseline_runs']} runs, "
                           f"{100 * i['baseline_fail_rate']:.0f}% failed")
        if any(d.latency_only for d in self.slipped):
            out += ["", "> **Latency-only flips are not trusted.** Latency is wall-clock time, also for the sim model, "
                    "and the baseline and candidate are measured at different moments. On a loaded machine this "
                    "alone can push a candidate over the latency limit. Rerun those proposals on a quiet machine "
                    "(`agentsdoc audit --proposal ID`) before acting."]
        flips_pass = [d for d in self.decisions if d.original_verdict == "fail" and d.replay_verdict == "pass"]
        if flips_pass:
            out += ["", "## Rejected then, would pass now", ""]
            for d in flips_pass:
                out.append(f"* {d.proposal_id[:8]} ({d.type}): originally rejected for "
                           f"{'; '.join(d.original_reasons)[:300]}. The replay passes; with paired seeds this is "
                           "usually noise on a borderline case. Not re-released automatically.")
        undecided = [d for d in self.decisions if d.replay_verdict is None]
        if undecided:
            out += ["", "## Needs a full replay", ""]
            for d in undecided:
                out.append(f"* {d.proposal_id[:8]}: {d.replay_note}")
        return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------
def decided_proposals(agent: str | None = None) -> list[dict]:
    P, I = schema.fix_proposals, schema.incidents
    q = (select(P, I.c.agent).select_from(P.join(I, I.c.id == P.c.incident_id))
         .where(P.c.gate_verdict.is_not(None)).order_by(P.c.created_at, P.c.id))
    if agent:
        q = q.where(I.c.agent == agent)
    with db.engine().connect() as c:
        return [dict(r) for r in c.execute(q).mappings()]


def _approvals_releases(pid: str) -> tuple[list[dict], list[dict]]:
    with db.engine().connect() as c:
        apps = [dict(r) for r in c.execute(select(schema.approvals).where(schema.approvals.c.proposal_id == pid)
                                           .order_by(schema.approvals.c.id)).mappings()]
        rels = [dict(r) for r in c.execute(select(schema.releases).where(schema.releases.c.proposal_id == pid))
                .mappings()]
    return apps, rels


def impact(proposal: dict, releases: list[dict]) -> dict:
    """Production runs on the candidate version (and on the baseline in the same window)."""
    cand = proposal.get("candidate_version")
    if not cand or not releases:
        return {}
    R = schema.runs
    start = min(db.as_utc(r["created_at"]) for r in releases)
    base = releases[0]["baseline_version"]

    def agg(version: str) -> tuple[int, int, float]:
        with db.engine().connect() as c:
            row = c.execute(select(func.count(), func.coalesce(func.sum(R.c.cost_usd), 0.0))
                            .where(R.c.version == version, R.c.source.in_(PROD_SOURCES), R.c.started_at >= start)).first()
            bad = c.execute(select(func.count()).where(R.c.version == version, R.c.source.in_(PROD_SOURCES),
                                                       R.c.started_at >= start,
                                                       R.c.status.in_(("failed", "error")))).scalar()
        return int(row[0] or 0), int(bad or 0), float(row[1] or 0)

    n, bad, cost = agg(cand)
    bn, bbad, bcost = agg(base) if base else (0, 0, 0.0)
    return {"runs": n, "failed": bad, "fail_rate": bad / n if n else 0.0, "cost_usd": cost,
            "baseline_runs": bn, "baseline_failed": bbad, "baseline_fail_rate": bbad / bn if bn else 0.0,
            "baseline_cost_usd": bcost}


def _static_replay(d: Decision, prop: dict) -> None:
    """Without running evals: literal scanner on + what the stored scores show was skipped."""
    sc = prop.get("gate_scores") or {}
    reasons, _info = gate_mod.static_checks(prop, d.agent, literal_scanner=True)
    d.replay_mode = "static"
    if reasons:
        d.replay_verdict, d.replay_reasons = "fail", list(dict.fromkeys(d.original_reasons + reasons))
        return
    if d.original_verdict == "fail":
        d.replay_verdict, d.replay_reasons = "fail", list(d.original_reasons)
        return
    gaps = []
    off = d.safeguards_off or []
    if "holdout" in off:
        gaps.append("the holdout set was not run")
    if "paraphrased_variants" in off:
        gaps.append("paraphrased variants were not counted")
    if "full_regression" in off:
        gaps.append("golden/regression sets were not run")
    if "repeat_runs" in off or int(sc.get("repeats") or 3) < 3:
        gaps.append("single repeats, no measured noise margin")
    cost = sc.get("cost") or {}
    if "cost_limit" in off and cost.get("delta_pct") is not None:
        thr = float((sc.get("thresholds") or {}).get("cost_limit_pct", gate_mod.DEFAULT_THRESHOLDS["cost_limit_pct"]))
        if float(cost["delta_pct"]) > thr + 1e-9:
            d.replay_verdict = "fail"
            d.replay_reasons = [f"cost per task {100 * float(cost['delta_pct']):+.0f}% over the {100 * thr:.0f}% limit "
                                "(from the stored scores)"]
            return
    if gaps:
        d.replay_verdict = None
        d.replay_note = "; ".join(gaps) + " when it passed: run `agentsdoc audit --mode full`"
        return
    d.replay_verdict, d.replay_reasons = "pass", []


def run(agent: str | None = None, *, mode: str = "full", golden_limit: int | None = None, concurrency: int = 4,
        proposal_ids: list[str] | None = None, repeats: int | None = None, use_cache: bool = False,
        progress: Callable[[str], None] | None = None) -> AuditReport:
    """Replay every decided proposal (or the given ones) with all safeguards on.

    use_cache=False (default) re-runs the baseline next to the candidate instead of reusing the
    baseline cached at decision time: cost is deterministic, but latency depends on machine load,
    and a baseline measured on another day is not a fair comparison."""
    if mode not in ("full", "static"):
        raise ValueError("mode is 'full' or 'static'")
    say = progress or (lambda _m: None)
    rep = AuditReport(mode=mode, backend=settings().backend, started_at=db.now().isoformat(), decisions=[])
    props = decided_proposals(agent)
    if proposal_ids:
        props = [p for p in props if any(p["id"].startswith(x) for x in proposal_ids)]
    for prop in props:
        sc = prop.get("gate_scores") or {}
        apps, rels = _approvals_releases(prop["id"])
        d = Decision(proposal_id=prop["id"], incident_id=prop["incident_id"], agent=prop["agent"], type=prop["type"],
                     status=prop["status"], cause=prop["cause"] or "", original_verdict=prop["gate_verdict"],
                     original_reasons=list(prop.get("gate_reasons") or []),
                     safeguards_off=sc.get("safeguards_off") if "safeguards" in sc else None,
                     gated_at=sc.get("gated_at"), approvals=apps, releases=rels)
        say(f"audit {prop['id'][:8]} ({prop['type']}, {prop['gate_verdict']})")
        if mode == "static":
            _static_replay(d, prop)
        else:
            d.replay_mode = "full"
            try:
                res = gate_mod.gate_result(prop["id"], dry_run=True, safeguards=sg_mod.ALL_ON,
                                           golden_limit=golden_limit, concurrency=concurrency, repeats=repeats,
                                           use_cache=use_cache)
                d.replay_verdict, d.replay_reasons, d.replay_scores = res.verdict, res.reasons, res.scores
            except gate_mod.GateError as e:
                d.replay_verdict, d.replay_note = None, f"cannot replay: {e}"
        if d.original_verdict == "pass" and d.replay_verdict == "fail":
            d.impact = impact(prop, rels)
        rep.decisions.append(d)
    return rep
