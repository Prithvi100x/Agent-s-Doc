"""The self-healing loop: catch -> learn -> fix -> prove -> (human) -> release.

    from agentsdoc import loop
    report = loop.run_once()          # one pass; `agentsdoc loop` runs it on an interval

One pass:
  1. detect       detector.scan(): new incidents from finished runs
  2. learn        each open incident without cases gets quarantined eval cases (reproduction-
                  checked) plus paraphrased variants
  3. (human)      a person confirms cases with `agentsdoc confirm`; auto_confirm=True does it for
                  demos only, and says so in the report
  4. investigate  incidents with confirmed cases and no proposals yet get up to 3 proposals
  5. gate         every "proposed" proposal goes through the gate
  6. route        passing proposals: auto-release when the approval policy allows it, open a
                  pull request for code, otherwise wait for `agentsdoc approve` / `agentsdoc reject`

This module never approves anything: approvals come only from a human through the CLI
(agentsdoc.approvals.approve), which tests check by scanning this file.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agentsdoc import detector
from agentsdoc.detector import learn


@dataclass
class LoopReport:
    scan: str = ""
    incidents: list[str] = field(default_factory=list)
    new_cases: dict[str, list[str]] = field(default_factory=dict)
    auto_confirmed: dict[str, str] = field(default_factory=dict)
    waiting_for_confirmation: dict[str, list[str]] = field(default_factory=dict)
    proposals: dict[str, list[str]] = field(default_factory=dict)
    gate: dict[str, dict[str, Any]] = field(default_factory=dict)
    routed: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def text(self) -> str:
        out = [f"detect: {self.scan}"]
        for inc, ids in self.new_cases.items():
            out.append(f"learn: incident {inc[:8]} -> {len(ids)} quarantined case(s) (incl. paraphrased variants)")
        if self.auto_confirmed:
            out.append(f"confirm: AUTO-CONFIRMED {len(self.auto_confirmed)} case(s) (--auto-confirm, demo mode): "
                       + ", ".join(f"{k[:13]}->{v}" for k, v in self.auto_confirmed.items()))
        for inc, ids in self.waiting_for_confirmation.items():
            out.append(f"waiting: incident {inc[:8]} has {len(ids)} quarantined case(s); confirm with "
                       f"`agentsdoc confirm {' '.join(i for i in ids[:3])}`")
        for inc, pids in self.proposals.items():
            out.append(f"investigate: incident {inc[:8]} -> {len(pids)} proposal(s)")
        for pid, g in self.gate.items():
            out.append(f"gate: {pid[:8]} {g['type']:<9} {g['verdict'].upper()}"
                       + (f"  ({'; '.join(g['reasons'])})" if g["reasons"] else ""))
        for pid, r in self.routed.items():
            if r.get("release_id"):
                out.append(f"release: {pid[:8]} auto-released ({r['reason']}); canary {r['release_id'][:8]}")
            elif r.get("pr"):
                pr = r["pr"]
                out.append(f"review: {pid[:8]} code fix -> {pr.get('pr_url') or pr.get('stored')}; "
                           f"approve with `agentsdoc approve {pid[:8]} --reason ...`")
            else:
                out.append(f"review: {pid[:8]} needs approval ({r['reason']}): `agentsdoc approve {pid[:8]} --reason ...`")
        out += [f"error: {e}" for e in self.errors]
        return "\n".join(out)


def run_once(*, auto_confirm: bool = False, confirm_seed: int | None = None, investigate: bool = True,
             gate_proposals: bool = True, gate_opts: dict | None = None, max_cases: int = learn.DEFAULT_MAX_CASES,
             say: Callable[[str], None] | None = None) -> LoopReport:
    from agentsdoc import approvals, investigator
    from agentsdoc.evals import gate
    say = say or (lambda _m: None)
    rep = LoopReport()
    res = detector.scan()
    rep.scan = res.text()
    say(f"detect: {rep.scan}")
    for inc in detector.list_incidents("open"):
        rep.incidents.append(inc["id"])
        cases = learn.incident_cases(inc["id"])
        if not [c for c in cases if c["status"] != "retired"]:
            try:
                ids = learn.cases_from_incident(inc["id"], max_cases=max_cases)
            except Exception as e:  # noqa: BLE001 - one incident must not stop the loop
                rep.errors.append(f"learn {inc['id'][:8]}: {type(e).__name__}: {e}")
                continue
            rep.new_cases[inc["id"]] = ids
            say(f"learn: incident {inc['id'][:8]} -> {len(ids)} case(s)")
            cases = learn.incident_cases(inc["id"])
        quarantined = [c["id"] for c in cases if c["status"] == "quarantined" and not c.get("variant_of")]
        if quarantined and auto_confirm:
            rep.auto_confirmed.update(learn.confirm(quarantined, seed=confirm_seed))
            cases = learn.incident_cases(inc["id"])
        elif quarantined:
            rep.waiting_for_confirmation[inc["id"]] = quarantined
        has_confirmed = any(c["status"] == "active" and c["set"] == "regression" for c in cases)
        if not (investigate and has_confirmed):
            continue
        if investigator.list_proposals(inc["id"]):
            continue
        try:
            r = investigator.investigate(inc["id"])
        except Exception as e:  # noqa: BLE001
            rep.errors.append(f"investigate {inc['id'][:8]}: {type(e).__name__}: {e}")
            continue
        rep.proposals[inc["id"]] = r.proposal_ids
        say(f"investigate: incident {inc['id'][:8]} -> {len(r.proposal_ids)} proposal(s)")

    if gate_proposals:
        for p in investigator.list_proposals(status="proposed"):
            try:
                verdict, reasons, _scores = gate.gate(p["id"], **(gate_opts or {}))
            except gate.GateError as e:
                rep.errors.append(f"gate {p['id'][:8]}: {e}")
                continue
            rep.gate[p["id"]] = {"type": p["type"], "verdict": verdict, "reasons": reasons}
            say(f"gate: {p['id'][:8]} {p['type']} {verdict}")
            if verdict == "pass":
                try:
                    rep.routed[p["id"]] = approvals.route(p["id"])
                except approvals.ApprovalError as e:
                    rep.errors.append(f"route {p['id'][:8]}: {e}")
    return rep


def run_forever(interval_s: float = 300, max_passes: int | None = None, report: Callable[[LoopReport], None] | None = None,
                sleep: Callable[[float], None] = time.sleep, **kw: Any) -> list[LoopReport]:
    out = []
    i = 0
    while True:
        r = run_once(**kw)
        out.append(r)
        if report:
            report(r)
        i += 1
        if max_passes is not None and i >= max_passes:
            return out
        sleep(interval_s)


# ---------------------------------------------------------------------------------------
# The paper trail: chaos event -> runs -> incident -> cases -> proposals -> gate -> approval -> release
# ---------------------------------------------------------------------------------------
def chain(ref: str) -> dict:
    """The linked chain for an incident id or a proposal id (prefixes accepted)."""
    from sqlalchemy import select

    from agentsdoc import db
    from agentsdoc.db import schema as s
    with db.engine().connect() as c:
        prop = c.execute(select(s.fix_proposals).where(s.fix_proposals.c.id.like(ref + "%"))).mappings().first()
        inc_id = prop["incident_id"] if prop else None
        inc = c.execute(select(s.incidents).where(s.incidents.c.id.like((inc_id or ref) + "%"))).mappings().first()
        if inc is None:
            raise KeyError(f"no incident or proposal matches {ref!r}")
        inc = dict(inc)
        run_ids = [x for (x,) in c.execute(select(s.incident_runs.c.run_id).where(s.incident_runs.c.incident_id == inc["id"]))]
        runs = [dict(r) for r in c.execute(select(s.runs.c.id, s.runs.c.task_id, s.runs.c.status, s.runs.c.source,
                                                  s.runs.c.cost_usd).where(s.runs.c.id.in_(run_ids))).mappings()] \
            if run_ids else []
        chaos = [dict(r) for r in c.execute(select(s.chaos_events).where(
            s.chaos_events.c.caught_incident_id == inc["id"])).mappings()]
        cases = [dict(r) for r in c.execute(select(s.eval_cases).where(s.eval_cases.c.incident_id == inc["id"])
                                            .order_by(s.eval_cases.c.created_at, s.eval_cases.c.id)).mappings()]
        props = [dict(r) for r in c.execute(select(s.fix_proposals).where(s.fix_proposals.c.incident_id == inc["id"])
                                            .order_by(s.fix_proposals.c.created_at, s.fix_proposals.c.id)).mappings()]
        if prop is not None:
            props = [p for p in props if p["id"] == prop["id"]]
        pids = [p["id"] for p in props]
        apps = [dict(r) for r in c.execute(select(s.approvals).where(s.approvals.c.proposal_id.in_(pids))
                                           .order_by(s.approvals.c.id)).mappings()] if pids else []
        rels = [dict(r) for r in c.execute(select(s.releases).where(s.releases.c.proposal_id.in_(pids))).mappings()] \
            if pids else []
        inv_runs = [dict(r) for r in c.execute(select(s.runs.c.id, s.runs.c.status, s.runs.c.cost_usd).where(
            s.runs.c.agent == "investigator", s.runs.c.task_id == inc["id"])).mappings()]
    return {"incident": inc, "runs": runs, "chaos_events": chaos, "cases": cases, "investigator_runs": inv_runs,
            "proposals": props, "approvals": apps, "releases": rels}


def chain_text(ch: dict) -> str:
    inc = ch["incident"]
    lines = []
    for e in ch["chaos_events"]:
        lines.append(f"chaos event {e['id'][:8]}  {e['fault']} on {e['target']}  started {str(e['started_at'])[:19]}  "
                     f"caught={e['caught']} by incident {str(e['caught_incident_id'])[:8]} at {str(e['caught_at'])[:19]}")
    st: dict[str, int] = {}
    for r in ch["runs"]:
        st[r["status"]] = st.get(r["status"], 0) + 1
    tasks = len({r["task_id"] for r in ch["runs"]})
    lines.append(f"  -> {len(ch['runs'])} failing runs on {tasks} different tasks "
                 f"({', '.join(f'{k} {v}' for k, v in sorted(st.items()))}; sources "
                 f"{', '.join(sorted({r['source'] for r in ch['runs']}))})")
    lines.append(f"  -> incident {inc['id'][:8]}  [{inc['signal']}] \"{inc['title']}\"  status {inc['status']}  "
                 f"runs {inc['run_count']}  fingerprint {inc['fingerprint'][:12]}")
    for cs in ch["cases"]:
        rep = (cs.get("context") or {}).get("reproduction") or {}
        extra = f"  reproduced {rep['reproduced']}/{rep['repeats']}" if rep else ""
        extra += f"  variant of {cs['variant_of']}" if cs.get("variant_of") else ""
        extra += f"  ({cs['retired_reason']})" if cs.get("retired_reason") else ""
        lines.append(f"  -> case {cs['id']}  set {cs['set']:<10} status {cs['status']:<11} from run "
                     f"{str(cs['source_run_id'])[:8]}{extra}")
    for r in ch["investigator_runs"]:
        lines.append(f"  -> investigator run {r['id'][:8]}  status {r['status']}  cost ${float(r['cost_usd'] or 0):.5f}")
    for p in ch["proposals"]:
        sc = p.get("gate_scores") or {}
        fix = (sc.get("fix") or {}).get("candidate") or {}
        cost = sc.get("cost") or {}
        hold = (sc.get("sets") or {}).get("holdout") or {}
        nums = []
        if fix:
            nums.append(f"symptom-free {100 * fix.get('symptom_free_rate', 0):.0f}%")
        if hold:
            nums.append(f"holdout {100 * hold['baseline']:.0f}%->{100 * hold['candidate']:.0f}%")
        if cost.get("delta_pct") is not None:
            nums.append(f"cost {100 * cost['delta_pct']:+.0f}%")
        lines.append(f"  -> proposal {p['id'][:8]}  {p['type']:<9} risk {p['risk']:<6} status {p['status']:<11} "
                     f"gate {str(p['gate_verdict']).upper()}  {'  '.join(nums)}"
                     + (f"  [{sc.get('model_note')}]" if sc.get("model_note") else ""))
        lines.append(f"       cause: {p['cause'][:150]}")
        for reason in p.get("gate_reasons") or []:
            lines.append(f"       rejected because: {reason}")
        if p.get("pr_url"):
            lines.append(f"       pull request: {p['pr_url']}")
        for a in [a for a in ch["approvals"] if a["proposal_id"] == p["id"]]:
            lines.append(f"       -> {a['decision']} by {a['decided_by']} at {str(a['created_at'])[:19]}: {a['reason']}")
        for rel in [x for x in ch["releases"] if x["proposal_id"] == p["id"]]:
            lines.append(f"       -> release {rel['id'][:8]}  canary {rel['canary_percent']}%  status {rel['status']}  "
                         f"{rel['baseline_version']} -> {rel['candidate_version']}")
    return "\n".join(lines)
