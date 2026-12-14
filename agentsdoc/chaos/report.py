"""Catch-rate report: how many injected faults the detector caught, how fast, and how many
the self-healing loop fixed.

The chaos_events table is the answer key. The detector (agentsdoc/detector) marks an event as
caught by setting caught=True, caught_incident_id and caught_at; this module only reads.

    from agentsdoc.chaos import report
    r = report.catch_report()            # all events
    print(r.text())

Definitions (per event):
  affected runs   runs with a tool call or model call that the fault touched
                  (tool_calls.chaos_event_id, or llm_calls.route_reason "chaos:<id8>")
  caught          chaos_events.caught is true
  time to catch   caught_at - started_at
  fixed           the linked incident (caught_incident_id) has status "fixed"
  pending         still active and not caught yet: left out of the rates, shown separately
Catch rate = caught / scored events, where scored = every event that is caught or has ended.
Events that never touched a run cannot be caught; the rate among events that did is reported too.
"""
from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import func, select

from agentsdoc import db
from agentsdoc.db import schema


@dataclass
class EventRow:
    id: str
    fault: str
    target: str
    started_at: datetime
    ended_at: datetime | None      # stopped_at, or ends_at once it has passed
    active: bool
    affected_runs: int
    caught: bool
    caught_at: datetime | None
    incident_id: str | None
    incident_status: str | None
    seconds_to_catch: float | None

    @property
    def fixed(self) -> bool:
        return self.incident_status == "fixed"

    @property
    def pending(self) -> bool:
        return self.active and not self.caught


@dataclass
class Group:
    events: int = 0
    scored: int = 0
    caught: int = 0
    fixed: int = 0
    pending: int = 0
    affected: int = 0          # scored events that touched at least one run
    caught_affected: int = 0
    times: list[float] = field(default_factory=list)

    def add(self, e: EventRow) -> None:
        self.events += 1
        if e.pending:
            self.pending += 1
            return
        self.scored += 1
        self.caught += e.caught
        self.fixed += e.caught and e.fixed
        if e.affected_runs:
            self.affected += 1
            self.caught_affected += e.caught
        if e.seconds_to_catch is not None:
            self.times.append(e.seconds_to_catch)

    @property
    def catch_rate(self) -> float | None:
        return self.caught / self.scored if self.scored else None

    @property
    def catch_rate_affected(self) -> float | None:
        return self.caught_affected / self.affected if self.affected else None

    @property
    def fix_rate(self) -> float | None:
        """Fixed, as a share of caught events."""
        return self.fixed / self.caught if self.caught else None

    @property
    def median_ttc(self) -> float | None:
        return statistics.median(self.times) if self.times else None

    @property
    def p90_ttc(self) -> float | None:
        if not self.times:
            return None
        s = sorted(self.times)
        return s[min(len(s) - 1, round(0.9 * (len(s) - 1)))]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("times")
        d.update(catch_rate=self.catch_rate, catch_rate_affected=self.catch_rate_affected, fix_rate=self.fix_rate,
                 median_seconds_to_catch=self.median_ttc, p90_seconds_to_catch=self.p90_ttc)
        return d


@dataclass
class CatchReport:
    events: list[EventRow]
    total: Group
    by_fault: dict[str, Group]
    backend: str = ""
    since: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"backend": self.backend, "since": self.since.isoformat() if self.since else None,
                "total": self.total.to_dict(), "by_fault": {k: g.to_dict() for k, g in self.by_fault.items()},
                "events": [{**asdict(e), "fixed": e.fixed, "pending": e.pending,
                            "started_at": e.started_at.isoformat(),
                            "ended_at": e.ended_at.isoformat() if e.ended_at else None,
                            "caught_at": e.caught_at.isoformat() if e.caught_at else None} for e in self.events]}

    def text(self, show_events: bool = False) -> str:
        label = " [sim test-double model; faults injected on synthetic traffic]" if self.backend == "sim" else ""
        lines = [f"Chaos catch rate{label}"
                 + (f" since {self.since:%Y-%m-%d %H:%M}" if self.since else "")]
        if not self.events:
            lines.append("  no chaos events recorded")
            return "\n".join(lines)
        hdr = (f"  {'fault':<18}{'events':>7}{'scored':>7}{'caught':>7}{'rate':>7}{'rate*':>7}"
               f"{'median ttc':>12}{'p90 ttc':>10}{'fixed':>7}{'pending':>8}")
        lines += [hdr, "  " + "-" * (len(hdr) - 2)]
        for name, g in sorted(self.by_fault.items()) + [("TOTAL", self.total)]:
            lines.append(f"  {name:<18}{g.events:>7}{g.scored:>7}{g.caught:>7}{_pct(g.catch_rate):>7}"
                         f"{_pct(g.catch_rate_affected):>7}{_dur(g.median_ttc):>12}{_dur(g.p90_ttc):>10}"
                         f"{g.fixed:>7}{g.pending:>8}")
        lines.append("  rate = caught / scored (ended or caught); rate* = among events that touched at least one "
                     "run; ttc = time to catch; fixed = caught and the linked incident's status is fixed")
        if show_events:
            lines.append("")
            for e in self.events:
                state = "pending" if e.pending else ("caught" if e.caught else "missed")
                lines.append(f"  {e.id[:12]}  {e.started_at:%Y-%m-%d %H:%M}  {e.fault:<16} {e.target:<22} "
                             f"runs {e.affected_runs:>4}  {state:<7} {_dur(e.seconds_to_catch):>8}  "
                             f"{(e.incident_id or '')[:12]} {e.incident_status or ''}")
        return "\n".join(lines)


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _dur(s: float | None) -> str:
    if s is None:
        return "-"
    if s < 120:
        return f"{s:.0f}s"
    if s < 7200:
        return f"{s / 60:.0f}m"
    return f"{s / 3600:.1f}h"


def _affected_counts(ids: list[str]) -> dict[str, int]:
    """Distinct runs touched by each event, through tool faults or model faults."""
    if not ids:
        return {}
    out: dict[str, set[str]] = {i: set() for i in ids}
    tc, lc = schema.tool_calls, schema.llm_calls
    by_prefix = {i[:8]: i for i in ids}
    with db.engine().connect() as c:
        for eid, rid in c.execute(select(tc.c.chaos_event_id, tc.c.run_id).distinct()
                                  .where(tc.c.chaos_event_id.in_(ids))):
            if rid:
                out[eid].add(rid)
        for reason, rid in c.execute(select(lc.c.route_reason, lc.c.run_id).distinct()
                                     .where(lc.c.route_reason.like("%chaos:%"))):
            if not rid or not reason:
                continue
            for part in reason.split(";"):
                if part.startswith("chaos:") and part[6:14] in by_prefix:
                    out[by_prefix[part[6:14]]].add(rid)
    return {k: len(v) for k, v in out.items()}


def load_events(since: datetime | None = None, fault: str | None = None, target: str | None = None,
                now: datetime | None = None) -> list[EventRow]:
    ch, inc = schema.chaos_events, schema.incidents
    q = select(ch, inc.c.status.label("incident_status")).select_from(
        ch.outerjoin(inc, inc.c.id == ch.c.caught_incident_id))
    if since is not None:
        q = q.where(ch.c.started_at >= since)
    if fault:
        q = q.where(ch.c.fault == fault)
    if target:
        q = q.where(ch.c.target == target)
    with db.engine().connect() as c:
        rows = [dict(r) for r in c.execute(q.order_by(ch.c.started_at)).mappings()]
    now = db.as_utc(now or db.now())
    counts = _affected_counts([r["id"] for r in rows])
    out = []
    for r in rows:
        started = db.as_utc(r["started_at"])
        stopped = db.as_utc(r["stopped_at"]) if r["stopped_at"] else None
        ends = db.as_utc(r["ends_at"]) if r["ends_at"] else None
        ended = stopped or (ends if ends is not None and ends <= now else None)
        caught_at = db.as_utc(r["caught_at"]) if r["caught_at"] else None
        caught = bool(r["caught"])
        ttc = (caught_at - started).total_seconds() if caught and caught_at else None
        out.append(EventRow(id=r["id"], fault=r["fault"], target=r["target"], started_at=started, ended_at=ended,
                            active=ended is None, affected_runs=counts.get(r["id"], 0), caught=caught,
                            caught_at=caught_at, incident_id=r["caught_incident_id"],
                            incident_status=r["incident_status"], seconds_to_catch=ttc))
    return out


def catch_report(since: datetime | None = None, fault: str | None = None, target: str | None = None,
                 now: datetime | None = None) -> CatchReport:
    from agentsdoc.config import settings
    events = load_events(since, fault, target, now)
    total, by_fault = Group(), {}
    for e in events:
        total.add(e)
        by_fault.setdefault(e.fault, Group()).add(e)
    return CatchReport(events, total, by_fault, backend=settings().backend, since=since)


def event_count() -> int:
    with db.engine().connect() as c:
        return int(c.execute(select(func.count()).select_from(schema.chaos_events)).scalar() or 0)
