"""The failure detector: finished runs in, incidents out.

    from agentsdoc import detector
    res = detector.scan()            # since the last scan (watermark in settings_kv)
    print(res.text())

Signals (see agentsdoc.detector.signals for the per-run rules and the fingerprint):
  crash       status error (exception, StepLimitExceeded, BudgetExceeded) or dominant tool errors
  bad_answer  a program check failed, or a judge score below the pass threshold
  spike       cost or latency > SPIKE_MULTIPLIER x the rolling median of the same agent and
              task type, over SPIKE_WINDOW, only with at least SPIKE_MIN_SAMPLES earlier runs
  user        runs.user_label = 'bad' (agentsdoc mark-bad)

Only runs whose source is real, traffic, chaos or replay are scanned; eval, investigator
and judge runs never open incidents. Each flagged run is linked to exactly one incident
(incident_runs). When an incident's runs carry a chaos event id (tool faults) or ran
inside an active model-fault window for that agent, the chaos event is marked caught.
"""
from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import or_, select

from agentsdoc import db
from agentsdoc.db import as_utc, schema
from agentsdoc.detector.signals import Finding, classify, task_bucket

DETECT_SOURCES = ("real", "traffic", "chaos", "replay")
SPIKE_MULTIPLIER = 3.0
SPIKE_WINDOW = timedelta(days=7)
SPIKE_MIN_SAMPLES = 20
DEFAULT_LOOKBACK = timedelta(days=1)
KV_WATERMARK = "detector:last_scan"
MAX_SAMPLE_IDS = 50

R, TC, LC, INC, IR, CE = (schema.runs, schema.tool_calls, schema.llm_calls, schema.incidents,
                          schema.incident_runs, schema.chaos_events)


@dataclass
class ScanResult:
    since: datetime | None
    until: datetime | None = None
    runs_scanned: int = 0
    runs_flagged: int = 0
    opened: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    chaos_caught: list[str] = field(default_factory=list)
    by_signal: dict[str, int] = field(default_factory=dict)

    @property
    def incident_ids(self) -> list[str]:
        return list(dict.fromkeys(self.opened + self.updated))

    def text(self) -> str:
        sig = ", ".join(f"{k} {v}" for k, v in sorted(self.by_signal.items())) or "none"
        return (f"scanned {self.runs_scanned} finished run(s); flagged {self.runs_flagged} ({sig}); "
                f"incidents opened {len(self.opened)}, updated {len(self.updated)}; "
                f"chaos events caught {len(self.chaos_caught)}")


# ---------------------------------------------------------------------------------------
# settings_kv watermark
# ---------------------------------------------------------------------------------------
def _kv_get(c, key: str) -> Any:
    row = c.execute(select(schema.settings_kv.c.value).where(schema.settings_kv.c.key == key)).first()
    return row[0] if row else None


def _kv_set(c, key: str, value: Any) -> None:
    n = c.execute(schema.settings_kv.update().where(schema.settings_kv.c.key == key).values(value=value)).rowcount
    if not n:
        c.execute(schema.settings_kv.insert().values(key=key, value=value))


def _parse_dt(v: Any) -> datetime | None:
    if v is None:
        return None
    if isinstance(v, datetime):
        return as_utc(v)
    return as_utc(datetime.fromisoformat(str(v)))


# ---------------------------------------------------------------------------------------
# Rolling medians for the spike signal
# ---------------------------------------------------------------------------------------
def rolling_medians(c, agent: str, task_type: str | None, before: datetime, exclude: set[str]) -> dict[str, float]:
    """Median cost and latency of earlier finished runs of the same agent+task type in the window."""
    q = (select(R.c.id, R.c.cost_usd, R.c.latency_ms)
         .where(R.c.agent == agent, R.c.status.in_(("success", "failed")), R.c.source.in_(DETECT_SOURCES),
                R.c.started_at < before, R.c.started_at >= before - SPIKE_WINDOW)
         .order_by(R.c.started_at.desc()).limit(500))
    q = q.where(R.c.task_type == task_type) if task_type is not None else q.where(R.c.task_type.is_(None))
    rows = [r for r in c.execute(q).mappings() if r["id"] not in exclude]
    out: dict[str, float] = {}
    if len(rows) >= SPIKE_MIN_SAMPLES:
        costs = [float(r["cost_usd"] or 0) for r in rows]
        lats = [float(r["latency_ms"]) for r in rows if r["latency_ms"] is not None]
        if statistics.median(costs) > 0:
            out["cost"] = statistics.median(costs)
        if len(lats) >= SPIKE_MIN_SAMPLES and statistics.median(lats) > 0:
            out["latency"] = statistics.median(lats)
    return out


# ---------------------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------------------
def scan(since: datetime | str | None = None, *, until: datetime | None = None,
         sources: tuple[str, ...] = DETECT_SOURCES, update_watermark: bool = True) -> ScanResult:
    """Read runs that finished after `since` (default: the last scan's watermark, else the
    last 24 h) and open/update incidents. Idempotent: a run already linked is skipped."""
    sources = tuple(s for s in sources if s in DETECT_SOURCES)
    eng = db.engine()
    with eng.connect() as c:
        since_dt = _parse_dt(since) if since is not None else _parse_dt(_kv_get(c, KV_WATERMARK))
    if since_dt is None:
        since_dt = db.now() - DEFAULT_LOOKBACK
    res = ScanResult(since=since_dt, until=until)

    with eng.connect() as c:
        q = (select(R).where(R.c.ended_at.is_not(None), R.c.ended_at > since_dt, R.c.status != "running",
                             R.c.source.in_(sources))
             .order_by(R.c.ended_at))
        if until is not None:
            q = q.where(R.c.ended_at <= until)
        # Shadow-replay runs test an unreleased candidate: their failures belong to the release
        # controller's verdict, not to production incidents.
        runs = [dict(r) for r in c.execute(q).mappings() if not str(r["arm"] or "").startswith("shadow")]
        if not runs:
            return res
        ids = [r["id"] for r in runs]
        linked = set()
        tcs: dict[str, list[dict]] = {}
        route_chaos: dict[str, set[str]] = {}
        for chunk in _chunks(ids, 500):
            linked |= {x for (x,) in c.execute(select(IR.c.run_id).where(IR.c.run_id.in_(chunk)))}
            for t in c.execute(select(TC).where(TC.c.run_id.in_(chunk)).order_by(TC.c.id)).mappings():
                tcs.setdefault(t["run_id"], []).append(dict(t))
            for rid, reason in c.execute(select(LC.c.run_id, LC.c.route_reason).where(
                    LC.c.run_id.in_(chunk), LC.c.route_reason.like("%chaos:%"))):
                for part in (reason or "").split(";"):
                    if part.startswith("chaos:"):
                        route_chaos.setdefault(rid, set()).add(part[6:])
        medians_cache: dict[tuple, dict] = {}
        findings: list[tuple[dict, Finding]] = []
        for r in runs:
            res.runs_scanned += 1
            if r["id"] in linked:
                continue
            key = (r["agent"], r["task_type"])
            if key not in medians_cache:
                # one rolling window per agent+task type for the whole scan, ending now
                medians_cache[key] = rolling_medians(c, r["agent"], r["task_type"], db.now(), set())
            f = classify(r, tcs.get(r["id"], []), medians_cache[key], SPIKE_MULTIPLIER)
            if f is not None:
                findings.append((r, f))

    groups: dict[str, list[tuple[dict, Finding]]] = {}
    for r, f in findings:
        groups.setdefault(f.fingerprint, []).append((r, f))
    for fp, items in groups.items():
        inc_id, opened = _upsert_incident(fp, items, tcs)
        (res.opened if opened else res.updated).append(inc_id)
        res.runs_flagged += len(items)
        sig = items[0][1].signal
        res.by_signal[sig] = res.by_signal.get(sig, 0) + len(items)
        res.chaos_caught += _mark_chaos(inc_id, [r for r, _ in items], tcs, route_chaos)

    if update_watermark and runs:
        newest = max(as_utc(r["ended_at"]) for r in runs)
        with eng.begin() as c:
            old = _parse_dt(_kv_get(c, KV_WATERMARK))
            if old is None or newest > old:
                _kv_set(c, KV_WATERMARK, newest.isoformat())
    return res


def _chunks(xs: list, n: int):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _upsert_incident(fp: str, items: list[tuple[dict, Finding]], tcs: dict[str, list[dict]]) -> tuple[str, bool]:
    first_run, f = items[0]
    times = [as_utc(r["ended_at"]) or db.now() for r, _ in items]
    starts = [as_utc(r["started_at"]) or db.now() for r, _ in items]
    run_ids = [r["id"] for r, _ in items]
    task_ids = [r["task_id"] for r, _ in items if r.get("task_id")]
    with db.engine().begin() as c:
        row = c.execute(select(INC).where(INC.c.fingerprint == fp)).mappings().first()
        if row is None:
            inc_id = db.new_id()
            details = {"symptom": f.symptom, "task_ids": sorted(set(task_ids))[:MAX_SAMPLE_IDS],
                       "sample_run_ids": run_ids[:MAX_SAMPLE_IDS], "sources": sorted({r["source"] for r, _ in items}),
                       "task_buckets": sorted({task_bucket(r.get("task_input")) for r, _ in items}),
                       "versions": sorted({r["version"] for r, _ in items if r.get("version")})}
            c.execute(INC.insert().values(
                id=inc_id, fingerprint=fp, agent=first_run["agent"], task_type=first_run.get("task_type"),
                signal=f.signal, title=f.title, details=details, status="open", run_count=len(items),
                first_seen=min(starts), last_seen=max(times)))
            opened = True
        else:
            inc_id = row["id"]
            d = dict(row["details"] or {})
            d["task_ids"] = sorted(set(d.get("task_ids") or []) | set(task_ids))[:MAX_SAMPLE_IDS]
            d["sample_run_ids"] = (list(d.get("sample_run_ids") or []) + run_ids)[:MAX_SAMPLE_IDS]
            d["sources"] = sorted(set(d.get("sources") or []) | {r["source"] for r, _ in items})
            d["task_buckets"] = sorted(set(d.get("task_buckets") or []) |
                                       {task_bucket(r.get("task_input")) for r, _ in items})
            d["versions"] = sorted(set(d.get("versions") or []) | {r["version"] for r, _ in items if r.get("version")})
            values: dict[str, Any] = {"run_count": int(row["run_count"] or 0) + len(items),
                                      "last_seen": max([as_utc(row["last_seen"]), *times])}
            if row["status"] == "fixed":
                # The failure came back after its fix shipped: reopen, keep the history.
                d.setdefault("reopened", []).append(db.now().isoformat())
                values["status"] = "open"
            values["details"] = d
            c.execute(INC.update().where(INC.c.id == inc_id).values(**values))
            opened = False
        for rid in run_ids:
            c.execute(IR.insert().values(incident_id=inc_id, run_id=rid))
    return inc_id, opened


def _mark_chaos(inc_id: str, runs: list[dict], tcs: dict[str, list[dict]],
                route_chaos: dict[str, set[str]]) -> list[str]:
    """Mark the chaos events behind these runs as caught by this incident."""
    tool_ids = {t["chaos_event_id"] for r in runs for t in tcs.get(r["id"], []) if t.get("chaos_event_id")}
    prefixes = {p for r in runs for p in route_chaos.get(r["id"], ())}
    from agentsdoc import chaos as chaos_mod
    caught: list[str] = []
    with db.engine().begin() as c:
        events = [dict(e) for e in c.execute(select(CE)).mappings()] if (tool_ids or prefixes or runs) else []
        hit: set[str] = set()
        for e in events:
            if e["id"] in tool_ids or any(e["id"].startswith(p) for p in prefixes):
                hit.add(e["id"])
                continue
            if e["fault"] not in chaos_mod.MODEL_FAULTS:
                continue
            start = as_utc(e["started_at"])
            end = min([t for t in (as_utc(e["stopped_at"]), as_utc(e["ends_at"])) if t is not None], default=None)
            for r in runs:
                rs = as_utc(r["started_at"])
                if chaos_mod._matches(e["target"], r["agent"], None) and rs and start <= rs and (end is None or rs <= end):
                    hit.add(e["id"])
                    break
        now = db.now()
        for eid in sorted(hit):
            n = c.execute(CE.update().where(CE.c.id == eid, or_(CE.c.caught.is_(None), CE.c.caught.is_(False)))
                          .values(caught=True, caught_incident_id=inc_id, caught_at=now)).rowcount
            if n:
                caught.append(eid)
    return caught


# ---------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------
def list_incidents(status: str | None = "open", agent: str | None = None) -> list[dict]:
    q = select(INC).order_by(INC.c.last_seen.desc())
    if status:
        q = q.where(INC.c.status == status)
    if agent:
        q = q.where(INC.c.agent == agent)
    with db.engine().connect() as c:
        return [dict(r) for r in c.execute(q).mappings()]


def get_incident(incident_id: str) -> dict | None:
    with db.engine().connect() as c:
        row = c.execute(select(INC).where(INC.c.id.like(incident_id + "%"))).mappings().first()
    return dict(row) if row else None


def incident_run_ids(incident_id: str) -> list[str]:
    with db.engine().connect() as c:
        return [x for (x,) in c.execute(select(IR.c.run_id).where(IR.c.incident_id == incident_id))]


def set_status(incident_id: str, status: str) -> None:
    if status not in ("open", "fixing", "fixed", "ignored"):
        raise ValueError(f"bad incident status {status!r}")
    with db.engine().begin() as c:
        c.execute(INC.update().where(INC.c.id == incident_id).values(status=status))


def run_loop(interval_s: float = 300, max_scans: int | None = None, report: Callable[[ScanResult], None] | None = None,
             sleep: Callable[[float], None] = time.sleep) -> list[ScanResult]:
    """`agentsdoc detect --loop`: scan every interval_s seconds."""
    out = []
    i = 0
    while True:
        r = scan()
        out.append(r)
        if report:
            report(r)
        i += 1
        if max_scans is not None and i >= max_scans:
            return out
        sleep(interval_s)


__all__ = [
    "DETECT_SOURCES",
    "ScanResult",
    "get_incident",
    "incident_run_ids",
    "list_incidents",
    "run_loop",
    "scan",
    "set_status",
]
