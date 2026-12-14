"""agentsdoc chaos start|stop|list|schedule|report: fault injection and the detector's catch rate.

    agentsdoc chaos start truncate_output --target fixit:run_tests --minutes 60 --param keep_ratio=0.3
    agentsdoc chaos list [--all]
    agentsdoc chaos stop [EVENT_ID]                 # no id: stop every active fault
    agentsdoc chaos schedule --plan taskbank/chaos-plan.yaml [--seed N] [--dry-run]
    agentsdoc chaos report [--since 7d] [--events] [--json out.json]

Every fault is a row in chaos_events (the answer key). The detector marks events as caught;
`agentsdoc chaos report` turns that into the catch-rate table (logic in agentsdoc/chaos/report.py).
"""
from __future__ import annotations

import json
import random
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import typer
import yaml


# ------------------------------------------------------------------------------ helpers
def parse_value(v: str) -> Any:
    """'0.3' -> 0.3, '5' -> 5, 'true' -> True, '[1,2]' -> [1, 2], anything else stays a string."""
    s = v.strip()
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    if s[:1] in "[{\"":
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    return v


def parse_params(items: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise typer.BadParameter(f"--param must look like key=value, got {it!r}")
        k, v = it.split("=", 1)
        if not k.strip():
            raise typer.BadParameter(f"--param has an empty key: {it!r}")
        out[k.strip()] = parse_value(v)
    return out


def check_target(fault: str, target: str) -> None:
    """Targets: "<agent>:<tool>" for tool faults; "<agent>", "<agent>:*" or "*" for model faults."""
    from agentsdoc import chaos
    if not re.fullmatch(r"\*|[\w.-]+(:[\w.*-]+)?", target or ""):
        raise typer.BadParameter(f"target {target!r} must look like agent:tool, agent, or *")
    agent, _, tool = target.partition(":")
    if fault in chaos.TOOL_FAULTS and target != "*" and not tool:
        raise typer.BadParameter(f"{fault} is a tool fault: give a target like {agent}:<tool>")
    if fault in chaos.MODEL_FAULTS and tool not in ("", "*"):
        raise typer.BadParameter(f"{fault} is a model fault: give a target like {agent} (no tool)")


def parse_since(text: str | None) -> datetime | None:
    """'7d', '12h', '30m' or an ISO date/time -> an aware UTC datetime."""
    if not text:
        return None
    from agentsdoc import db
    m = re.fullmatch(r"\s*(\d+)\s*([dhm])\s*", text)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        unit_name = {"d": "days", "h": "hours", "m": "minutes"}[unit]
        return db.now() - timedelta(**{unit_name: n})
    try:
        return db.as_utc(datetime.fromisoformat(text))
    except ValueError:
        raise typer.BadParameter(f"--since must be like 7d, 12h or an ISO date, not {text!r}") from None


def resolve_event(prefix: str, active_only: bool = True) -> str:
    """The full id of the (active) chaos event whose id starts with `prefix`."""
    from sqlalchemy import select

    from agentsdoc import db
    from agentsdoc.db import schema
    t = schema.chaos_events
    q = select(t.c.id).where(t.c.id.like(prefix + "%"))
    if active_only:
        q = q.where(t.c.stopped_at.is_(None))
    with db.engine().connect() as c:
        ids = [r[0] for r in c.execute(q)]
    if not ids:
        raise typer.BadParameter(f"no {'active ' if active_only else ''}chaos event with id {prefix!r}")
    if len(ids) > 1:
        raise typer.BadParameter(f"id prefix {prefix!r} is ambiguous: {', '.join(i[:12] for i in ids)}")
    return ids[0]


# ------------------------------------------------------------------------------ the plan
def load_plan(path: Path) -> dict:
    """Read and validate a chaos plan (see taskbank/chaos-plan.yaml)."""
    from agentsdoc import chaos
    plan = yaml.safe_load(Path(path).read_text()) or {}
    faults = plan.get("faults") or []
    if not faults:
        raise ValueError(f"{path}: the plan has no faults")
    for i, f in enumerate(faults):
        for key in ("name", "fault", "target"):
            if not f.get(key):
                raise ValueError(f"{path}: fault #{i + 1} has no {key}")
        if f["fault"] not in chaos.ALL_FAULTS:
            raise ValueError(f"{path}: fault {f['name']!r} uses unknown fault type {f['fault']!r}")
        check_target(f["fault"], f["target"])
        if float(f.get("weight", 1)) < 0:
            raise ValueError(f"{path}: fault {f['name']!r} has a negative weight")
    return plan


def nightly_seed(day: date | None = None, offset: int = 0) -> int:
    d = day or datetime.now(UTC).date()
    return int(d.strftime("%Y%m%d")) * 10 + offset


def pick_from_plan(plan: dict, seed: int) -> dict:
    """One fault entry, drawn by weight with a seeded RNG (same seed, same pick)."""
    faults = [f for f in plan["faults"] if float(f.get("weight", 1)) > 0]
    if not faults:
        raise ValueError("every fault in the plan has weight 0")
    rng = random.Random(seed)
    return rng.choices(faults, weights=[float(f.get("weight", 1)) for f in faults], k=1)[0]


def schedule_from_plan(path: Path, seed: int | None = None, dry_run: bool = False,
                       max_active: int | None = None) -> tuple[dict, str | None, str]:
    """Start the plan's pick for this seed. Returns (entry, event id or None, message)."""
    from agentsdoc import chaos
    plan = load_plan(path)
    seed = nightly_seed() if seed is None else seed
    entry = pick_from_plan(plan, seed)
    limit = max_active if max_active is not None else plan.get("max_active")
    if limit is not None and len(chaos.active()) >= int(limit):
        return entry, None, f"skipped: {len(chaos.active())} fault(s) already active (max_active {limit})"
    if dry_run:
        return entry, None, "dry run: nothing started"
    params = dict(entry.get("params") or {})
    params["_plan"] = {"name": entry["name"], "seed": seed, "plan": str(path)}
    eid = chaos.start(entry["fault"], entry["target"], minutes=entry.get("minutes", 60), params=params)
    return entry, eid, "started"


# ------------------------------------------------------------------------------ commands
def register(app: typer.Typer) -> None:
    chaos_app = typer.Typer(help="Fault injection (chaos testing) and the detector's catch rate.",
                            no_args_is_help=True)
    app.add_typer(chaos_app, name="chaos")

    @chaos_app.command("start")
    def start(fault: str = typer.Argument(..., help="truncate_output|slow_tool|flaky_tool|malformed_output|"
                                                    "inject_doc|weak_model|vague_prompt"),
              target: str = typer.Option(..., "--target", "-t", help='e.g. "fixit:run_tests" or "helpdesk"'),
              minutes: float = typer.Option(60, "--minutes", "-m", help="Duration; 0 = until stopped"),
              param: list[str] = typer.Option(None, "--param", "-p", help="Fault parameter key=value (repeatable)")):
        """Start a fault now. It is logged in chaos_events."""
        from agentsdoc import chaos
        check_target(fault, target)
        params = parse_params(param)
        try:
            eid = chaos.start(fault, target, minutes=minutes or None, params=params)
        except ValueError as e:
            raise typer.BadParameter(str(e)) from None
        until = f"for {minutes:g} min" if minutes else "until stopped"
        typer.echo(f"started {fault} on {target} {until}: {eid}" + (f"  params {json.dumps(params)}" if params else ""))

    @chaos_app.command("stop")
    def stop(event_id: str = typer.Argument(None, help="Event id or unique prefix (default: every active fault)")):
        """Stop one fault, or all active faults."""
        from agentsdoc import chaos
        eid = resolve_event(event_id) if event_id else None
        n = chaos.stop(eid)
        typer.echo(f"stopped {n} fault(s)")

    @chaos_app.command("list")
    def list_cmd(all_: bool = typer.Option(False, "--all", "-a", help="Include stopped and expired faults"),
                 limit: int = typer.Option(50, "--limit", "-n")):
        """Active faults (or all of them, newest first)."""
        from sqlalchemy import select

        from agentsdoc import db
        from agentsdoc.db import schema
        t = schema.chaos_events
        now = db.now()
        with db.engine().connect() as c:
            rows = [dict(r) for r in c.execute(select(t).order_by(t.c.started_at.desc()).limit(10000)).mappings()]
        out = []
        for r in rows:
            ends = db.as_utc(r["ends_at"])
            state = "stopped" if r["stopped_at"] else ("expired" if ends and ends <= now else "active")
            if all_ or state == "active":
                out.append((r, state, ends))
        if not out:
            typer.echo("no active faults" if not all_ else "no chaos events recorded")
            return
        typer.echo(f"{'id':<14}{'fault':<18}{'target':<24}{'started (UTC)':<18}{'ends':<8}{'state':<9}caught")
        for r, state, ends in out[:limit]:
            left = "-"
            if state == "active":
                left = "never" if ends is None else f"{max(0, (ends - now).total_seconds()) / 60:.0f}m"
            caught = "yes" if r["caught"] else ("no" if r["caught"] is False else "-")
            typer.echo(f"{r['id'][:12]:<14}{r['fault']:<18}{r['target'][:23]:<24}"
                       f"{db.as_utc(r['started_at']):%Y-%m-%d %H:%M}  {left:<8}{state:<9}{caught}")

    @chaos_app.command("schedule")
    def schedule(plan: Path = typer.Option(Path("taskbank/chaos-plan.yaml"), "--plan", help="Chaos plan YAML"),
                 seed: int = typer.Option(None, "--seed", help="Seed for the pick (default: today's date)"),
                 seed_offset: int = typer.Option(0, "--seed-offset",
                                                 help="Added to the date seed, for a second pick the same night"),
                 dry_run: bool = typer.Option(False, "--dry-run", help="Show the pick, start nothing"),
                 max_active: int = typer.Option(None, "--max-active",
                                                help="Skip if this many faults are active (default: plan's max_active)")):
        """Start one seeded-random fault from a plan (run it from cron/launchd at night, with traffic)."""
        from agentsdoc.config import repo_root
        path = plan if plan.is_absolute() or plan.exists() else repo_root() / plan
        if not path.exists():
            raise typer.BadParameter(f"no plan file at {plan}")
        s = seed if seed is not None else nightly_seed(offset=seed_offset)
        try:
            entry, eid, msg = schedule_from_plan(path, s, dry_run, max_active)
        except ValueError as e:
            raise typer.BadParameter(str(e)) from None
        typer.echo(f"chaos plan pick (seed {s}): {entry['name']} = {entry['fault']} on {entry['target']} "
                   f"for {entry.get('minutes', 60)} min -> {msg}" + (f": {eid}" if eid else ""))

    @chaos_app.command("report")
    def report_cmd(since: str = typer.Option(None, "--since", help="e.g. 7d, 24h, or an ISO date (default: all)"),
                   fault: str = typer.Option(None, "--fault", help="Only this fault type"),
                   target: str = typer.Option(None, "--target", help="Only this target"),
                   events: bool = typer.Option(False, "--events", help="List every event too"),
                   json_out: Path = typer.Option(None, "--json", help="Write the report as JSON")):
        """Catch rate: caught / injected faults, time to catch, and how many were fixed."""
        from agentsdoc.chaos import report
        r = report.catch_report(since=parse_since(since), fault=fault, target=target)
        typer.echo(r.text(show_events=events))
        if json_out:
            json_out.write_text(json.dumps(r.to_dict(), indent=2, default=str))
            typer.echo(f"wrote {json_out}")
