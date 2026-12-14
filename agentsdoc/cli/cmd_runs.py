"""agentsdoc mark-bad, agentsdoc runs."""
from __future__ import annotations

import typer
from sqlalchemy import select

from agentsdoc import db
from agentsdoc.db import schema


def register(app: typer.Typer) -> None:
    @app.command("mark-bad")
    def mark_bad(run_id: str = typer.Argument(..., help="Run id (a unique prefix is enough)"),
                 note: str = typer.Option(None, "--note", "-n", help="Why the run is bad")):
        """Flag a run as bad by hand. The detector turns it into an incident."""
        from agentsdoc.sdk.core import mark_bad as _mb
        if _mb(run_id, note):
            typer.echo(f"marked {run_id} as bad")
        else:
            typer.echo(f"no run matches {run_id}", err=True)
            raise typer.Exit(1)

    @app.command("runs")
    def runs(limit: int = typer.Option(20, "--limit", "-n"), agent: str = typer.Option(None, "--agent")):
        """List recent runs."""
        t = schema.runs
        q = select(t).order_by(t.c.started_at.desc()).limit(limit)
        if agent:
            q = q.where(t.c.agent == agent)
        with db.engine().connect() as c:
            rows = c.execute(q).mappings().all()
        for r in rows:
            typer.echo(f"{r['id'][:10]}  {r['agent']:<9} {r['task_type'] or '-':<10} {r['status']:<8} "
                       f"${r['cost_usd']:.5f}  {int(r['latency_ms'] or 0):>6}ms  {r['source']:<7} "
                       f"{(r['task_id'] or '')[:40]}")
