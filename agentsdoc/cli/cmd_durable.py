"""agentsdoc durable list | resume | steps | bench: durable (crash-safe) runs with DBOS."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime

import typer


def _ts(ms: int | None) -> str:
    if not ms:
        return "-"
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def register(app: typer.Typer) -> None:
    dur = typer.Typer(help="Durable runs: list and resume DBOS workflows (crash-safe agent tasks).",
                      no_args_is_help=True)
    app.add_typer(dur, name="durable")

    @dur.command("list")
    def list_cmd(status: str = typer.Option(None, "--status", "-s",
                                            help="PENDING, SUCCESS, ERROR, CANCELLED, ... (default: all)"),
                 limit: int = typer.Option(20, "--limit", "-n"),
                 as_json: bool = typer.Option(False, "--json")):
        """List durable workflows (newest first) with their Agent’s Doc run. PENDING = crashed or still running."""
        from agentsdoc import durable
        rows = durable.list_workflows(status=[status.upper()] if status else None, limit=limit)
        if as_json:
            typer.echo(json.dumps(rows, default=str, indent=2))
            return
        if not rows:
            typer.echo("no durable workflows")
            return
        typer.echo(f"{'workflow':<32} {'status':<10} {'run':<12} {'run status':<10} {'resumes':>7} "
                   f"{'replayed':>8}  {'task':<24} updated (UTC)")
        for r in rows:
            typer.echo(f"{r['workflow_id'][:32]:<32} {r['status']:<10} {(r['run_id'] or '-')[:10]:<12} "
                       f"{r['run_status'] or '-':<10} {r['resumes']:>7} {r['replayed_steps']:>8}  "
                       f"{(r['task_id'] or r['name'] or '')[:24]:<24} {_ts(r['updated_at'])}")

    @dur.command("resume")
    def resume_cmd(workflow_id: str = typer.Argument(None, help="One workflow id (default: every PENDING one)")):
        """Launch DBOS, which recovers pending workflows from their last checkpointed step, and wait."""
        from agentsdoc import durable
        durable.enable()
        try:
            results = durable.resume(workflow_id)
        finally:
            durable.shutdown()
        if not results:
            typer.echo("no pending workflows")
            return
        sim = " [sim model]" if os.environ.get("AGENTSDOC_BACKEND") == "sim" else ""
        failed = False
        for wid, res in results.items():
            if isinstance(res, dict):
                typer.echo(f"{wid}: run {res.get('run_id')} status {res.get('status')} "
                           f"resumed={res.get('resumed')}{sim}")
            else:
                failed = True
                typer.echo(f"{wid}: {res}", err=True)
        if failed:
            raise typer.Exit(1)

    @dur.command("steps")
    def steps_cmd(workflow_id: str = typer.Argument(...)):
        """Show a workflow's checkpointed steps (what a resume will replay instead of re-running)."""
        from agentsdoc import durable
        for s in durable.steps(workflow_id):
            took = ((s.get("completed_at_epoch_ms") or 0) - (s.get("started_at_epoch_ms") or 0))
            err = "  ERROR" if s.get("error") is not None else ""
            typer.echo(f"{s['function_id']:>4}  {s['function_name']:<28} {_ts(s.get('completed_at_epoch_ms'))}"
                       f"  {took:>6} ms{err}")

    @dur.command("bench")
    def bench_cmd(steps: int = typer.Option(200, "--steps"), payload: int = typer.Option(2000, "--payload-bytes")):
        """Measure checkpoint overhead per step, launch time, memory and threads."""
        from agentsdoc import durable
        try:
            res = durable.benchmark(steps, payload)
        finally:
            durable.shutdown()
        typer.echo(f"system db: {durable.system_db_url().split('@')[-1]}")
        typer.echo(f"{res['steps']} steps of {payload} B: {res['per_step_ms']:.2f} ms overhead per step "
                   f"({res['workflow_total_s']:.2f} s total)")
        typer.echo(f"launch {res['launch_s']:.2f} s; RSS {res['rss_before_mb']:.0f} -> "
                   f"{res['rss_after_launch_mb']:.0f} MB after import+launch -> {res['rss_after_run_mb']:.0f} MB "
                   f"after run; threads {res['threads_before']} -> {res['threads_after_launch']}")
