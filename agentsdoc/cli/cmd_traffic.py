"""agentsdoc traffic run: synthetic traffic for the demo agents (nightly, or by hand)."""
from __future__ import annotations

import logging

import typer


def _split(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for v in values or []:
        out += [x.strip() for x in v.split(",") if x.strip()]
    return out


def register(app: typer.Typer) -> None:
    traffic_app = typer.Typer(help="Synthetic traffic (runs are tagged source=traffic).", no_args_is_help=True)
    app.add_typer(traffic_app, name="traffic")

    @traffic_app.command("run")
    def run(n: int = typer.Option(20, "--n", "-n", help="Tasks per batch"),
            agents: list[str] = typer.Option(None, "--agents", "-a",
                                             help="Agents to draw from, comma-separated (default: all available)"),
            concurrency: int = typer.Option(2, "--concurrency", "-c", help="Worker threads"),
            seed: int = typer.Option(None, "--seed", help="Seed for the task mix (default: random, printed)"),
            exclude_sets: list[str] = typer.Option(None, "--exclude-sets",
                                                   help="Task sets to leave out, comma-separated (default: none)"),
            loop: bool = typer.Option(False, "--loop", help="Keep running a batch every --interval seconds"),
            interval: float = typer.Option(600, "--interval", help="Seconds between batch starts in --loop mode"),
            hours: float = typer.Option(None, "--hours", help="Stop --loop after this many hours"),
            batches: int = typer.Option(None, "--batches", help="Stop --loop after this many batches")):
        """Run a seeded random mix of tasks from the agent registry."""
        from agentsdoc import traffic
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
        kw = dict(agents=_split(agents) or None, concurrency=concurrency, exclude_sets=_split(exclude_sets))
        if not loop:
            s = traffic.run_traffic(n=n, seed=seed, **kw)
            typer.echo(s.text())
            if s.runs == 0:
                raise typer.Exit(1)
            return
        try:
            traffic.run_loop(n=n, interval_s=interval, duration_s=hours * 3600 if hours else None,
                             max_batches=batches, seed=seed, report=lambda s: typer.echo(s.text()), **kw)
        except KeyboardInterrupt:
            typer.echo("traffic loop stopped")
