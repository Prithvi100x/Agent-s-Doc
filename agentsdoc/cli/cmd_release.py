"""agentsdoc release: canary status, controller ticks, shadow replay, manual start and rollback."""
from __future__ import annotations

import json

import typer


def _sim_note() -> str:
    from agentsdoc.config import settings
    return "  [sim model: deterministic test double, not a real LLM]" if settings().backend == "sim" else ""


def _rate(a) -> str:
    if not a.n:
        return "-"
    lo, hi = a.ci
    return f"{a.fail_rate * 100:.0f}% [{lo * 100:.0f}-{hi * 100:.0f}] n={a.n}"


def _status_lines(ev) -> list[str]:
    rel = ev.release
    c, b, s = ev.canary, ev.baseline, ev.shadow
    test, p = ev.failure_test
    lines = [f"{rel['id'][:8]}  {rel['agent']:<9} {ev.percent:>3}%  {rel['baseline_version'][:10]} -> "
             f"{rel['candidate_version'][:10]}  proposal {(rel.get('proposal_id') or '-')[:8]}"]
    lines.append(f"    failure rate  canary {_rate(c):<22} baseline {_rate(b):<22} "
                 + (f"one-sided {test} p={p:.3f}" if test != "none" else "no test yet"))
    cost = (f"{(c.mean_cost / b.mean_cost - 1) * 100:+.0f}%" if b.mean_cost > 0 and c.n else "-")
    lat = (f"{(c.mean_latency / b.mean_latency - 1) * 100:+.0f}%" if b.mean_latency > 0 and c.n else "-")
    lines.append(f"    cost/task     canary ${c.mean_cost:.5f}  baseline ${b.mean_cost:.5f}  ({cost})   "
                 f"latency {c.mean_latency:.0f} vs {b.mean_latency:.0f} ms ({lat})")
    if c.judge or b.judge:
        lines.append(f"    judge         canary {c.mean_judge if c.mean_judge is not None else '-'} (n={len(c.judge)})"
                     f"  baseline {b.mean_judge if b.mean_judge is not None else '-'} (n={len(b.judge)})")
    else:
        lines.append("    judge         no judge scores on live runs")
    if s and s.pairs:
        lines.append(f"    shadow        {s.pairs} pairs: canary failed {s.canary_failures}, baseline "
                     f"{s.baseline_failures}; only-canary {s.worse} / only-baseline {s.better} "
                     f"(McNemar p={s.p_failure:.3f})")
    else:
        lines.append("    shadow        no shadow replay yet")
    lines.append(f"    this step     {ev.canary_step_runs} canary runs since the step started")
    lines.append(f"    next action   {ev.next_action()}")
    return lines


def register(app: typer.Typer) -> None:
    rel_app = typer.Typer(help="Canary releases: status, controller ticks, shadow replay, rollback.",
                          no_args_is_help=True)
    app.add_typer(rel_app, name="release")

    @rel_app.command("status")
    def status_cmd(
        agent: str = typer.Option(None, "--agent", "-a"),
        all_: bool = typer.Option(False, "--all", help="Also list finished releases"),
        as_json: bool = typer.Option(False, "--json"),
    ):
        """Canary progress: percent, canary vs baseline metrics with 95% CIs, and the next action."""
        from agentsdoc.release import controller
        active = controller.list_releases("active", agent)
        pol = controller.policy()
        evs = [controller.evaluate(r, pol) for r in active]
        if as_json:
            typer.echo(json.dumps([e.to_dict() | {"release_id": e.release_id} for e in evs], indent=2, default=str))
            return
        if not evs:
            typer.echo("no active releases")
        for ev in evs:
            typer.echo("\n".join(_status_lines(ev)))
        if all_:
            done = [r for r in controller.list_releases(None, agent, limit=20) if r["status"] != "active"]
            if done:
                typer.echo("\nfinished releases:")
            for r in done:
                typer.echo(f"{r['id'][:8]}  {r['agent']:<9} {r['status']:<11} {str(r['updated_at'])[:19]}  "
                           f"{r.get('outcome_reason') or ''}")
        typer.echo(f"steps {pol['steps']}  min runs/step {pol['min_runs_per_step']} "
                   f"({pol['min_live_runs_with_shadow']} with >= {pol['shadow_min_pairs']} shadow pairs)  "
                   f"alpha {pol['alpha']}  min effect {pol['min_failure_effect']}  "
                   f"max cost +{float(pol['max_cost_increase']) * 100:.0f}%" + _sim_note())

    @rel_app.command("tick")
    def tick_cmd(
        release: str = typer.Argument(None, help="Release id (prefix ok); default: every active release"),
        loop: bool = typer.Option(False, "--loop", help="Keep ticking every --interval seconds"),
        interval: float = typer.Option(60, "--interval"),
        max_ticks: int = typer.Option(None, "--max-ticks", help="Stop --loop after this many ticks"),
        no_shadow: bool = typer.Option(False, "--no-shadow", help="Do not run the shadow replay"),
        concurrency: int = typer.Option(4, "--concurrency", "-c", help="Shadow replay worker threads"),
    ):
        """Evaluate active releases and act: step up, promote, roll back, or wait."""
        from agentsdoc.release import controller
        kw = dict(release_id=release, run_shadow=not no_shadow, concurrency=concurrency)
        if loop:
            try:
                controller.run_loop(interval, max_ticks, report=lambda r: typer.echo(r.text()), **kw)
            except KeyboardInterrupt:
                typer.echo("release controller stopped")
            return
        res = controller.tick(**kw)
        if not res:
            typer.echo("no active releases")
        for r in res:
            typer.echo(r.text())

    @rel_app.command("shadow")
    def shadow_cmd(
        release: str = typer.Argument(..., help="Release id (prefix ok)"),
        n: int = typer.Option(None, "--n", "-n", help="Tasks to replay (default: policy shadow_tasks)"),
        concurrency: int = typer.Option(4, "--concurrency", "-c"),
    ):
        """Replay the agent's recent real/traffic tasks on both versions (dry-run) and store the pairs."""
        from agentsdoc.release import controller, shadow
        rel = controller.get_release(release)
        res = shadow.replay_release(rel["id"], n=n or int(controller.policy()["shadow_tasks"]) or 30,
                                    concurrency=concurrency)
        typer.echo(res.text())

    @rel_app.command("rollback")
    def rollback_cmd(
        release: str = typer.Argument(..., help="Release id (prefix ok)"),
        reason: str = typer.Option(..., "--reason", "-r"),
    ):
        """Roll a release back by hand (new runs get the baseline at once)."""
        from agentsdoc.release import controller
        try:
            r = controller.rollback(release, reason)
        except controller.ReleaseError as e:
            raise typer.BadParameter(str(e)) from None
        typer.echo(r.text())

    @rel_app.command("start")
    def start_cmd(
        target: str = typer.Argument(None, help="Approved proposal id, or a config version id (prefix ok)"),
        agent: str = typer.Option(None, "--agent", "-a", help="Agent (needed for a version or --from-config)"),
        from_config: str = typer.Option(None, "--from-config",
                                        help="Register this directory (laid out like config/) as the candidate"),
        percent: int = typer.Option(None, "--percent", help="Starting canary percent (default: first step)"),
    ):
        """Start a canary by hand (demos, humans). Proposals must be approved first (`agentsdoc approve`)."""
        from agentsdoc.release import controller
        if not target and not from_config:
            raise typer.BadParameter("give a proposal id, a version id, or --from-config DIR")
        try:
            rid = controller.start(target, agent, from_config=from_config, percent=percent)
        except Exception as e:  # noqa: BLE001 - ReleaseError / ApprovalError
            raise typer.BadParameter(str(e)) from None
        rel = controller.get_release(rid)
        typer.echo(f"release {rid[:8]} started: {rel['agent']} {rel['baseline_version']} -> "
                   f"{rel['candidate_version']} at canary {rel['canary_percent']}%")

    @rel_app.command("policy")
    def policy_cmd(
        set_: list[str] = typer.Option(None, "--set", help="key=value (JSON value), e.g. min_runs_per_step=10"),
    ):
        """Show the release thresholds, or change them (human only)."""
        from agentsdoc.release import controller
        if set_:
            upd = {}
            for kv in set_:
                if "=" not in kv:
                    raise typer.BadParameter(f"expected key=value, got {kv!r}")
                k, v = kv.split("=", 1)
                try:
                    upd[k.strip()] = json.loads(v)
                except json.JSONDecodeError:
                    upd[k.strip()] = v
            try:
                controller.set_policy(upd)
            except Exception as e:  # noqa: BLE001
                raise typer.BadParameter(str(e)) from None
        for k, v in controller.policy().items():
            typer.echo(f"{k:<26} {json.dumps(v)}")
