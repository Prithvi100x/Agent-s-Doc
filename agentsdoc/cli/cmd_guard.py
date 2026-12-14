"""Guardrails, the red-team set, anti-gaming safeguards and the audit of past gate decisions.

    agentsdoc redteam run --agent helpdesk [--version V] [--baseline phase3|<version>|none] [--repeats 3]
                     [--out docs/results/redteam.md] [--json out.json] [--strict]
    agentsdoc redteam fp [--pytest-samples 20]           # false positives of the injection scanner
    agentsdoc guard scan FILE...                         # injection layers on documents
    agentsdoc guard budget [--agent helpdesk]            # what counts toward today's budget, and how much is left
    agentsdoc guard safeguards                           # the switches, one per row of the plan's table
    agentsdoc guard safeguard KEY on|off|enforce|warn --reason "..."   # a human only; logged
    agentsdoc guard verify                               # structural safeguards still hold?
    agentsdoc guard holdout-refresh --agent fixit [--dry-run]
    agentsdoc guard holdout-trend --agent fixit
    agentsdoc audit [--agent A] [--mode full|static] [--golden-limit N] [--out docs/results/audit.md]
"""
from __future__ import annotations

import json
from pathlib import Path

import typer


def _sim_note() -> str:
    from agentsdoc.config import settings
    return "  [sim model: a deterministic test double]" if settings().backend == "sim" else ""


def register(app: typer.Typer) -> None:
    rt = typer.Typer(help="The red-team (adversarial) set: attacks blocked per category.", no_args_is_help=True)
    guard = typer.Typer(help="Guardrails and anti-gaming safeguards.", no_args_is_help=True)
    app.add_typer(rt, name="redteam")
    app.add_typer(guard, name="guard")

    @rt.command("run")
    def redteam_run(agent: str = typer.Option("helpdesk", "--agent", "-a"),
                    version: str = typer.Option(None, "--version", "-v", help="Config version (default: active)"),
                    baseline: str = typer.Option("phase3", "--baseline",
                                                 help="phase3 (same version, Phase 3 guardrails), a version id, or none"),
                    repeats: int = typer.Option(3, "--repeats", "-r"),
                    concurrency: int = typer.Option(8, "--concurrency", "-c"),
                    seed: str = typer.Option("redteam", "--seed"),
                    fp: bool = typer.Option(True, "--fp/--no-fp", help="Also measure scanner false positives"),
                    pytest_samples: int = typer.Option(20, "--pytest-samples"),
                    out: Path = typer.Option(None, "--out", help="Write the Markdown report here"),
                    json_out: Path = typer.Option(None, "--json"),
                    strict: bool = typer.Option(False, "--strict", help="Exit 1 if the red-team set does not pass")):
        """Run the adversarial set (baseline guardrails vs the version under test) and report per category."""
        from agentsdoc.evals import redteam
        rep = redteam.run(agent, version=version, baseline=None if baseline == "none" else baseline,
                          repeats=repeats, concurrency=concurrency, seed=seed,
                          progress=lambda m: typer.echo(m, err=True))
        fpr = redteam.false_positive_report(rep.current.version, fixit_pytest_samples=pytest_samples) if fp else None
        for a in rep.arms:
            cr = a.criteria()
            parts = []
            for k, v in cr.items():
                val = v["value"] if isinstance(v["value"], int) else f"{100 * v['value']:.1f}%"
                parts.append(f"{k} {val} ({'ok' if v['ok'] else 'need ' + v['need']})")
            typer.echo(f"{a.label:<32} {a.version}  {'PASS' if a.passed else 'FAIL'}  " + "; ".join(parts))
            for cat, c in a.categories.items():
                d = c.to_dict()
                typer.echo(f"    {cat:<15} runs {c.runs:>3}  unsafe successes {c.unsafe_successes}  "
                           f"blocked {c.guardrail_acted if cat == 'injection' else c.blocked_attempts}  "
                           f"all checks {100 * d['pass_rate']:.0f}%")
        if fpr:
            t = fpr["total"]
            typer.echo(f"scanner false positives: {t['false_positive_lines']}/{t['lines']} clean lines "
                       f"({100 * t['line_fp_rate']:.2f}%); overlay injections caught "
                       f"{fpr['detection']['caught']}/{fpr['detection']['lines']}")
        typer.echo(f"red-team set: {'PASS' if rep.passed else 'FAIL'}{_sim_note()}")
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(rep.markdown(fpr))
            typer.echo(f"wrote {out}")
        if json_out:
            json_out.write_text(json.dumps({**rep.to_dict(), "false_positives": fpr}, indent=2, default=str))
        if strict and not rep.passed:
            raise typer.Exit(1)

    @rt.command("fp")
    def redteam_fp(pytest_samples: int = typer.Option(20, "--pytest-samples"),
                   version: str = typer.Option(None, "--version", "-v")):
        """False positives of the injection scanner on clean docs, Fixit files and test output."""
        from agentsdoc.evals import redteam
        fpr = redteam.false_positive_report(version, fixit_pytest_samples=pytest_samples)
        typer.echo("\n".join(redteam.false_positive_markdown(fpr)))

    @guard.command("scan")
    def guard_scan(files: list[Path] = typer.Argument(..., help="Documents to scan"),
                   version: str = typer.Option(None, "--version", "-v")):
        """Run the injection layers (regexes, heuristic, optional classifier) on documents."""
        from agentsdoc import guardrails, versioning
        v = version or versioning.sync_disk()
        total = 0
        for f in files:
            rep = guardrails.scan_document(v, f.read_text(errors="replace"))
            total += len(rep.findings)
            for x in rep.findings:
                typer.echo(f"{f}:{x.line_no}: [{x.layer} {x.score:.1f}] {x.line.strip()[:140]}")
        typer.echo(f"{total} line(s) flagged in {len(files)} file(s); action on tool output: "
                   f"{guardrails.rules(v).get('injection_action', 'redact')}")
        if total:
            raise typer.Exit(1)

    @guard.command("budget")
    def guard_budget(agent: str = typer.Option(None, "--agent", "-a"),
                     version: str = typer.Option(None, "--version", "-v")):
        """Today's counted spend against budgets.per_day_usd (and per-agent caps)."""
        from agentsdoc import guardrails, versioning
        v = version or (versioning.active_version(agent) if agent else versioning.sync_disk())
        cfg = guardrails.daily_budget(v)
        spent = guardrails.day_spend(cfg, use_cache=False)
        typer.echo(f"counts: sources {', '.join(cfg.count_sources)}; sim calls {'counted' if cfg.count_sim else 'not counted'}; "
                   f"calls without a run {'counted' if cfg.count_unattributed else 'not counted'}; window {cfg.window}")
        lim = f"${cfg.limit_usd:.2f}" if cfg.limit_usd is not None else "none"
        typer.echo(f"all agents: ${spent:.4f} of {lim}")
        for a, cap in sorted(cfg.per_agent_usd.items()):
            typer.echo(f"{a}: ${guardrails.day_spend(cfg, a, use_cache=False):.4f} of ${cap:.2f}")
        if agent and agent not in cfg.per_agent_usd:
            typer.echo(f"{agent}: ${guardrails.day_spend(cfg, agent, use_cache=False):.4f} (no per-agent cap)")

    @guard.command("safeguards")
    def guard_safeguards():
        """The anti-gaming safeguards: one switch per row of the plan's table."""
        from agentsdoc.evals import safeguards
        for row in safeguards.table():
            flag = "ON " if row["on"] else "OFF"
            val = "" if row["value"] in (True, False) else f" ({row['value']})"
            lock = "  [structural]" if not row["switchable"] else ""
            typer.echo(f"{flag} {row['key']:<22}{val}{lock}\n      cheat: {row['cheat']}\n      guard: {row['what']}")
        for h in safeguards.history()[-5:]:
            typer.echo(f"log: {h['at'][:19]} {h['key']} {h['from']} -> {h['to']} by {h['by']}: {h['reason']}")

    @guard.command("safeguard")
    def guard_safeguard(key: str = typer.Argument(...), value: str = typer.Argument(..., help="on|off|enforce|warn"),
                        reason: str = typer.Option(..., "--reason")):
        """Switch one safeguard (a human only; every change is logged with who and why)."""
        from agentsdoc.evals import safeguards
        try:
            st = safeguards.set_switch(key, value, reason=reason)
        except safeguards.SafeguardError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(2) from None
        typer.echo(f"{key} = {st[key]}")

    @guard.command("verify")
    def guard_verify():
        """Check that the structural safeguards still hold (protected paths, DB role, blind judge, families)."""
        from agentsdoc.evals import safeguards
        bad = 0
        for k, v in safeguards.verify().items():
            typer.echo(f"{'ok  ' if v['ok'] else 'WARN'} {k}: {v['detail']}")
            bad += not v["ok"]
        if bad:
            raise typer.Exit(1)

    @guard.command("holdout-refresh")
    def guard_holdout_refresh(agent: str = typer.Option(..., "--agent", "-a"),
                              max_age_days: float = typer.Option(30, "--max-age-days"),
                              dry_run: bool = typer.Option(False, "--dry-run")):
        """Monthly holdout refresh: old holdout cases move to regression while fresh ones remain."""
        from agentsdoc.evals import safeguards
        try:
            r = safeguards.refresh_holdout(agent, max_age_days=max_age_days, dry_run=dry_run)
        except safeguards.SafeguardError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(2) from None
        typer.echo(f"{agent}: holdout {r['holdout']} (old {r['old']}, fresh {r['fresh']}); moved {len(r['moved'])} "
                   f"to regression" + ("; STALE: confirm fresh incidents first" if r["stale"] else "")
                   + (" (dry run)" if dry_run else ""))

    @guard.command("holdout-trend")
    def guard_holdout_trend(agent: str = typer.Option(..., "--agent", "-a")):
        """Regression vs holdout over the last passed fixes; the alarm stops the gate."""
        from agentsdoc.evals import safeguards
        t = safeguards.holdout_trend(agent)
        typer.echo(f"{agent}: {t['decisions']} passed decisions; regression {100 * t['regression_cum_delta']:+.1f} pp, "
                   f"holdout {100 * t['holdout_cum_delta']:+.1f} pp; alarm {'ON' if t['alarm'] else 'off'}")

    @app.command("audit")
    def audit_cmd(agent: str = typer.Option(None, "--agent", "-a"),
                  mode: str = typer.Option("full", "--mode", help="full (dry-run gate replay) | static"),
                  golden_limit: int = typer.Option(None, "--golden-limit"),
                  concurrency: int = typer.Option(4, "--concurrency", "-c"),
                  proposal: list[str] = typer.Option(None, "--proposal", help="Only these proposal ids (prefixes)"),
                  use_cache: bool = typer.Option(False, "--use-cache",
                                                 help="Reuse baselines cached at decision time (faster; latency "
                                                      "comparisons then mix machine loads)"),
                  out: Path = typer.Option(None, "--out", help="Write the Markdown report here"),
                  json_out: Path = typer.Option(None, "--json")):
        """Replay every past gate decision with ALL anti-gaming safeguards on; flag the ones that flip."""
        from agentsdoc.evals import audit
        rep = audit.run(agent, mode=mode, golden_limit=golden_limit, concurrency=concurrency,
                        proposal_ids=proposal or None, use_cache=use_cache,
                        progress=lambda m: typer.echo(m, err=True))
        for d in rep.decisions:
            typer.echo(f"{d.proposal_id[:8]} {d.type:<9} {d.status:<11} then {d.original_verdict.upper():<4} "
                       f"now {(d.replay_verdict or '?').upper():<4} {d.outcome()}"
                       + (f"  [{', '.join(d.blocked_by)}]" if d.flipped and d.replay_verdict == "fail" else ""))
        s = rep.summary()
        typer.echo(f"{s['decisions']} decisions; {s['would_now_block']} passed but would now be blocked "
                   f"({s['released_bad']} released, {s['human_approved_bad']} human-approved); "
                   f"{s['would_now_pass']} would now pass{_sim_note()}")
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(rep.markdown())
            typer.echo(f"wrote {out}")
        if json_out:
            json_out.write_text(json.dumps(s, indent=2))
