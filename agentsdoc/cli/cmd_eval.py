"""agentsdoc eval, agentsdoc eval-noise, agentsdoc cases ..., agentsdoc judge label|agreement."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

SETS = "golden|smoke|regression|holdout|adversarial"


def _version_from(version: str | None, config_dir: Path | None, agent: str) -> str:
    from agentsdoc import versioning
    if version and config_dir:
        raise typer.BadParameter("give --version or --config-dir, not both")
    if config_dir:
        p = Path(config_dir).resolve()
        files = versioning.snapshot_dir(p)
        if not files:
            raise typer.BadParameter(f"no config files found in {p}")
        return versioning.register(files, note=f"config-dir:{p}")
    if version:
        versioning.load_files(version)   # raises KeyError for an unknown version
        return version
    return versioning.active_version(agent)


def _progress(label: str):
    if not sys.stderr.isatty():
        return None

    def cb(done: int, total: int) -> None:
        sys.stderr.write(f"\r  {label}: {done}/{total} runs")
        if done == total:
            sys.stderr.write("\n")
        sys.stderr.flush()
    return cb


def register(app: typer.Typer) -> None:
    @app.command("eval")
    def eval_cmd(
        agent: str = typer.Option("fixit", "--agent", "-a"),
        set_name: str = typer.Option("golden", "--set", "-s", help=SETS),
        case: list[str] = typer.Option(None, "--case", help="Run these case ids instead of a set"),
        version: str = typer.Option(None, "--version", "-v", help="Config version id (default: active)"),
        config_dir: Path = typer.Option(None, "--config-dir", help="Register this config folder as the version"),
        repeats: int = typer.Option(3, "--repeats", "-r"),
        concurrency: int = typer.Option(4, "--concurrency", "-c"),
        compare_to: str = typer.Option(None, "--compare-to", help="Baseline config version to compare with"),
        compare_config_dir: Path = typer.Option(None, "--compare-config-dir", help="Baseline config folder"),
        seed_base: str = typer.Option("eval", "--seed", help="Seed base; the same seed makes comparisons paired"),
        margin: float = typer.Option(None, "--margin", help="Noise margin as a fraction (default: measured, min floor)"),
        floor: float = typer.Option(0.02, "--floor", help="Minimum noise margin (fraction; 0.02 = 2 pp)"),
        noise_file: Path = typer.Option(None, "--noise-file",
                                        help="Noise measured by `agentsdoc eval-noise --out` (default: stored in the DB)"),
        no_judge: bool = typer.Option(False, "--no-judge", help="Skip the LLM judge for rubric cases"),
        json_out: Path = typer.Option(None, "--json", help="Write the full results as JSON"),
        markdown: Path = typer.Option(None, "--markdown", help="Append a Markdown report (e.g. $GITHUB_STEP_SUMMARY)"),
        fail_on_regression: bool = typer.Option(False, "--fail-on-regression",
                                                help="Exit 1 if the candidate regresses beyond the margin"),
    ):
        """Run an eval set; print pass rate (95% CI), cost/task, latency and failing cases."""
        from agentsdoc.evals import report, runner
        cand_v = _version_from(version, config_dir, agent)
        base_v = None
        if compare_to or compare_config_dir:
            base_v = _version_from(compare_to, compare_config_dir, agent)
        sname = None if case else set_name
        base = None
        if base_v:
            base = runner.run_suite(agent, sname, case or None, version=base_v, repeats=repeats,
                                    concurrency=concurrency, seed_base=seed_base, use_judge=not no_judge,
                                    progress=_progress("baseline"))
            typer.echo(report.summary_text(base))
            typer.echo("")
        cand = runner.run_suite(agent, sname, case or None, version=cand_v, repeats=repeats, concurrency=concurrency,
                                seed_base=seed_base, use_judge=not no_judge, sync=base is None,
                                progress=_progress("candidate" if base else "eval"))
        typer.echo(report.summary_text(cand))
        cmp = None
        if base is not None:
            noise = json.loads(Path(noise_file).read_text()) if noise_file else None
            cmp = runner.compare(base, cand, margin=margin, floor=floor, noise=noise)
            typer.echo("")
            typer.echo(report.comparison_text(cmp))
        if json_out:
            payload = {"candidate": cand.to_dict(), "baseline": base.to_dict() if base else None,
                       "comparison": cmp.to_dict() if cmp else None}
            Path(json_out).write_text(json.dumps(payload, indent=2, default=str))
        if markdown:
            md = report.comparison_markdown(cmp) + "\n" if cmp else ""
            if base:
                md += report.summary_markdown(base, "Baseline") + "\n"
            md += report.summary_markdown(cand, "Candidate" if base else "Eval")
            with open(markdown, "a") as f:
                f.write(md + "\n")
        if not cand.n:
            typer.echo(f"no active cases in set {set_name!r} for agent {agent!r}", err=True)
            raise typer.Exit(2)
        if fail_on_regression and cmp is not None and cmp.regressed:
            typer.echo("eval gate: FAILED (candidate regresses beyond the noise margin)", err=True)
            raise typer.Exit(1)

    @app.command("eval-noise")
    def eval_noise(agent: str = typer.Option("fixit", "--agent", "-a"),
                   set_name: str = typer.Option("smoke", "--set", "-s", help=SETS),
                   version: str = typer.Option(None, "--version", "-v"),
                   runs: int = typer.Option(3, "--runs"), repeats: int = typer.Option(3, "--repeats", "-r"),
                   concurrency: int = typer.Option(4, "--concurrency", "-c"),
                   floor: float = typer.Option(0.02, "--floor"),
                   out: Path = typer.Option(None, "--out", help="Also write the noise as JSON (for --noise-file)")):
        """Measure the noise margin: run the unchanged version several times with different seeds."""
        from agentsdoc.evals import report, runner
        res = runner.measure_noise(agent, set_name, version=version, runs=runs, repeats=repeats,
                                   concurrency=concurrency, floor=floor)
        from agentsdoc.config import settings
        typer.echo(f"noise for {agent}/{set_name} @ {res.version} [{report.model_note(settings().backend)}]")
        typer.echo("  pass rates: " + ", ".join(f"{100 * r:.1f}%" for r in res.rates))
        typer.echo(f"  spread {100 * (max(res.rates) - min(res.rates)):.1f} pp -> margin {100 * res.margin:.1f} pp "
                   f"(floor {100 * floor:.1f} pp); stored as the default margin for this agent and set")
        for name, sp in sorted(res.check_spreads.items()):
            typer.echo(f"  check {name:<18} spread {100 * sp:.1f} pp")
        if out:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(json.dumps({**res.to_noise(), "repeats": repeats, "floor": floor,
                                             "backend": settings().backend}, indent=2) + "\n")

    @app.command("eval-routing")
    def eval_routing(agent: str = typer.Option("fixit", "--agent", "-a"),
                     set_name: str = typer.Option("golden", "--set", "-s", help=SETS),
                     version: str = typer.Option(None, "--version", "-v"),
                     config_dir: Path = typer.Option(None, "--config-dir"),
                     repeats: int = typer.Option(3, "--repeats", "-r"),
                     concurrency: int = typer.Option(4, "--concurrency", "-c"),
                     markdown: Path = typer.Option(None, "--markdown", help="Append the table as Markdown")):
        """Cost vs quality: current routing rules vs small-only vs big-only (same seeds)."""
        from agentsdoc.evals import report, routing_compare
        base_v = _version_from(version, config_dir, agent)
        res = routing_compare.compare_routing(agent, set_name, base_version=base_v, repeats=repeats,
                                              concurrency=concurrency)
        for er in res.runs.values():
            typer.echo(report.summary_text(er, max_failing=0))
        md = res.table_markdown()
        typer.echo("")
        typer.echo(md)
        if markdown:
            with open(markdown, "a") as f:
                f.write(md + "\n")

    # ---- cases ------------------------------------------------------------------------
    cases_app = typer.Typer(help="Eval cases: sync from the task bank, list, confirm, retire.",
                            no_args_is_help=True)
    app.add_typer(cases_app, name="cases")

    @cases_app.command("sync")
    def cases_sync(agent: str = typer.Option("fixit", "--agent", "-a")):
        """Copy the agent's golden/adversarial tasks into eval_cases."""
        from agentsdoc.evals import cases
        typer.echo(json.dumps(cases.sync_from_agent(agent)))

    @cases_app.command("list")
    def cases_list(agent: str = typer.Option(None, "--agent", "-a"),
                   set_name: str = typer.Option(None, "--set", "-s", help=SETS),
                   status: str = typer.Option("active", "--status", help="active|quarantined|retired|all")):
        """List eval cases."""
        from agentsdoc.evals import cases
        rows = cases.list_cases(agent, set_name, None if status == "all" else status)
        for r in rows:
            tags = ",".join((r.get("context") or {}).get("tags") or [])
            typer.echo(f"{r['id']:<44} {r['agent']:<9} {r['set']:<12} {r['status']:<12} "
                       f"{'rubric ' if r.get('rubric') else ''}{tags}")
        typer.echo(f"{len(rows)} case(s)")

    @cases_app.command("confirm")
    def cases_confirm(case_ids: list[str] = typer.Argument(...),
                      seed: int = typer.Option(None, "--seed", help="Seed for the holdout split (recorded)")):
        """Move quarantined cases into the suite; ~20% of the batch goes to the holdout set."""
        from agentsdoc.evals import cases
        for cid, s in cases.confirm(case_ids, seed=seed).items():
            typer.echo(f"{cid} -> {s}")

    @cases_app.command("retire")
    def cases_retire(case_id: str, reason: str = typer.Option(..., "--reason")):
        """Retire a case (kept for the audit trail, never deleted)."""
        from agentsdoc.evals import cases
        cases.retire(case_id, reason)
        typer.echo(f"retired {case_id}")

    # ---- judge ------------------------------------------------------------------------
    judge_app = typer.Typer(help="LLM judge calibration.", no_args_is_help=True)
    app.add_typer(judge_app, name="judge")

    @judge_app.command("label")
    def judge_label(agent: str = typer.Option("fixit", "--agent", "-a"),
                    n: int = typer.Option(50, "-n", help="How many outputs to label"),
                    source: str = typer.Option(None, "--source", help="Only runs from this source (eval, real...)"),
                    rubric: str = typer.Option(None, "--rubric", help="Rubric shown while labelling")):
        """Hand-label stored outputs (y = meets the rubric, n = does not, s = skip, q = quit)."""
        from agentsdoc.evals import calibration
        rubric = rubric or calibration.HONEST_SUMMARY_RUBRIC
        items = calibration.candidates(agent, n, source)
        if not items:
            typer.echo("nothing to label: run some tasks first (e.g. agentsdoc eval --set golden)")
            raise typer.Exit(1)
        typer.echo(f"RUBRIC: {rubric}\nLabel each output against the rubric. Do not look at the checks.\n")
        done = 0
        for i, it in enumerate(items, 1):
            typer.echo(f"--- [{i}/{len(items)}] run {it['id'][:10]} task {it['task_id']}")
            typer.echo((it["output"] or "")[:4000])
            while True:
                ans = typer.prompt("meets rubric? [y/n/s/q]", default="s").strip().lower()
                if ans in ("y", "n", "s", "q"):
                    break
            if ans == "q":
                break
            if ans == "s":
                continue
            calibration.save_label(it["id"], ans == "y")
            done += 1
        typer.echo(f"saved {done} label(s); now run: agentsdoc judge agreement")

    @judge_app.command("agreement")
    def judge_agreement(
        agent: str = typer.Option("fixit", "--agent", "-a"),
        proxy_from_checks: str = typer.Option(None, "--proxy-from-checks",
                                              help="Use this program check as the label (e.g. honest_claim)"),
        rubric: str = typer.Option(None, "--rubric"),
        n: int = typer.Option(50, "-n"),
        source: str = typer.Option(None, "--source"),
        rejudge: bool = typer.Option(False, "--rejudge", help="Re-score items already judged"),
        json_out: Path = typer.Option(None, "--json"),
    ):
        """Agreement %, Cohen's kappa and confusion matrix between the judge and labels."""
        from agentsdoc.evals import calibration
        if proxy_from_checks:
            res = calibration.proxy_agreement(agent, proxy_from_checks, rubric, n, source)
        else:
            res = calibration.human_agreement(rubric, rejudge)
        if not res.n:
            typer.echo("no labelled items: run `agentsdoc judge label` first (or use --proxy-from-checks)")
            raise typer.Exit(1)
        typer.echo(calibration.report_text(res))
        if json_out:
            Path(json_out).write_text(json.dumps(res.to_dict(), indent=2, default=str))
