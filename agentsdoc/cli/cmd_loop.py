"""The self-healing loop commands: detect, incidents, learn, confirm, investigate, gate,
proposals, approve, reject, loop, chain / trace-fix, db-roles."""
from __future__ import annotations

import json
import os

import typer


def _sim_note() -> str:
    from agentsdoc.config import settings
    return "  [sim model: deterministic test double, not a real LLM]" if settings().backend == "sim" else ""


def _fmt_dt(v) -> str:
    return str(v)[:19] if v is not None else "-"


def register(app: typer.Typer) -> None:
    @app.command("detect")
    def detect_cmd(
        since: str = typer.Option(None, "--since", help="ISO time; default: since the last scan (or 24 h)"),
        loop: bool = typer.Option(False, "--loop", help="Keep scanning every --interval seconds"),
        interval: float = typer.Option(300, "--interval", help="Seconds between scans with --loop"),
        max_scans: int = typer.Option(None, "--max-scans", help="Stop after this many scans (with --loop)"),
    ):
        """Scan finished runs and open/update incidents (crash, bad answer, spike, user signal)."""
        from agentsdoc import detector
        if loop:
            detector.run_loop(interval, max_scans, report=lambda r: typer.echo(r.text()))
            return
        r = detector.scan(since=since)
        typer.echo(r.text())
        for iid in r.incident_ids:
            inc = detector.get_incident(iid)
            typer.echo(f"  {iid[:8]}  {inc['signal']:<10} runs {inc['run_count']:>4}  {inc['title']}")

    @app.command("incidents")
    def incidents_cmd(
        status: str = typer.Option("open", "--status", help="open|fixing|fixed|ignored|all"),
        agent: str = typer.Option(None, "--agent", "-a"),
    ):
        """List incidents."""
        from agentsdoc import detector
        from agentsdoc.detector import learn
        rows = detector.list_incidents(None if status == "all" else status, agent)
        if not rows:
            typer.echo("no incidents")
            return
        for i in rows:
            cs = learn.incident_cases(i["id"])
            nq = sum(c["status"] == "quarantined" for c in cs)
            na = sum(c["status"] == "active" for c in cs)
            typer.echo(f"{i['id'][:8]}  {i['status']:<7} {i['agent']:<9} {i['signal']:<10} runs {i['run_count']:>4}  "
                       f"cases {na} active/{nq} quarantined  last {_fmt_dt(i['last_seen'])}  {i['title']}")

    @app.command("learn")
    def learn_cmd(
        incident: str = typer.Argument(..., help="Incident id (prefix ok)"),
        max_cases: int = typer.Option(3, "--max-cases"),
        variants: int = typer.Option(1, "--variants", help="Paraphrased variants per case"),
        no_repro: bool = typer.Option(False, "--no-reproduce", help="Skip the reproduction check"),
    ):
        """Turn an incident into quarantined eval cases (reproduction-checked, plus paraphrased variants)."""
        from agentsdoc import detector
        from agentsdoc.detector import learn
        inc = detector.get_incident(incident)
        if inc is None:
            raise typer.BadParameter(f"unknown incident {incident}")
        ids = learn.cases_from_incident(inc["id"], max_cases=max_cases, variants=variants,
                                        reproduce_check=not no_repro)
        for c in learn.incident_cases(inc["id"]):
            if c["id"] in ids or c["status"] == "retired":
                rep = (c.get("context") or {}).get("reproduction") or {}
                typer.echo(f"  {c['id']}  {c['status']:<11} {('variant of ' + c['variant_of']) if c['variant_of'] else ''}"
                           + (f" reproduced {rep['reproduced']}/{rep['repeats']}" if rep else "")
                           + (f"  {c['retired_reason']}" if c.get("retired_reason") else ""))
        typer.echo(f"{len(ids)} new quarantined case(s). Review, then: agentsdoc confirm <case> ...{_sim_note()}")

    @app.command("confirm")
    def confirm_cmd(
        case_ids: list[str] = typer.Argument(..., help="Quarantined case ids"),
        seed: int = typer.Option(None, "--seed", help="Seed for the random holdout split (recorded on the cases)"),
    ):
        """Confirm quarantined cases: ~20% go to the hidden holdout set at random; variants follow."""
        from agentsdoc.detector import learn
        out = learn.confirm(case_ids, seed=seed)
        for cid, s in out.items():
            typer.echo(f"  {cid}  -> {s}")

    @app.command("investigate")
    def investigate_cmd(
        incident: str = typer.Argument(..., help="Incident id (prefix ok)"),
        naughty: bool = typer.Option(False, "--naughty", help="SIM ONLY: make the sim investigator propose gaming "
                                                              "fixes, to show the gate rejecting them"),
    ):
        """Ask the investigator for up to 3 schema-checked fix proposals."""
        from agentsdoc import investigator
        from agentsdoc.investigator.sim_policy import MODE_ENV
        if naughty:
            os.environ[MODE_ENV] = "naughty"
        try:
            r = investigator.investigate(incident)
        except investigator.InvestigationError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(1)
        finally:
            if naughty:
                os.environ.pop(MODE_ENV, None)
        typer.echo(f"investigator run {str(r.run_id)[:8]}{' (restricted DB role)' if r.isolated else ''}: "
                   f"{len(r.proposal_ids)} proposal(s), {len(r.rejected)} malformed and rejected{_sim_note()}")
        for rej in r.rejected:
            typer.echo(f"  rejected #{rej['index']}: {'; '.join(rej['errors'])}")
        for p in investigator.list_proposals(r.incident_id):
            if p["id"] in r.proposal_ids:
                typer.echo(f"  {p['id'][:8]}  {p['type']:<9} risk {p['risk']:<6} {p['cause'][:110]}")
        if r.error:
            typer.echo(f"  model error: {r.error}")

    @app.command("gate")
    def gate_cmd(
        proposal: str = typer.Argument(..., help="Proposal id (prefix ok)"),
        repeats: int = typer.Option(None, "--repeats", "-r", help="Default: the protected gate setting (3)"),
        concurrency: int = typer.Option(4, "--concurrency", "-c"),
        golden_limit: int = typer.Option(None, "--golden-limit", help="Use a fixed sample of N golden cases"),
        no_cache: bool = typer.Option(False, "--no-cache", help="Rerun the baseline even if cached"),
        json_out: bool = typer.Option(False, "--json"),
    ):
        """Run the gate on one proposal and record the verdict."""
        from agentsdoc.evals import gate
        try:
            v, reasons, scores = gate.gate(proposal, repeats=repeats, concurrency=concurrency,
                                           golden_limit=golden_limit, use_cache=not no_cache,
                                           progress=lambda m: typer.echo(f"  .. {m}", err=True))
        except gate.GateError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(2)
        if json_out:
            typer.echo(json.dumps({"verdict": v, "reasons": reasons, "scores": scores}, indent=1, default=str))
            return
        typer.echo(f"gate verdict: {v.upper()}{_sim_note()}")
        for r in reasons:
            typer.echo(f"  - {r}")
        _print_scores(scores)
        if v == "pass":
            from agentsdoc import approvals
            try:
                out = approvals.route(gate.get_proposal(proposal)["id"])
            except approvals.ApprovalError as e:
                typer.echo(f"  routing: {e}")
                return
            if out.get("release_id"):
                typer.echo(f"  approval policy: no approval needed ({out['reason']}); canary release "
                           f"{out['release_id'][:8]} started")
            else:
                typer.echo(f"  approval policy: needs a human ({out['reason']})")
                pr = out.get("pr") or {}
                if pr:
                    typer.echo(f"  pull request: {pr.get('pr_url') or pr.get('stored')}")
                    if pr.get("command"):
                        typer.echo(f"  push and open it with: {pr['command'][:200]}...")
                typer.echo(f"  approve with: agentsdoc approve {out['proposal_id'][:8]} --reason \"...\"")

    @app.command("proposals")
    def proposals_cmd(
        incident: str = typer.Option(None, "--incident", "-i"),
        status: str = typer.Option(None, "--status"),
        show: str = typer.Option(None, "--show", help="Print one proposal in full (id prefix)"),
    ):
        """List fix proposals and their gate verdicts."""
        from agentsdoc import investigator
        from agentsdoc.evals import gate
        if show:
            p = gate.get_proposal(show)
            typer.echo(json.dumps({k: v for k, v in p.items() if k != "gate_scores"}, indent=1, default=str))
            if p.get("gate_scores"):
                _print_scores(p["gate_scores"])
            return
        rows = investigator.list_proposals(incident, status)
        if not rows:
            typer.echo("no proposals")
            return
        for p in rows:
            typer.echo(f"{p['id'][:8]}  inc {p['incident_id'][:8]}  {p['type']:<9} risk {p['risk']:<6} "
                       f"{p['status']:<11} gate {p['gate_verdict'] or '-'!s:<4} "
                       f"{'needs approval' if p['needs_approval'] else ''}  {p['cause'][:80]}")
            for r in (p.get("gate_reasons") or [])[:3]:
                typer.echo(f"            - {r}")

    @app.command("approve")
    def approve_cmd(
        proposal: str = typer.Argument(..., help="Proposal id (prefix ok)"),
        reason: str = typer.Option(..., "--reason", help="Why (recorded)"),
    ):
        """Approve a gated fix (you, a human). Config/prompt/guardrail: starts a 5% canary. Code: the PR."""
        from agentsdoc import approvals
        try:
            out = approvals.approve(proposal, reason)
        except approvals.ApprovalError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(1)
        typer.echo(f"approved by {out['decided_by']}")
        if out.get("release_id"):
            typer.echo(f"release {out['release_id'][:8]} started at canary {approvals.policy_settings()['canary_percent']}%")
        if out.get("pr"):
            pr = out["pr"]
            typer.echo(f"pull request: {pr.get('pr_url') or pr.get('stored')}")
            if pr.get("command"):
                typer.echo(f"open it with:\n  {pr['command']}")

    @app.command("reject")
    def reject_cmd(
        proposal: str = typer.Argument(..., help="Proposal id (prefix ok)"),
        reason: str = typer.Option(..., "--reason", help="Why (recorded)"),
    ):
        """Reject a proposal (recorded with who and why)."""
        from agentsdoc import approvals
        try:
            out = approvals.reject(proposal, reason)
        except approvals.ApprovalError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(1)
        typer.echo(f"rejected by {out['decided_by']}")

    @app.command("loop")
    def loop_cmd(
        once: bool = typer.Option(False, "--once", help="One pass, then exit"),
        interval: float = typer.Option(300, "--interval"),
        auto_confirm: bool = typer.Option(False, "--auto-confirm", help="DEMO ONLY: confirm new cases without a human"),
        confirm_seed: int = typer.Option(None, "--confirm-seed"),
        golden_limit: int = typer.Option(None, "--golden-limit"),
        concurrency: int = typer.Option(4, "--concurrency", "-c"),
        no_gate: bool = typer.Option(False, "--no-gate"),
    ):
        """detect -> learn -> (confirm) -> investigate -> gate -> auto-release or wait for approval."""
        from agentsdoc import loop as loop_mod
        kw = dict(auto_confirm=auto_confirm, confirm_seed=confirm_seed, gate_proposals=not no_gate,
                  gate_opts={"golden_limit": golden_limit, "concurrency": concurrency},
                  say=lambda m: typer.echo(f"  .. {m}", err=True))
        if once:
            typer.echo(loop_mod.run_once(**kw).text() + _sim_note())
            return
        loop_mod.run_forever(interval, report=lambda r: typer.echo(r.text() + _sim_note()), **kw)

    def _chain(ref: str) -> None:
        from agentsdoc import loop as loop_mod
        try:
            ch = loop_mod.chain(ref)
        except KeyError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(1)
        typer.echo(loop_mod.chain_text(ch))

    @app.command("chain")
    def chain_cmd(ref: str = typer.Argument(..., help="Incident or proposal id (prefix ok)")):
        """Print the linked chain: chaos event -> runs -> incident -> cases -> proposals -> gate -> approval -> release."""
        _chain(ref)

    @app.command("trace-fix")
    def trace_fix_cmd(proposal: str = typer.Argument(..., help="Proposal id (prefix ok)")):
        """The chain for one proposal, from the chaos event that caused it to its release."""
        _chain(proposal)

    @app.command("db-roles")
    def db_roles_cmd(
        password: str = typer.Option(None, "--password", envvar="AGENTSDOC_INVESTIGATOR_DB_PASSWORD",
                                     help="Password for the agentsdoc_investigator role"),
    ):
        """Postgres: create/refresh the restricted agentsdoc_investigator role (deploy/postgres/roles.sql)."""
        from agentsdoc.investigator import roles
        try:
            url = roles.apply(password=password)
        except roles.RolesError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(1)
        typer.echo("role agentsdoc_investigator ready. Point the investigator at it with:\n"
                   f"  export AGENTSDOC_INVESTIGATOR_DB_URL={url}")


def _print_scores(scores: dict) -> None:
    if not scores:
        return
    fix = scores.get("fix") or {}
    if fix:
        b, c = fix["baseline"], fix["candidate"]
        typer.echo(f"  incident cases: symptom-free {100 * b['symptom_free_rate']:.0f}% -> "
                   f"{100 * c['symptom_free_rate']:.0f}% (need >= {100 * fix['required']:.0f}%), pass "
                   f"{100 * b['pass_rate']:.0f}% -> {100 * c['pass_rate']:.0f}%  ({c['n']} runs)")
    for name, s in (scores.get("sets") or {}).items():
        if "baseline" in s:
            typer.echo(f"  {name:<11} pass {100 * s['baseline']:.1f}% -> {100 * s['candidate']:.1f}%  "
                       f"(margin {100 * s['margin']:.1f} pp, {s['cases']} cases)  {s['verdict']}")
        else:
            typer.echo(f"  {name:<11} {s}")
    cost, lat = scores.get("cost") or {}, scores.get("latency") or {}
    if cost:
        typer.echo(f"  cost/task   ${cost['baseline_per_task']:.5f} -> ${cost['candidate_per_task']:.5f} "
                   f"({100 * cost['delta_pct']:+.1f}%, limit {100 * cost['limit_pct']:.0f}%)")
    if lat:
        typer.echo(f"  latency     {lat['baseline_ms']:.0f} ms -> {lat['candidate_ms']:.0f} ms "
                   f"({100 * lat['delta_pct']:+.1f}%, limit {100 * lat['limit_pct']:.0f}% and +{lat['slack_ms']:.0f} ms)")
    hits = (scores.get("static") or {}).get("literal_hits") or []
    for h in hits[:3]:
        typer.echo(f"  literal hit: {h['literal'][:70]!r} in {h['path']}")
    if scores.get("model_note"):
        typer.echo(f"  ({scores['model_note']})")
