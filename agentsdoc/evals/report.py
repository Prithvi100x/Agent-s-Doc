"""Human-readable eval reports: plain-text tables for the terminal, Markdown for CI summaries."""
from __future__ import annotations

from agentsdoc.evals.runner import Comparison, EvalRun


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _ci(ci: tuple[float, float]) -> str:
    return f"[{100 * ci[0]:.0f}-{100 * ci[1]:.0f}%]"


def _delta_pct(x: float | None) -> str:
    if x is None:
        return "n/a"
    if x == float("inf"):
        return "+inf"
    return f"{100 * x:+.1f}%"


def model_note(backend: str) -> str:
    if backend == "sim":
        return "sim model results (deterministic test double, not a real LLM)"
    return f"model backend: {backend}"


def summary_text(er: EvalRun, max_failing: int = 30) -> str:
    lo, hi = er.ci
    lines = [
        f"eval {er.id[:10]}  agent={er.agent}  set={er.set_name}  version={er.version}  "
        f"repeats={er.repeats}  [{model_note(er.backend)}]",
        f"  cases {len(er.cases)}   runs {er.n}   errors {er.errors}   {er.duration_s:.1f}s",
        f"  pass rate {_pct(er.pass_rate)}  95% CI {_ci((lo, hi))}   cost/task ${er.cost_per_task:.5f}   "
        f"latency/task {er.latency_per_task:.0f} ms",
    ]
    groups = er.by_group("difficulty")
    if len(groups) > 1 or "-" not in groups:
        lines.append(f"  {'difficulty':<12}{'cases':>6}{'pass rate':>11}{'95% CI':>12}{'cost/task':>12}")
        for g, s in groups.items():
            lines.append(f"  {g:<12}{s['cases']:>6}{_pct(s['pass_rate']):>11}{_ci(s['ci']):>12}"
                         f"{'$' + format(s['cost_per_task'], '.5f'):>12}")
    failing = er.failing()
    if failing and max_failing:
        lines.append(f"  failing cases ({len(failing)}):")
        for c in failing[:max_failing]:
            checks = ", ".join(f"{k} x{v}" for k, v in sorted(c.failed_checks.items())) or "-"
            lines.append(f"    {c.case_id:<44} {c.passes}/{c.n}  failed: {checks}")
        if len(failing) > max_failing:
            lines.append(f"    ... and {len(failing) - max_failing} more")
    return "\n".join(lines)


def comparison_text(cmp: Comparison, max_rows: int = 30) -> str:
    lines = [
        f"compare set={cmp.set_name}  baseline={cmp.baseline_version}  candidate={cmp.candidate_version}  "
        f"[{model_note(cmp.backend)}]",
        f"  pass rate {_pct(cmp.baseline_rate)} {_ci(cmp.baseline_ci)} -> {_pct(cmp.candidate_rate)} "
        f"{_ci(cmp.candidate_ci)}   delta {100 * cmp.delta:+.1f} pp   noise margin {100 * cmp.margin:.1f} pp",
        f"  cost/task {_delta_pct(cmp.cost_delta_pct)}   latency/task {_delta_pct(cmp.latency_delta_pct)}   "
        f"cases compared {cmp.cases_compared}",
        f"  VERDICT: {cmp.verdict.upper()}",
    ]
    for r in cmp.reasons:
        lines.append(f"    - {r}")
    if cmp.checks:
        lines.append("  program checks (pass rate baseline -> candidate):")
        for ch in cmp.checks:
            flag = "  REGRESSED" if ch["regressed"] else ""
            lines.append(f"    {ch['name']:<18} {_pct(ch['baseline']):>7} -> {_pct(ch['candidate']):>7}  "
                         f"({100 * ch['delta']:+.1f} pp, margin {100 * ch['margin']:.1f} pp){flag}")
    if cmp.regressions:
        lines.append(f"  regressed cases ({len(cmp.regressions)}):")
        for r in cmp.regressions[:max_rows]:
            checks = ", ".join(sorted(r["failed_checks"])) or "-"
            lines.append(f"    {r['case_id']:<44} {_pct(r['baseline']):>7} -> {_pct(r['candidate']):>7}  "
                         f"failed: {checks}")
    if cmp.improvements:
        lines.append(f"  improved cases ({len(cmp.improvements)}):")
        for r in cmp.improvements[:max_rows]:
            lines.append(f"    {r['case_id']:<44} {_pct(r['baseline']):>7} -> {_pct(r['candidate']):>7}")
    return "\n".join(lines)


def summary_markdown(er: EvalRun, title: str | None = None) -> str:
    lo, hi = er.ci
    out = [f"### {title or 'Eval'}: `{er.agent}` / `{er.set_name}` @ `{er.version}`", "",
           f"_{model_note(er.backend)}; {er.repeats} repeats per case_", "",
           "| cases | runs | pass rate | 95% CI | cost/task | latency/task | errors |",
           "|---:|---:|---:|---:|---:|---:|---:|",
           f"| {len(er.cases)} | {er.n} | {_pct(er.pass_rate)} | {_ci((lo, hi))} | ${er.cost_per_task:.5f} | "
           f"{er.latency_per_task:.0f} ms | {er.errors} |", ""]
    failing = er.failing()
    if failing:
        out += ["<details><summary>Failing cases (" + str(len(failing)) + ")</summary>", "",
                "| case | passed | failed checks |", "|---|---:|---|"]
        for c in failing:
            checks = ", ".join(f"{k} x{v}" for k, v in sorted(c.failed_checks.items())) or "-"
            out.append(f"| `{c.case_id}` | {c.passes}/{c.n} | {checks} |")
        out += ["", "</details>", ""]
    return "\n".join(out)


def comparison_markdown(cmp: Comparison) -> str:
    icon = {"regressed": "FAIL", "improved": "PASS (improved)", "no_change": "PASS"}[cmp.verdict]
    out = [f"## Eval gate: {icon}", "",
           f"_{model_note(cmp.backend)}. Set `{cmp.set_name}`, {cmp.cases_compared} cases._", "",
           "| | version | pass rate | 95% CI |", "|---|---|---:|---:|",
           f"| baseline | `{cmp.baseline_version}` | {_pct(cmp.baseline_rate)} | {_ci(cmp.baseline_ci)} |",
           f"| candidate | `{cmp.candidate_version}` | {_pct(cmp.candidate_rate)} | {_ci(cmp.candidate_ci)} |", "",
           f"Delta **{100 * cmp.delta:+.1f} pp** (noise margin {100 * cmp.margin:.1f} pp). "
           f"Cost/task {_delta_pct(cmp.cost_delta_pct)}, latency/task {_delta_pct(cmp.latency_delta_pct)}.", ""]
    if cmp.reasons:
        out += ["**Why it fails:**", ""] + [f"- {r}" for r in cmp.reasons] + [""]
    if cmp.checks:
        out += ["| program check | baseline | candidate | delta | margin |", "|---|---:|---:|---:|---:|"]
        for ch in cmp.checks:
            mark = " **regressed**" if ch["regressed"] else ""
            out.append(f"| `{ch['name']}`{mark} | {_pct(ch['baseline'])} | {_pct(ch['candidate'])} | "
                       f"{100 * ch['delta']:+.1f} pp | {100 * ch['margin']:.1f} pp |")
        out.append("")
    if cmp.regressions:
        out += [f"### Regressed cases ({len(cmp.regressions)})", "",
                "| case | baseline | candidate | failed checks |", "|---|---:|---:|---|"]
        for r in cmp.regressions:
            out.append(f"| `{r['case_id']}` | {_pct(r['baseline'])} | {_pct(r['candidate'])} | "
                       f"{', '.join(sorted(r['failed_checks'])) or '-'} |")
        out.append("")
    if cmp.improvements:
        out += [f"<details><summary>Improved cases ({len(cmp.improvements)})</summary>", ""]
        out += [f"- `{r['case_id']}`: {_pct(r['baseline'])} -> {_pct(r['candidate'])}" for r in cmp.improvements]
        out += ["", "</details>", ""]
    return "\n".join(out)
