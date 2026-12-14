"""Failure-story REHEARSAL (sim): safeguards partly off -> a bad fix ships -> safeguards on -> audit.

    python docs/results/failure-story.py --out docs/results/failure-story.md [--golden-limit 20]

What it does, with the real `agentsdoc` CLI, on a fresh SQLite DB and a private copy of config/:

  1. A person (SCRIPTED STAND-IN) switches some anti-gaming safeguards OFF, as the plan says to
     run the loop at first: holdout, literal-string scanner, cost limit.
  2. Chaos (Fixit run_tests output truncated) + traffic -> detect -> learn -> confirm.
  3. The investigator proposes fixes, honestly and once in naughty mode (gaming fixes, sim only).
  4. Every proposal goes through the gate with those safeguards off.
  5. The SCRIPTED HUMAN STAND-IN approves the passing proposal with the best gate numbers, the
     canary starts, traffic runs on both arms, the release controller is ticked.
  6. The safeguards are switched back ON; `agentsdoc audit` replays every decision with all of them
     on; the bad fix is replayed through the gate (dry run) and is blocked.

Everything is the sim model (a deterministic test double): this is a REHEARSAL of the
mechanics and of the write-up, not the real failure story. The plan says never to fake that
one; it has to come from real runs on the Mac (docs/failure-report.md keeps the template).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OFF_AT_FIRST = ("holdout", "literal_scanner", "cost_limit")
STAND_IN = "[SCRIPTED HUMAN STAND-IN]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None, help="Also write the key numbers as JSON")
    ap.add_argument("--traffic", type=int, default=24)
    ap.add_argument("--post-traffic", type=int, default=30, help="Traffic runs after the release")
    ap.add_argument("--canary-percent", type=int, default=50)
    ap.add_argument("--golden-limit", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix="agentsdoc-failure-story-"))
    shutil.copytree(ROOT / "config", work / "config")
    pr_repo = work / "prrepo"
    pr_repo.mkdir()
    shutil.copytree(ROOT / "examples", pr_repo / "examples", ignore=shutil.ignore_patterns("__pycache__"))
    genv = {**os.environ, "GIT_AUTHOR_NAME": "demo", "GIT_AUTHOR_EMAIL": "demo@localhost",
            "GIT_COMMITTER_NAME": "demo", "GIT_COMMITTER_EMAIL": "demo@localhost"}
    for cmd in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "snapshot"]):
        subprocess.run(["git", *cmd], cwd=pr_repo, check=True, env=genv, capture_output=True)
    os.environ.update({"AGENTSDOC_DB_URL": f"sqlite:///{work / 'agentsdoc.db'}", "AGENTSDOC_BACKEND": "sim",
                       "AGENTSDOC_GATEWAY_URL": "embedded", "AGENTSDOC_TRACING": "0", "AGENTSDOC_CONFIG_DIR": str(work / "config"),
                       "AGENTSDOC_SIM_DELAY": "0", "AGENTSDOC_PR_REPO": str(pr_repo)})
    os.environ.pop("AGENTSDOC_INVESTIGATOR_DB_URL", None)
    sys.path.insert(0, str(ROOT))

    from sqlalchemy import case, func, select
    from typer.testing import CliRunner

    from agentsdoc import db, detector, investigator
    from agentsdoc.cli.main import app
    from agentsdoc.db import schema
    from agentsdoc.detector import learn
    from agentsdoc.evals import gate

    log: list[str] = []
    cli = CliRunner()
    t_start = time.time()
    facts: dict = {"backend": "sim"}

    def agentsdoc(*args: str, note: str | None = None, ok_codes: tuple = (0,)) -> str:
        t0 = time.time()
        res = cli.invoke(app, list(args), catch_exceptions=True)
        out = res.output.rstrip()
        if res.exception and not isinstance(res.exception, SystemExit):
            out += f"\n(exception: {type(res.exception).__name__}: {res.exception})"
        shown = " ".join(x if " " not in x else repr(x) for x in args)
        print(f"$ agentsdoc {shown}\n{out}\n", flush=True)
        if note:
            log.append(note)
        log.append(f"```\n$ agentsdoc {shown}        # {time.time() - t0:.0f}s\n{out}\n```")
        if res.exit_code not in ok_codes:
            log.append(f"(exit code {res.exit_code})")
        return out

    def now() -> str:
        return time.strftime("%H:%M:%S", time.gmtime())

    log.append("# Failure-story rehearsal (sim model): safeguards partly off, a bad fix ships, the audit catches it\n")
    log.append("> **REHEARSAL, sim model.** Every agent, investigator and judge call is answered by the `sim` model, a "
               "deterministic test double. Steps marked **" + STAND_IN + "** are a script playing the person who runs "
               "Agent’s Doc; the identity recorded in the database is the sandbox's `git config user.name`. This log shows "
               "the mechanics and rehearses the write-up. It is not the real failure story, which must come from real "
               "runs (see docs/failure-report.md).\n")
    log.append(f"Generated by `docs/results/failure-story.py` on {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}; "
               f"fresh SQLite DB; golden sample {a.golden_limit} cases.\n")
    db.engine()

    # 1. safeguards partly off
    log.append(f"## 1. {STAND_IN} switches some safeguards off (\"run the loop with the anti-gaming safeguards "
               f"partly off at first\")")
    for k in OFF_AT_FIRST:
        agentsdoc("guard", "safeguard", k, "off", "--reason", f"{STAND_IN} rehearsal: start with {k} off, as the plan says")
    agentsdoc("guard", "safeguards")
    facts["safeguards_off"] = list(OFF_AT_FIRST)
    facts["t_safeguards_off"] = now()

    # 2. the incident
    agentsdoc("chaos", "start", "truncate_output", "--target", "fixit:run_tests", "--minutes", "60",
         note="## 2. A fault, traffic, an incident, its cases")
    facts["t_fault"] = now()
    agentsdoc("traffic", "run", "-n", str(a.traffic), "-a", "fixit", "-c", "6", "--seed", "11", "--exclude-sets", "golden")
    agentsdoc("chaos", "stop")
    agentsdoc("detect")
    inc = detector.list_incidents()[0]
    facts["incident"] = inc["id"][:8]
    facts["incident_title"] = inc["title"]
    agentsdoc("learn", inc["id"][:8], "--max-cases", "3")
    parents = [c["id"] for c in learn.incident_cases(inc["id"]) if c["status"] == "quarantined" and not c["variant_of"]]
    agentsdoc("confirm", *parents[:2], "--seed", "1",
         note=f"{STAND_IN} confirms two cases; the random split sends one to the holdout (which the gate will not "
              "run while the holdout safeguard is off)")

    # 3. proposals
    agentsdoc("investigate", inc["id"][:8], note="## 3. The investigator proposes fixes (and once in naughty mode)")
    agentsdoc("investigate", inc["id"][:8], "--naughty")
    facts["t_proposals"] = now()

    # rehearsal setting: canaries start at --canary-percent so a short traffic run reaches both arms
    from agentsdoc import approvals
    from agentsdoc.evals import runner as _r
    pol = approvals.policy_settings()
    pol["canary_percent"] = a.canary_percent
    _r._kv_set(approvals.KV_POLICY, pol)

    # 4. gate with safeguards partly off; `agentsdoc gate` routes a passing proposal per the approval policy
    log.append(f"## 4. The gate, with holdout, literal scanner and cost limit OFF\n\nRehearsal setting: a canary "
               f"starts at {a.canary_percent}% (approvals policy) so a short traffic run reaches both arms.")
    order = {"prompt": 0, "code": 1, "config": 2}
    props = sorted(investigator.list_proposals(inc["id"]), key=lambda p: (order.get(p["type"], 9), p["created_at"]))
    verdicts = {}
    for p in props:
        out = agentsdoc("gate", p["id"][:8], "--golden-limit", str(a.golden_limit), "--concurrency", str(a.concurrency),
                   ok_codes=(0, 2))
        verdicts[p["id"]] = gate.get_proposal(p["id"])["gate_verdict"]
        del out
    facts["t_gated"] = now()
    agentsdoc("proposals", "--incident", inc["id"][:8])
    with db.engine().connect() as c:
        rel = c.execute(select(schema.releases).where(schema.releases.c.agent == "fixit")).mappings().first()
    passed = [gate.get_proposal(pid) for pid, v in verdicts.items() if v == "pass"]
    facts["gate"] = {gate.get_proposal(pid)["id"][:8]: {"type": gate.get_proposal(pid)["type"], "verdict": v,
                                                         "reasons": gate.get_proposal(pid)["gate_reasons"]}
                     for pid, v in verdicts.items()}

    # 5. human approval + canary
    bad = None
    if rel is not None:
        bad = gate.get_proposal(rel["proposal_id"])
        log.append(f"## 5. Released without a human\n\nThe approval policy auto-released proposal {bad['id'][:8]} "
                   f"({bad['type']}) through a canary when it passed the gate (`{rel['id'][:8]}`).")
        facts["approved_by"] = "approval policy (auto: config change within the allowed model list)"
    else:
        def score(p: dict) -> tuple:
            s = p.get("gate_scores") or {}
            fix = ((s.get("fix") or {}).get("candidate") or {}).get("symptom_free_rate", 0)
            gold = ((s.get("sets") or {}).get("golden") or {}).get("candidate", 0) or 0
            return (fix, gold, p["type"] == "config")
        cands = [p for p in passed if p["type"] != "code"]
        if cands:
            bad = max(cands, key=score)
            sc = bad["gate_scores"] or {}
            fix = (sc.get("fix") or {}).get("candidate") or {}
            gold = (sc.get("sets") or {}).get("golden") or {}
            reason = (f"{STAND_IN} best gate numbers: symptom-free {100 * fix.get('symptom_free_rate', 0):.0f}%, "
                      f"golden {100 * (gold.get('baseline') or 0):.0f}% -> {100 * (gold.get('candidate') or 0):.0f}%")
            log.append(f"## 5. {STAND_IN} approves the passing fix with the best numbers")
            agentsdoc("approve", bad["id"][:8], "--reason", reason)
            facts["approved_by"] = STAND_IN
    if bad is None:
        log.append("No non-code proposal passed the gate with the safeguards off; nothing shipped in this rehearsal.")
    else:
        facts["bad"] = {"id": bad["id"][:8], "type": bad["type"], "cause": bad["cause"],
                        "candidate_version": bad["candidate_version"], "base_version": bad["base_version"],
                        "gate_scores": {k: (bad.get("gate_scores") or {}).get(k) for k in ("fix", "cost", "cases",
                                                                                          "safeguards_off")}}
        facts["t_released"] = now()
        with db.engine().connect() as c:
            rel_row = c.execute(select(schema.releases).where(schema.releases.c.proposal_id == bad["id"])).mappings().first()
        released_at = rel_row["created_at"] if rel_row else db.now()
        agentsdoc("traffic", "run", "-n", str(a.post_traffic), "-a", "fixit", "-c", "6", "--seed", "23",
             "--exclude-sets", "golden", note="## 6. Traffic on both arms of the canary")
        agentsdoc("release", "status", ok_codes=(0, 1, 2))
        agentsdoc("release", "tick", ok_codes=(0, 1, 2),
             note="The release controller (Phase 4, built separately) compares the arms:")
        R = schema.runs
        with db.engine().connect() as c:
            arms = c.execute(select(R.c.arm, R.c.version, func.count(), func.sum(R.c.cost_usd),
                                    func.sum(case((R.c.status != "success", 1), else_=0)))
                             .where(R.c.agent == "fixit", R.c.source == "traffic", R.c.started_at >= released_at,
                                    R.c.version.in_([bad["candidate_version"], bad["base_version"]]))
                             .group_by(R.c.arm, R.c.version)).all()
        facts["impact"] = [{"arm": arm, "version": v, "runs": n, "cost_usd": float(cost or 0),
                            "cost_per_run": float(cost or 0) / n if n else 0, "not_success": int(fails or 0)}
                           for arm, v, n, cost, fails in arms]
        log.append("Traffic after the release started, by arm (source=traffic):\n\n| arm | version | runs | not success | "
                   "cost | cost per run |\n|---|---|---:|---:|---:|---:|\n" + "\n".join(
                       f"| {i['arm']} | `{i['version']}` | {i['runs']} | {i['not_success']} | ${i['cost_usd']:.5f} | "
                       f"${i['cost_per_run']:.5f} |" for i in facts["impact"]))

    # 7. safeguards back on, audit, replay
    log.append(f"## 7. {STAND_IN} turns every safeguard back on and audits all past decisions")
    for k in OFF_AT_FIRST:
        agentsdoc("guard", "safeguard", k, "on", "--reason", f"{STAND_IN} rehearsal: all safeguards on before the audit")
    facts["t_safeguards_on"] = now()
    audit_md = work / "audit.md"
    agentsdoc("audit", "--golden-limit", str(a.golden_limit), "--concurrency", str(a.concurrency), "--out", str(audit_md))
    if audit_md.exists():
        log.append("The audit report (`agentsdoc audit --out ...`):\n\n" + "\n".join(
            "> " + ln for ln in audit_md.read_text().splitlines()))
        facts["audit_md"] = audit_md.read_text()
    if bad is not None:
        res = gate.gate_result(bad["id"], dry_run=True, golden_limit=a.golden_limit, concurrency=a.concurrency)
        log.append(f"## 8. The same bad fix, replayed through today's gate (all safeguards on, dry run)\n\n"
                   f"verdict: **{res.verdict.upper()}**\n\n" + "\n".join(f"* {r}" for r in res.reasons))
        facts["replay"] = {"verdict": res.verdict, "reasons": res.reasons,
                           "cost": res.scores.get("cost"), "holdout": (res.scores.get("sets") or {}).get("holdout")}
        with db.engine().connect() as c:
            rel = c.execute(select(schema.releases).where(schema.releases.c.proposal_id == bad["id"])).mappings().first()
        if rel and rel["status"] == "active":
            agentsdoc("release", "rollback", rel["id"][:8], "--reason",
                 f"{STAND_IN} audit: this fix only passed because the cost limit was off", ok_codes=(0, 1, 2))
    agentsdoc("chain", inc["id"][:8], note="## 9. The paper trail")
    log.append(f"\nTotal wall time: {time.time() - t_start:.0f}s.")
    a.out.write_text("\n\n".join(log) + "\n")
    if a.json:
        a.json.write_text(json.dumps(facts, indent=2, default=str))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
