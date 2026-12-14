"""Phase 4 demo: a good fix steps up to 100% and is promoted; bad releases roll back on their own.

Runs the real `agentsdoc` CLI commands in order and writes a Markdown run log:

    python docs/results/phase4-demo.py --out docs/results/phase4-rollback.md

Parts:
  1. The Phase 3 chain, short: chaos -> traffic -> detect -> learn -> confirm -> investigate ->
     gate (prompt fix only, a fixed golden sample) -> a human approves -> canary at 5%.
  2. The good release: traffic batches + `agentsdoc release tick` until the controller has stepped
     5 -> 25 -> 50 -> 100% and promoted it (proposal "released", incident "fixed").
  3. A deliberately bad config (Fixit's prompt without any "run the tests" instruction),
     released by hand at 5% with the default policy: the shadow replay of recent tasks
     catches it at the first tick and the controller rolls it back.
  4. The same bad config with shadow replay switched off, started at 25%: live canary
     traffic alone triggers the rollback (failure-rate test).

It always uses the sim model (AGENTSDOC_BACKEND=sim, a deterministic test double), a fresh
SQLite database in a temp dir and a private copy of config/, so it never touches your live
config or database. The `agentsdoc approve` / `agentsdoc release start` steps are scripted stand-ins for
the person who runs the demo (identity: git config user.name or $USER).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def make_bad_config(src: Path, dst: Path) -> None:
    """A copy of the config whose Fixit prompt has no instruction to run the tests."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    p = dst / "prompts" / "fixit" / "system.md"
    lines = [ln for ln in p.read_text().splitlines(True) if not re.search(r"run the tests", ln, re.IGNORECASE)]
    p.write_text("".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=40, help="Traffic runs per batch between ticks")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--golden-limit", type=int, default=10)
    ap.add_argument("--max-ticks", type=int, default=14)
    a = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix="agentsdoc-p4-demo-"))
    shutil.copytree(ROOT / "config", work / "config")
    os.environ.update({"AGENTSDOC_DB_URL": f"sqlite:///{work / 'agentsdoc.db'}", "AGENTSDOC_BACKEND": "sim",
                       "AGENTSDOC_GATEWAY_URL": "embedded", "AGENTSDOC_TRACING": "0", "AGENTSDOC_CONFIG_DIR": str(work / "config"),
                       "AGENTSDOC_SIM_DELAY": "0"})
    os.environ.pop("AGENTSDOC_INVESTIGATOR_DB_URL", None)
    sys.path.insert(0, str(ROOT))

    from typer.testing import CliRunner

    from agentsdoc import db, detector, investigator
    from agentsdoc.cli.main import app
    from agentsdoc.detector import learn
    from agentsdoc.release import controller

    log: list[str] = []
    cli = CliRunner()
    t_start = time.time()
    c = str(a.concurrency)

    def agentsdoc(*args: str, note: str | None = None) -> str:
        t0 = time.time()
        res = cli.invoke(app, list(args), catch_exceptions=False)
        out = "\n".join(ln for ln in res.output.rstrip().splitlines()
                        if not ln.startswith("WARNING opentelemetry"))   # tracer re-init noise from CliRunner
        shown = " ".join(x if " " not in x else repr(x) for x in args)
        print(f"$ agentsdoc {shown}\n{out}\n", flush=True)
        if note:
            log.append(note)
        log.append(f"```\n$ agentsdoc {shown}        # {time.time() - t0:.0f}s\n{out}\n```")
        if res.exit_code != 0:
            log.append(f"(exit code {res.exit_code})")
        return out

    def traffic(seed: int, n: int | None = None, note: str | None = None) -> str:
        return agentsdoc("traffic", "run", "-n", str(n or a.batch), "-a", "fixit", "-c", c, "--seed", str(seed),
                    "--exclude-sets", "golden", note=note)

    def release_until_done(rid: str, seed0: int, label: str) -> dict:
        for i in range(a.max_ticks):
            traffic(seed0 + i)
            agentsdoc("release", "tick", rid[:8], "-c", c)
            rel = controller.get_release(rid)
            if rel["status"] != "active":
                return rel
        return controller.get_release(rid)

    log.append("# Phase 4 run log: safe rollouts — sim model\n")
    log.append("> **Sim model results.** Every agent, investigator and judge call here is answered by the `sim` "
               "model, a deterministic test double, not a real LLM. The run shows the release mechanics "
               "(canary split, step-up, shadow replay, automatic rollback, promotion); the failure rates are "
               "properties of the sim, not evidence of real-model quality.\n")
    log.append(f"Database: a fresh SQLite file in a temp dir. Generated by `docs/results/phase4-demo.py` on "
               f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.\n")
    db.engine()

    # -- 0. history -----------------------------------------------------------------------
    traffic(1, note="## 0. Some normal traffic first (the shadow replay draws on recent real/traffic tasks)")
    agentsdoc("release", "policy", note="The release policy (settings_kv `release:policy`, a protected table):")

    # -- 1. the Phase 3 chain, short ------------------------------------------------------------
    agentsdoc("chaos", "start", "truncate_output", "--target", "fixit:run_tests", "--minutes", "60",
         note="## 1. A fault, caught and turned into a gated, approved prompt fix (Phase 3, abbreviated)")
    traffic(11, n=24)
    agentsdoc("chaos", "stop")
    agentsdoc("detect")
    inc = detector.list_incidents()[0]
    agentsdoc("learn", inc["id"][:8], "--max-cases", "3")
    parents = [x["id"] for x in learn.incident_cases(inc["id"]) if x["status"] == "quarantined" and not x["variant_of"]]
    agentsdoc("confirm", *parents[:2], "--seed", "1")
    agentsdoc("investigate", inc["id"][:8])
    prompt = [p for p in investigator.list_proposals(inc["id"]) if p["type"] == "prompt"]
    if not prompt:
        raise SystemExit("the investigator proposed no prompt fix")
    pid = prompt[0]["id"]
    agentsdoc("gate", pid[:8], "--concurrency", c, "--golden-limit", str(a.golden_limit))
    out = agentsdoc("approve", pid[:8], "--reason", "summary-line rule passed the gate (sim); start the canary",
               note="A human approves the prompt fix; approvals.start_release creates the canary at 5%:")
    rel = controller.list_releases("active", "fixit")
    if not rel:
        raise SystemExit("no release was started:\n" + out)
    good = rel[0]["id"]

    # -- 2. good release -----------------------------------------------------------------------
    log.append("## 2. The good fix: traffic + `agentsdoc release tick` until promoted\n\nThe first tick runs the shadow "
               "replay (the last 30 distinct tasks, both versions, same seed, dry-run). With >= 20 shadow pairs the "
               "controller needs 5 live canary runs per step instead of 20.")
    agentsdoc("release", "status")
    traffic(100)
    agentsdoc("release", "tick", good[:8], "-c", c)
    agentsdoc("release", "status", note="`agentsdoc release status` after the first tick (canary vs baseline with 95% Wilson "
                                   "intervals, the shadow pairs, and the next action):")
    release_until_done(good, 101, "good")
    agentsdoc("release", "status", "--all")
    agentsdoc("chain", inc["id"][:8], note="The linked chain now ends in a promoted release, and the incident is fixed:")

    # -- 3. bad release, default policy (shadow on) -----------------------------------------------
    bad = work / "bad-config"
    make_bad_config(work / "config", bad)
    log.append("## 3. A bad change, rolled back automatically (default policy: shadow replay on)\n\n"
               "`bad-config` is a copy of the live config whose Fixit prompt has no instruction to run the "
               "tests (every line containing \"run the tests\" removed). Without it the sim agent often claims "
               "a fix without verifying it.")
    agentsdoc("release", "start", "--from-config", str(bad), "--agent", "fixit")
    rid = controller.list_releases("active", "fixit")[0]["id"]
    release_until_done(rid, 200, "bad-shadow")
    agentsdoc("release", "status", "--all")

    # -- 4. bad release, live evidence only ----------------------------------------------------
    log.append("## 4. The same bad change with shadow replay off: live canary traffic alone triggers the rollback\n\n"
               "Started at 25% by hand so a 40-run batch gives the canary enough runs (at 5% it would take a few "
               "hundred runs; that is why shadow replay exists).")
    agentsdoc("release", "policy", "--set", "shadow_tasks=0")
    agentsdoc("release", "start", "--from-config", str(bad), "--agent", "fixit", "--percent", "25")
    rid2 = controller.list_releases("active", "fixit")[0]["id"]
    release_until_done(rid2, 300, "bad-live")
    agentsdoc("release", "policy", "--set", "shadow_tasks=30")
    agentsdoc("release", "status", "--all", note="## 5. All releases")

    log.append(f"\nTotal wall time: {time.time() - t_start:.0f}s.")
    a.out.write_text("\n\n".join(log) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
