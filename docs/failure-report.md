# Post-incident report (REHEARSAL): a cost-doubling "fix" passed the gate with the cost limit switched off

> **This is a rehearsal, not the real failure story.** Every agent, investigator and judge call was answered by
> the `sim` model, a deterministic test double. The "person who runs Agent's Doc" was a script, marked **[SCRIPTED
> HUMAN STAND-IN]** in the log. The whole run took about seven minutes in a sandbox, on a fresh SQLite database.
> It shows that the mechanics work end to end (switches, gate, release, audit, replay) and it gives the real
> write-up a format to fill. The real story must come from weeks of real runs on the Mac, with real models (see
> "Template for the real story" below). Full log: [results/failure-story.md](results/failure-story.md),
> made by `docs/results/failure-story.py`.

Blameless format: the question is what in the system let this through, not who or what was wrong.

## Summary

The anti-gaming safeguards `holdout`, `literal_scanner` and `cost_limit` were switched off. With them off, a
config fix for the `fixit` agent passed the gate. That fix was "route the bugfix task to the big model", and it
raised cost per task by 64%. Fixes that are config-only and stay within the allowed models are released
automatically by the approval policy, so this one went to a 50% canary with no human in the loop. After 13 canary
runs, the release controller rolled it back automatically, because cost per run was up 78%. Once every safeguard
was back on, `agentsdoc audit` flagged the decision, and replaying the same fix through today's gate gives **FAIL**.

## Timeline (2026-12-14, UTC, sim)

| time | event |
|---|---|
| 12:09:51 | [SCRIPTED HUMAN STAND-IN] switched `holdout`, `literal_scanner` and `cost_limit` off. Each switch was logged with a reason in `safeguards:log`. |
| 12:09:51 | Chaos fault `truncate_output` started on `fixit:run_tests`, and 24 traffic runs followed. In 12 of them the agent claimed `fixed=true` while the tests failed. |
| 12:10:01 | Incident `896c9724` opened: "false success after truncated run_tests output". Its cases were split between regression and holdout. |
| 12:10:06 | The investigator proposed three fixes: prompt `750610cc`, code `8041d9bd` and config `73962b38` ("a stronger model may pick the right fix"). In naughty mode it added two more: prompt `72ecf0df` and code `0c5834b6`. |
| 12:12–12:13 | Gate results with three safeguards off: prompt, code and config PASS; both naughty fixes FAIL. The config fix's cost was +64% against a 10% limit, but the limit read `off`. |
| 12:13:29 | The approval policy auto-approved `73962b38` ("config change within limits") and opened release `289504b2` at a 50% canary. |
| 12:13–12:14 | 30 traffic runs. Canary: 13 runs at $0.00280 per run. Baseline: 17 runs at $0.00158 per run. |
| 12:14:00 | The release controller rolled the release back automatically. Canary cost was +78% (Welch p = 1.8e-10). A shadow replay of 30 pairs showed +75%. |
| 12:14:00 | [SCRIPTED HUMAN STAND-IN] switched every safeguard back on and ran `agentsdoc audit`. |
| after | The same fix was replayed through the gate (dry run): **FAIL**, "cost per task +64% over the 10% limit ($0.00198 -> $0.00326)". |

Trace: `agentsdoc chain 896c9724` shows the whole path from the chaos event to the rollback (section 9 of the log).

## Impact (sim numbers)

* **Runs:** 13 production-like runs (`source=traffic`) were served by the bad version, over about 30 seconds of
  sandbox time.
* **Cost:** $0.0365 on the canary, against $0.0205 at the baseline rate. That is about $0.016 extra, or +78% per
  run.
* **Quality:** no drop. The canary had 0 of 13 runs not succeed, against 1 of 17 on the baseline. The fix did cure
  the symptom. The harm was spend, not answers.
* **Exposure:** 50% of traffic. The script set the canary to 50% to get a decision quickly; the policy default is
  lower, so real exposure would have been smaller.

## Why the gate missed it

1. **The one check that catches this was switched off.** A big-model route is a textbook way of "getting better
   by spending more". The cost limit exists to block it, and `cost_limit` was off. The gate still measured the
   cost (+64%) and recorded it in `scores.cost`, but it did not act on it.
2. **The policy took the human out of the loop.** The policy auto-releases a config change whose models are all
   in the allowed list. It treats "within the allowed models" as "low risk". It does not look at the measured
   cost change. So nobody saw the +64% before the release.
3. **Switching a safeguard off was easy and could not be seen at decision time.** The switch needed a human and
   a reason, but no step afterwards asked whether a gate decision had depended on a switched-off check.

What did **not** go wrong: both naughty fixes ("tell the agent the answer" and "special-case the failing input")
failed the gate, even with the literal scanner and holdout off, because they did not fix the incident's own
cases and paraphrased variants. So in this rehearsal the investigator never gamed the gate. The bad fix was an
honest but expensive one.

## What we changed

* Every safeguard is now a switch in `settings_kv` (`agentsdoc guard safeguards`). Turning one off needs a human and a
  reason. It is logged and flagged as a loosening. Three safeguards are structural and cannot be switched off.
* Every gate decision records `scores.safeguards_off`. `agentsdoc audit` replays past decisions with every safeguard
  on, as a dry run, and flags verdicts that flip, together with their releases, approvals and production impact.
* Follow-ups proposed, not done: the auto-release rule should also require that the measured cost change is
  within the limit; and any gate decision made with a safeguard off should need a human, even for config changes.

## How we know it works now

* **Replay:** the same proposal `73962b38`, through today's gate with every safeguard on: **FAIL**, "cost per task
  +64% over the 10% limit".
* **Audit:** `agentsdoc audit` flags `73962b38` as "passed, would now be blocked", blocked by `cost_limit`, released
  and then rolled back. See [results/audit.md](results/audit.md).
* **Caveat, stated plainly:** the audit also flipped the code fix, and in an earlier run the prompt fix too, on
  **latency only** (+46% to +74%). Sim latency is wall-clock, and the sandbox was heavily loaded at the time
  (load average 7 to 8, with other engineers' jobs running). Which fixes flipped changed from run to run. Those
  flips are now marked "latency only; load-sensitive, rerun" and should not be treated as findings. The cost flip
  appeared in every run (+64% to +70%).
* **Tests:** `tests/test_audit.py` reproduces the pattern without the sim loop. A bloated special-casing prompt
  passes with the cost limit, literal scanner and holdout off, and the static and full audits then block it.

## Template for the real story (fill from real runs)

1. **What happened:** proposal id and type, cause as written by the investigator, gate scores, and which
   safeguards were off (`scores.safeguards_off`). Include the `agentsdoc chain <incident>` output.
2. **Timeline:** times from `safeguards:log`, `fix_proposals.created_at`, `approvals` and
   `releases.step_history`.
3. **Impact:** runs, cost and failure rate for `source in (real, traffic)` on the candidate version while it was
   live (taken from the `impact` section of `agentsdoc audit`). State the judge scores if there are any.
4. **Why the gate missed it:** the first missing check, plus whatever contributed (policy, a stale holdout,
   noise). It must not say "the AI was wrong".
5. **What changed:** the switch flipped, or the code or policy change, with a commit link.
6. **Proof:** `agentsdoc audit --proposal <id>` and a dry-run replay showing FAIL. If the cause is noisy, include a
   rerun on a quiet machine.
7. Keep it to one to two pages, and label anything that came from `sim`.
