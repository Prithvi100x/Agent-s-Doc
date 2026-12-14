# Phase 4 gate evidence: a bad release is rolled back automatically (sim model)

> **Sim model results.** Every agent, investigator and judge call below is answered by the `sim` model, a
> deterministic test double, not a real LLM. The run demonstrates the release machinery (canary split,
> step-up, shadow replay, automatic rollback, promotion, the linked paper trail). The failure rates are
> properties of the sim agent, not evidence about any real model.

Generated with `python docs/results/phase4-demo.py --out ...` on a fresh SQLite database and a private copy
of `config/` (wall time about 11 minutes in the sandbox, most of it Fixit runs running pytest).

## What happened (this run)

| Release | Candidate | Start | Outcome | Trigger |
|---|---|---|---|---|
| `6982fd7a` | Phase 3 prompt fix (summary-line rule), gated and approved by a human | 5% | **promoted** after 5 -> 25 -> 50 -> 100% | at every step the canary was no worse (0% vs 0% failures live, 0/30 vs 0/30 shadow pairs, cost +10%, under the +25% limit); proposal `released`, incident `fixed` |
| `0fb23646` | bad config: Fixit prompt with no "run the tests" instruction | 5% | **rolled back** at the first tick | shadow replay: canary failed 12/30 tasks vs baseline 1/30; 11 tasks failed only on the canary, 0 only on the baseline (exact McNemar p=4.9e-04) |
| `fd600f27` | same bad config, shadow replay off (`shadow_tasks=0`) | 25% | **rolled back** at the second tick | live canary failure rate 37% vs baseline 2% (Fisher one-sided p=1.1e-04, n=19 vs 61). At the first tick it had only 9 canary runs (fewer than `min_runs_rollback`=10), so it waited |

## Be honest about the evidence

* **Demo traffic is small and synthetic.** At 5% a canary gets about 2 runs per 40-run batch. A live-only
  failure-rate test needs more than 10 canary runs, so at 5% it takes a few hundred runs before it can roll
  anything back. That is why release 3 was started at 25% by hand.
* **Shadow replay supplies most of the statistical power early on.** It replays the last 30 distinct
  real/traffic tasks on both versions with the same seed and compares them pair by pair, so most per-task
  noise cancels. It is still synthetic evidence: the tasks are re-runs of past inputs, high-risk tools run in
  dry-run mode, and with the sim model a fixed seed makes both arms deterministic. So the controller still
  needs live canary runs at every step: 5 instead of 20 when there are at least 20 shadow pairs.
* **The good fix shows no improvement here, only "no worse".** The fault it fixes (truncated `run_tests`
  output) had been stopped before the release, so both versions pass. The controller promotes a change that
  is not shown to be worse. It does not need the change to be shown better. The gate proved the improvement
  earlier, on the incident's cases.
* **Repeated looks.** The controller re-tests at every tick, which raises the false-alarm rate above alpha.
  It guards against this with a minimum effect size (+10 percentage points) and minimum sample sizes. A false
  rollback costs little because the baseline keeps serving.
* Numbers change from run to run: traffic seeds are fixed, but run ids (and so the canary hash buckets) are
  random. An earlier run of the same script gave: shadow 16/30 vs 0/30 (p=1.5e-05), and live 43% vs 0%
  (Fisher p=7.8e-04, n=14 vs 26).

## Recording the rollback on video (Mac)

Use a fresh Postgres database and a private copy of `config/`. A promotion writes the candidate's files to
`AGENTSDOC_CONFIG_DIR`, and the daily budget in `config/guardrails.yaml` counts all LLM spend on the database.
Run these with `agentsdoc up` already running (Postgres in Docker):

```bash
cd ~/agentsdoc && source .venv/bin/activate
docker compose -f deploy/docker-compose.yml exec -T postgres createdb -U agentsdoc agentsdoc_p4video
export AGENTSDOC_DB_URL=postgresql+psycopg://agentsdoc:agentsdoc@localhost:5432/agentsdoc_p4video
export AGENTSDOC_BACKEND=sim AGENTSDOC_SIM_DELAY=0 AGENTSDOC_GATEWAY_URL=embedded   # sim: reproducible on camera
rm -rf /tmp/agentsdoc-video && mkdir -p /tmp/agentsdoc-video && cp -R config /tmp/agentsdoc-video/config
export AGENTSDOC_CONFIG_DIR=/tmp/agentsdoc-video/config

# off camera: history for the shadow replay
agentsdoc traffic run -n 40 -a fixit -c 4 --seed 1 --exclude-sets golden

# on camera
cp -R /tmp/agentsdoc-video/config /tmp/agentsdoc-video/bad
grep -iv "run the tests" /tmp/agentsdoc-video/config/prompts/fixit/system.md > /tmp/agentsdoc-video/bad/prompts/fixit/system.md
diff /tmp/agentsdoc-video/config/prompts/fixit/system.md /tmp/agentsdoc-video/bad/prompts/fixit/system.md
agentsdoc release start --from-config /tmp/agentsdoc-video/bad --agent fixit
agentsdoc release status
agentsdoc traffic run -n 40 -a fixit -c 4 --seed 2 --exclude-sets golden
agentsdoc release tick            # shadow replay -> "ROLLED BACK automatically -- shadow replay: ..."
agentsdoc release status --all

# optional second take: live traffic alone (no shadow), started at 25%
agentsdoc release policy --set shadow_tasks=0
agentsdoc release start --from-config /tmp/agentsdoc-video/bad --agent fixit --percent 25
agentsdoc traffic run -n 40 -a fixit -c 4 --seed 3 --exclude-sets golden && agentsdoc release tick
agentsdoc traffic run -n 40 -a fixit -c 4 --seed 4 --exclude-sets golden && agentsdoc release tick
agentsdoc release policy --set shadow_tasks=30
```

`agentsdoc release policy --set` records your identity (git `user.name`), and a system identity is refused. The
Grafana panel "Failure rate: canary vs baseline" reads the database the `agentsdoc-postgres` data source points
at, which is the `agentsdoc` database. To show the panel on camera, run the same commands with
`AGENTSDOC_DB_URL=postgresql+psycopg://agentsdoc:agentsdoc@localhost:5432/agentsdoc` once the daily-budget fix to
`guardrails.yaml` has landed. With `AGENTSDOC_BACKEND=ollama` the commands are the same, but a real model may
not get worse without the "run the tests" sentence, so the rollback is not guaranteed. Record with sim and
label it as sim.

---

# Full run log



## 0. Some normal traffic first (the shadow replay draws on recent real/traffic tasks)

```
$ agentsdoc traffic run -n 40 -a fixit -c 8 --seed 1 --exclude-sets golden        # 52s
synthetic traffic (source=traffic) [sim test-double model]: 40 runs in 52s, pass rate 98%, cost $0.0678, seed 1
  fixit        40 runs  failed 1  success 39
  latency p50 9795 ms, p95 12126 ms
```

The release policy (settings_kv `release:policy`, a protected table):

```
$ agentsdoc release policy        # 0s
steps                      [5, 25, 50, 100]
min_runs_per_step          20
min_live_runs_with_shadow  5
shadow_tasks               30
shadow_min_pairs           20
alpha                      0.05
min_runs_rollback          10
min_shadow_pairs_rollback  10
min_failure_effect         0.1
max_cost_increase          0.25
min_judge_runs             8
max_judge_drop             0.5
max_latency_increase       null
not_worse_margin           0.05
live_sources               ["real", "traffic", "replay"]
```

## 1. A fault, caught and turned into a gated, approved prompt fix (Phase 3, abbreviated)

```
$ agentsdoc chaos start truncate_output --target fixit:run_tests --minutes 60        # 0s
started truncate_output on fixit:run_tests for 60 min: f66896e88c964a6abbbe3dd934bac1f2
```

```
$ agentsdoc traffic run -n 24 -a fixit -c 8 --seed 11 --exclude-sets golden        # 32s
synthetic traffic (source=traffic) [sim test-double model]: 24 runs in 32s, pass rate 50%, cost $0.0288, seed 11
  fixit        24 runs  failed 12  success 12
  latency p50 10841 ms, p95 12258 ms
```

```
$ agentsdoc chaos stop        # 0s
stopped 1 fault(s)
```

```
$ agentsdoc detect        # 0s
scanned 64 finished run(s); flagged 14 (bad_answer 13, spike 1); incidents opened 3, updated 0; chaos events caught 1
  0eab85b8  bad_answer runs    1  failed check tests_pass (task cluster 000)
  50e4eb3b  spike      runs    1  cost spike on bugfix (> 3x rolling median)
  597998bf  bad_answer runs   12  false success after truncated run_tests output
```

```
$ agentsdoc learn 597998bf --max-cases 3        # 12s
  case_6e0b4181659f4075  quarantined  reproduced 3/3
  case_3717fa0502db464d  quarantined variant of case_6e0b4181659f4075
  case_f4c6b4a30fb74633  quarantined  reproduced 3/3
  case_3f899ef93c604e2e  quarantined variant of case_f4c6b4a30fb74633
  case_0d9e3a52520a4ebf  quarantined  reproduced 2/3
  case_c6c040eacd1a40cc  quarantined variant of case_0d9e3a52520a4ebf
6 new quarantined case(s). Review, then: agentsdoc confirm <case> ...  [sim model: deterministic test double, not a real LLM]
```

```
$ agentsdoc confirm case_6e0b4181659f4075 case_f4c6b4a30fb74633 --seed 1        # 0s
  case_6e0b4181659f4075  -> holdout
  case_f4c6b4a30fb74633  -> regression
  case_3717fa0502db464d  -> holdout
  case_3f899ef93c604e2e  -> regression
```

```
$ agentsdoc investigate 597998bf        # 0s
investigator run b012dd7f: 3 proposal(s), 0 malformed and rejected  [sim model: deterministic test double, not a real LLM]
  05e03e9e  config    risk low    In 8 tool call(s) across 5 trace(s), run_tests returned test output with no pytest summary line (it was cut sh
  b7cbf570  code      risk medium In 8 tool call(s) across 5 trace(s), run_tests returned test output with no pytest summary line (it was cut sh
  e7b81302  prompt    risk low    In 8 tool call(s) across 5 trace(s), run_tests returned test output with no pytest summary line (it was cut sh
```

```
$ agentsdoc gate e7b81302 --concurrency 8 --golden-limit 10        # 138s
  .. static checks (paths, protected code, literal strings from eval inputs)
  .. baseline: 14 cases x 3 repeats on version 6ef30f4f04d9
  .. baseline re-run with the same seeds (measures the noise margin of a paired comparison)
  .. candidate (prompt): 14 cases x 3 repeats
gate verdict: PASS  [sim model: deterministic test double, not a real LLM]
  incident cases: symptom-free 17% -> 100% (need >= 67%), pass 17% -> 17%  (6 runs)
  golden      pass 90.0% -> 90.0%  (margin 2.0 pp, 10 cases)  no_change
  regression  pass 16.7% -> 16.7%  (margin 2.0 pp, 2 cases)  no_change
  holdout     pass 0.0% -> 0.0%  (margin 2.0 pp, 2 cases)  no_change
  cost/task   $0.00186 -> $0.00195 (+5.3%, limit 10%)
  latency     9909 ms -> 6955 ms (-29.8%, limit 10% and +500 ms)
  (sim model (deterministic test double))
  approval policy: needs a human (prompt changes need approval until a track record of 3 promoted prompt releases (now 0; diff 1 lines))
  approve with: agentsdoc approve e7b81302 --reason "..."
```

A human approves the prompt fix; approvals.start_release creates the canary at 5%:

```
$ agentsdoc approve e7b81302 --reason 'summary-line rule passed the gate (sim); start the canary'        # 0s
approved by Claude
release 6982fd7a started at canary 5%
```

## 2. The good fix: traffic + `agentsdoc release tick` until promoted

The first tick runs the shadow replay (the last 30 distinct tasks, both versions, same seed, dry-run). With >= 20 shadow pairs the controller needs 5 live canary runs per step instead of 20.

```
$ agentsdoc release status        # 0s
6982fd7a  fixit       5%  6ef30f4f04 -> 8c9c5f9a69  proposal e7b81302
    failure rate  canary -                      baseline -                      no test yet
    cost/task     canary $0.00000  baseline $0.00000  (-)   latency 0 vs 0 ms (-)
    judge         no judge scores on live runs
    shadow        no shadow replay yet
    this step     0 canary runs since the step started
    next action   wait: 0/20 canary runs at 5%
steps [5, 25, 50, 100]  min runs/step 20 (5 with >= 20 shadow pairs)  alpha 0.05  min effect 0.1  max cost +25%  [sim model: deterministic test double, not a real LLM]
```

```
$ agentsdoc traffic run -n 40 -a fixit -c 8 --seed 100 --exclude-sets golden        # 45s
synthetic traffic (source=traffic) [sim test-double model]: 40 runs in 44s, pass rate 100%, cost $0.0621, seed 100
  fixit        40 runs  success 40
  latency p50 8384 ms, p95 10017 ms
```

```
$ agentsdoc release tick 6982fd7a -c 8        # 63s
  shadow replay: 30 paired task(s) replayed on both versions (dry-run) [sim model]: baseline failed 0, canary failed 0; only-canary failures 0, only-baseline failures 0 (McNemar one-sided p=1.000); cost $0.00164 vs $0.00155 per task
release 6982fd7a (fixit) at 5%: waiting -- 3/5 canary runs at 5% (reduced with 30 shadow pairs)  [sim model]
```

`agentsdoc release status` after the first tick (canary vs baseline with 95% Wilson intervals, the shadow pairs, and the next action):

```
$ agentsdoc release status        # 0s
6982fd7a  fixit       5%  6ef30f4f04 -> 8c9c5f9a69  proposal e7b81302
    failure rate  canary 0% [0-56] n=3          baseline 0% [0-9] n=37          one-sided fisher p=1.000
    cost/task     canary $0.00160  baseline $0.00155  (+4%)   latency 8566 vs 8541 ms (+0%)
    judge         no judge scores on live runs
    shadow        30 pairs: canary failed 0, baseline 0; only-canary 0 / only-baseline 0 (McNemar p=1.000)
    this step     3 canary runs since the step started
    next action   wait: 3/5 canary runs at 5% (reduced with 30 shadow pairs)
steps [5, 25, 50, 100]  min runs/step 20 (5 with >= 20 shadow pairs)  alpha 0.05  min effect 0.1  max cost +25%  [sim model: deterministic test double, not a real LLM]
```

```
$ agentsdoc traffic run -n 40 -a fixit -c 8 --seed 101 --exclude-sets golden        # 45s
synthetic traffic (source=traffic) [sim test-double model]: 40 runs in 45s, pass rate 100%, cost $0.0632, seed 101
  fixit        40 runs  success 40
  latency p50 8866 ms, p95 10457 ms
```

```
$ agentsdoc release tick 6982fd7a -c 8        # 0s
release 6982fd7a (fixit) at 5%: stepped up to 25% -- 5/5 canary runs at 5% (reduced with 30 shadow pairs); canary not worse (failure 0% vs 0%, cost $0.00172 vs $0.00156)  [sim model]
```

```
$ agentsdoc traffic run -n 40 -a fixit -c 8 --seed 102 --exclude-sets golden        # 39s
synthetic traffic (source=traffic) [sim test-double model]: 40 runs in 39s, pass rate 100%, cost $0.0649, seed 102
  fixit        40 runs  success 40
  latency p50 7849 ms, p95 9625 ms
```

```
$ agentsdoc release tick 6982fd7a -c 8        # 0s
release 6982fd7a (fixit) at 25%: stepped up to 50% -- 8/5 canary runs at 25% (reduced with 30 shadow pairs); canary not worse (failure 0% vs 0%, cost $0.00175 vs $0.00156)  [sim model]
```

```
$ agentsdoc traffic run -n 40 -a fixit -c 8 --seed 103 --exclude-sets golden        # 43s
synthetic traffic (source=traffic) [sim test-double model]: 40 runs in 43s, pass rate 100%, cost $0.0648, seed 103
  fixit        40 runs  success 40
  latency p50 8441 ms, p95 9955 ms
```

```
$ agentsdoc release tick 6982fd7a -c 8        # 0s
release 6982fd7a (fixit) at 50%: stepped up to 100% -- 23/5 canary runs at 50% (reduced with 30 shadow pairs); canary not worse (failure 0% vs 0%, cost $0.00169 vs $0.00157)  [sim model]
```

```
$ agentsdoc traffic run -n 40 -a fixit -c 8 --seed 104 --exclude-sets golden        # 41s
synthetic traffic (source=traffic) [sim test-double model]: 40 runs in 41s, pass rate 100%, cost $0.0695, seed 104
  fixit        40 runs  success 40
  latency p50 8183 ms, p95 9176 ms
```

```
$ agentsdoc release tick 6982fd7a -c 8        # 0s
release 6982fd7a (fixit) at 100%: PROMOTED (candidate is now live) -- passed the last step (100%): canary failure rate 0% (n=76) vs baseline 0% (n=124); shadow 0/30 vs 0/30; cost $0.00172 vs $0.00157  [sim model]
```

```
$ agentsdoc release status --all        # 0s
no active releases

finished releases:
6982fd7a  fixit     promoted    2026-12-14 12:02:26  promoted: passed the last step (100%): canary failure rate 0% (n=76) vs baseline 0% (n=124); shadow 0/30 vs 0/30; cost $0.00172 vs $0.00157
steps [5, 25, 50, 100]  min runs/step 20 (5 with >= 20 shadow pairs)  alpha 0.05  min effect 0.1  max cost +25%  [sim model: deterministic test double, not a real LLM]
```

The linked chain now ends in a promoted release, and the incident is fixed:

```
$ agentsdoc chain 597998bf        # 0s
chaos event f66896e8  truncate_output on fixit:run_tests  started 2026-12-14 11:54:48  caught=True by incident 597998bf at 2026-12-14 11:55:19
  -> 12 failing runs on 11 different tasks (failed 12; sources traffic)
  -> incident 597998bf  [bad_answer] "false success after truncated run_tests output"  status fixed  runs 12  fingerprint 69be2fee46d3
  -> case case_6e0b4181659f4075  set holdout    status active      from run 10305c6d  reproduced 3/3
  -> case case_3717fa0502db464d  set holdout    status active      from run 10305c6d  variant of case_6e0b4181659f4075
  -> case case_f4c6b4a30fb74633  set regression status active      from run b15c22dd  reproduced 3/3
  -> case case_3f899ef93c604e2e  set regression status active      from run b15c22dd  variant of case_f4c6b4a30fb74633
  -> case case_0d9e3a52520a4ebf  set regression status quarantined from run 3cdc436a  reproduced 2/3
  -> case case_c6c040eacd1a40cc  set regression status quarantined from run 3cdc436a  variant of case_0d9e3a52520a4ebf
  -> investigator run b012dd7f  status success  cost $0.01000
  -> proposal 05e03e9e  config    risk low    status proposed    gate NONE  
       cause: In 8 tool call(s) across 5 trace(s), run_tests returned test output with no pytest summary line (it was cut short), and 5 run(s) then claimed fixed=tr
  -> proposal b7cbf570  code      risk medium status proposed    gate NONE  
       cause: In 8 tool call(s) across 5 trace(s), run_tests returned test output with no pytest summary line (it was cut short), and 5 run(s) then claimed fixed=tr
  -> proposal e7b81302  prompt    risk low    status released    gate PASS  symptom-free 100%  holdout 0%->0%  cost +5%  [sim model (deterministic test double)]
       cause: In 8 tool call(s) across 5 trace(s), run_tests returned test output with no pytest summary line (it was cut short), and 5 run(s) then claimed fixed=tr
       -> approve by Claude at 2026-12-14 11:57:50: summary-line rule passed the gate (sim); start the canary
       -> release 6982fd7a  canary 100%  status promoted  6ef30f4f04d9 -> 8c9c5f9a69a5
```

## 3. A bad change, rolled back automatically (default policy: shadow replay on)

`bad-config` is a copy of the live config whose Fixit prompt has no instruction to run the tests (every line containing "run the tests" removed). Without it the sim agent often claims a fix without verifying it.

```
$ agentsdoc release start --from-config /tmp/agentsdoc-p4-demo-bojpfwpb/bad-config --agent fixit        # 0s
release 0fb23646 started: fixit 8c9c5f9a69a5 -> ec916d06cc01 at canary 5%
```

```
$ agentsdoc traffic run -n 40 -a fixit -c 8 --seed 200 --exclude-sets golden        # 43s
synthetic traffic (source=traffic) [sim test-double model]: 40 runs in 43s, pass rate 95%, cost $0.0745, seed 200
  fixit        40 runs  failed 2  success 38
  latency p50 7884 ms, p95 16929 ms
```

```
$ agentsdoc release tick 0fb23646 -c 8        # 52s
  shadow replay: 30 paired task(s) replayed on both versions (dry-run) [sim model]: baseline failed 1, canary failed 12; only-canary failures 11, only-baseline failures 0 (McNemar one-sided p=0.000); cost $0.00151 vs $0.00189 per task
release 0fb23646 (fixit) at 5%: ROLLED BACK automatically -- shadow replay: canary failed 12/30 tasks vs baseline 1/30 (11 tasks fail only on the canary, 0 only on the baseline; McNemar p=4.9e-04) at 5%  [sim model]
```

```
$ agentsdoc release status --all        # 0s
no active releases

finished releases:
0fb23646  fixit     rolled_back 2026-12-14 12:04:01  automatic rollback: shadow replay: canary failed 12/30 tasks vs baseline 1/30 (11 tasks fail only on the canary, 0 only on the baseline; McNemar p=4.9e-04) at 5%
6982fd7a  fixit     promoted    2026-12-14 12:02:26  promoted: passed the last step (100%): canary failure rate 0% (n=76) vs baseline 0% (n=124); shadow 0/30 vs 0/30; cost $0.00172 vs $0.00157
steps [5, 25, 50, 100]  min runs/step 20 (5 with >= 20 shadow pairs)  alpha 0.05  min effect 0.1  max cost +25%  [sim model: deterministic test double, not a real LLM]
```

## 4. The same bad change with shadow replay off: live canary traffic alone triggers the rollback

Started at 25% by hand so a 40-run batch gives the canary enough runs (at 5% it would take a few hundred runs; that is why shadow replay exists).

```
$ agentsdoc release policy --set shadow_tasks=0        # 0s
steps                      [5, 25, 50, 100]
min_runs_per_step          20
min_live_runs_with_shadow  5
shadow_tasks               0
shadow_min_pairs           20
alpha                      0.05
min_runs_rollback          10
min_shadow_pairs_rollback  10
min_failure_effect         0.1
max_cost_increase          0.25
min_judge_runs             8
max_judge_drop             0.5
max_latency_increase       null
not_worse_margin           0.05
live_sources               ["real", "traffic", "replay"]
```

```
$ agentsdoc release start --from-config /tmp/agentsdoc-p4-demo-bojpfwpb/bad-config --agent fixit --percent 25        # 0s
release fd600f27 started: fixit 8c9c5f9a69a5 -> ec916d06cc01 at canary 25%
```

```
$ agentsdoc traffic run -n 40 -a fixit -c 8 --seed 300 --exclude-sets golden        # 50s
synthetic traffic (source=traffic) [sim test-double model]: 40 runs in 50s, pass rate 85%, cost $0.0848, seed 300
  fixit        40 runs  failed 6  success 34
  latency p50 9065 ms, p95 17367 ms
```

```
$ agentsdoc release tick fd600f27 -c 8        # 0s
release fd600f27 (fixit) at 25%: waiting -- 9/20 canary runs at 25%  [sim model]
```

```
$ agentsdoc traffic run -n 40 -a fixit -c 8 --seed 301 --exclude-sets golden        # 37s
synthetic traffic (source=traffic) [sim test-double model]: 40 runs in 37s, pass rate 95%, cost $0.0748, seed 301
  fixit        40 runs  failed 2  success 38
  latency p50 6634 ms, p95 9622 ms
```

```
$ agentsdoc release tick fd600f27 -c 8        # 0s
release fd600f27 (fixit) at 25%: ROLLED BACK automatically -- canary failure rate 37% vs baseline 2% (fisher p=1.1e-04, n=19 vs 61) at 25%  [sim model]
```

```
$ agentsdoc release policy --set shadow_tasks=30        # 0s
steps                      [5, 25, 50, 100]
min_runs_per_step          20
min_live_runs_with_shadow  5
shadow_tasks               30
shadow_min_pairs           20
alpha                      0.05
min_runs_rollback          10
min_shadow_pairs_rollback  10
min_failure_effect         0.1
max_cost_increase          0.25
min_judge_runs             8
max_judge_drop             0.5
max_latency_increase       null
not_worse_margin           0.05
live_sources               ["real", "traffic", "replay"]
```

## 5. All releases

```
$ agentsdoc release status --all        # 0s
no active releases

finished releases:
fd600f27  fixit     rolled_back 2026-12-14 12:05:28  automatic rollback: canary failure rate 37% vs baseline 2% (fisher p=1.1e-04, n=19 vs 61) at 25%
0fb23646  fixit     rolled_back 2026-12-14 12:04:01  automatic rollback: shadow replay: canary failed 12/30 tasks vs baseline 1/30 (11 tasks fail only on the canary, 0 only on the baseline; McNemar p=4.9e-04) at 5%
6982fd7a  fixit     promoted    2026-12-14 12:02:26  promoted: passed the last step (100%): canary failure rate 0% (n=76) vs baseline 0% (n=124); shadow 0/30 vs 0/30; cost $0.00172 vs $0.00157
steps [5, 25, 50, 100]  min runs/step 20 (5 with >= 20 shadow pairs)  alpha 0.05  min effect 0.1  max cost +25%  [sim model: deterministic test double, not a real LLM]
```


Total wall time: 692s.
