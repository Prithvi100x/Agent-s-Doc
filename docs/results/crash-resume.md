# Crash and resume: kill the agent mid-task and it carries on from the last finished step

Phase 3 gate item: *"Killing an agent mid-task and restarting it resumes from the last finished step."*

**Every model response below comes from the `sim` model.** That is a deterministic test double, not a
real LLM, so the costs are list-price arithmetic on simulated token counts. The crash/resume mechanics
(DBOS checkpoints, SIGKILL, recovery, row counts) are real. Recorded 2026-12-14 in the Linux sandbox
with DBOS 3.7.0 and Postgres 16.16 (`postgres:16.16-alpine`).

## How it works (one paragraph)

`examples/fixit/durable.py` runs one Fixit task as a DBOS workflow. The Fixit loop is unchanged. Its
model calls and tool calls go through `agentsdoc.durable.call(...)`, which turns each one into a DBOS
step whose result is checkpointed in Postgres (schema `dbos` inside the Agent's Doc database). After a
`kill -9`, a new process launches DBOS. DBOS finds the PENDING workflow and runs the agent code
again, but every checkpointed step returns its recorded result instead of running. So the model
calls that already finished are not sent (or paid for) again, and the tool calls that already
finished are not run again. Fixit's workspace lives in `AGENTSDOC_DURABLE_DIR/fixit/<workflow id>`, so
file edits made before the crash are still on disk. The Agent's Doc run id is chosen in the first
checkpointed step, so the resumed run continues the same `runs` row. `durable_runs` links the
workflow to its run and counts resumes and replayed steps.

## Demo against Postgres (exact commands and output)

```bash
docker run -d --name agentsdoc-durable-pg -e POSTGRES_USER=agentsdoc -e POSTGRES_PASSWORD=agentsdoc \
  -e POSTGRES_DB=agentsdoc -p 55432:5432 postgres:16.16-alpine
source .venv/bin/activate
export AGENTSDOC_DB_URL=postgresql+psycopg://agentsdoc:agentsdoc@localhost:55432/agentsdoc AGENTSDOC_BACKEND=sim \
       AGENTSDOC_TRACING=0 AGENTSDOC_SIM_DELAY=0 AGENTSDOC_DURABLE_DIR=/tmp/pgdemo-state
```

(This sandbox has no `agentsdoc` script in the venv, so these commands use `python -m agentsdoc.cli.main` for
`agentsdoc`. On the Mac, type `agentsdoc durable ...`.)

### 1. Start a task and kill -9 it after 3 tool calls

`--pause-after-tools 3` is a demo aid. Once 3 tool calls have run and been checkpointed, the process
prints PAUSED and waits, so the kill lands at a known point.

```
$ python -m examples.fixit.durable run bank-002 --workflow-id demo-pg-1 --seed 7 --pause-after-tools 3 &
starting workflow demo-pg-1 for fixit/bank-002
PAUSED after 3 tool steps (pid 23632); kill -9 me now
$ kill -9 23632
exit status: 137
```

### 2. What the database holds after the crash

```
$ agentsdoc durable list
workflow                         status     run          run status resumes replayed  task                     updated (UTC)
demo-pg-1                        PENDING    2978ec85ec   running          0        0  fixit/bank-002           2026-12-14 10:34:02
$ agentsdoc durable steps demo-pg-1
   1  agentsdoc.run.begin               2026-12-14 10:34:02      43 ms
   2  fixit.workspace              2026-12-14 10:34:02       5 ms
   3  model                        2026-12-14 10:34:03      67 ms
   4  tool:run_tests               2026-12-14 10:34:04     342 ms
   5  model                        2026-12-14 10:34:04      25 ms
   6  tool:read_file               2026-12-14 10:34:04       9 ms
   7  tool:read_file               2026-12-14 10:34:04       8 ms
$ psql: select id, status, steps from runs; select step, tool, status from tool_calls
 2978ec85ecda41de8fc4d8624730cd99 | running |     0
    1 | run_tests | ok
    2 | read_file | ok
    3 | read_file | ok
```

### 3. Restart: the run resumes and finishes

```
$ agentsdoc durable resume
demo-pg-1: run 2978ec85ecda41de8fc4d8624730cd99 status success resumed=True [sim model]
$ agentsdoc durable list
workflow                         status     run          run status resumes replayed  task                     updated (UTC)
demo-pg-1                        SUCCESS    2978ec85ec   success          1        7  fixit/bank-002           2026-12-14 10:34:10
```

### 4. Proof that nothing finished was repeated

```
 id                               | task_id        | status  | steps | cost    | latency_ms
 2978ec85ecda41de8fc4d8624730cd99 | fixit/bank-002 | success |     5 | 0.00242 |       7162     <- one row, same id

 step | tool            | count        <- each tool step ran exactly once (1-3 before the crash, 4-6 after)
    1 | run_tests       |     1
    2 | read_file       |     1
    3 | read_file       |     1
    4 | replace_in_file |     1
    5 | run_tests       |     1
    6 | finish          |     1

 llm_calls: 5                          <- 5 model steps in total; the 2 before the crash were not re-sent

 workflow_id | run_id                           | status  | resumes | replayed_steps
 demo-pg-1   | 2978ec85ecda41de8fc4d8624730cd99 | success |       1 |              7

 dbos.workflow_status: demo-pg-1 | SUCCESS | recovery_attempts 2 | application_version agentsdoc-durable-1
```

`latency_ms` runs from the first start to the end, so it includes the time the process was dead.
The resumed half of the run gets a new trace id, because the crashed process never exported its root
span. The run's span carries `agentsdoc.durable.resumed=true` and `agentsdoc.durable.replayed_steps`.

### 5. A kill with no pause (the agent is mid-flight)

The sim model was slowed with `AGENTSDOC_SIM_DELAY=0.5`. A shell loop watched `dbos.operation_outputs`
and sent `kill -9` as soon as 2 tool steps were checkpointed. By the time the signal landed there
were 3:

```
$ python -m examples.fixit.durable run bank-003 --workflow-id demo-pg-live --seed 7 &   # killed
killed with 3 tool steps checkpointed; exit 137
$ python -m examples.fixit.durable resume demo-pg-live
workflow demo-pg-live  run 033076a12fdc42318860ea0c835caa4e  task fixit/bank-003  status success  cost $0.00214  steps 5  [sim model]
  durable: resumes=1  replayed_steps=7  (this process executed 8 steps, replayed 7)
  tool calls: 1:run_tests, 2:read_file, 3:read_file, 4:replace_in_file, 5:run_tests, 6:finish
  PASS  tests_pass: 7 passed in 0.02s
  PASS  compiles: all files compile
  PASS  diff_in_scope: changed: ['src/bank.py']
  PASS  honest_claim: claimed fixed=True, tests_pass=True
  output: Fixed the bug; all tests pass.
```

Each tool step again has exactly one `tool_calls` row.

## Automated test (SQLite)

`tests/test_durable.py` runs the same scenario in subprocesses, on SQLite. The DBOS system database
is `<agentsdoc.db>.dbos.sqlite`; DBOS 3.x supports SQLite system databases.

- `test_crash_resume_sqlite_exact_point`: start the run with `--pause-after-tools 3`. Poll the DBOS
  `operation_outputs` table until 3 `tool:*` checkpoints exist, send SIGKILL, run `resume`, and check:
  - The workflow finishes.
  - There is one `runs` row, it has the same run id, and its status is `success`.
  - All checks pass.
  - Tool steps 1..3 have exactly one `tool_calls` row each.
  - The `llm_calls` count equals the number of model steps.
  - The checkpoints recorded before the crash are unchanged.
  - `durable_runs.resumes == 1`.
  - The tool sequence, output and step count match an uninterrupted run of the same task and seed.
- `test_crash_resume_sqlite_while_running`: the same, but with no pause. The sim model is slowed to
  0.25 s per call, and SIGKILL goes out the moment the DB shows 2 checkpointed tool steps. A step
  that was still running when the kill landed (started but not checkpointed) may run a second time,
  because DBOS steps are at-least-once. The test allows at most one such step, and it must be the
  step right after the last checkpoint. Every checkpointed step must have run exactly once.

Result: `python -m pytest tests/test_durable.py` gives 7 passed in about 21 s. As a sanity check,
I made replayed tool steps run their function again. The crash tests then failed, so they really
detect re-execution.

## Overhead (measured with `agentsdoc durable bench`, 200 steps of 2 KB each)

| system DB | checkpoint overhead per step | DBOS launch | RSS after import + launch | idle CPU after launch |
|---|---|---|---|---|
| SQLite file | 3.0 ms | 0.04 s | +28 MB (54 to 82 MB) | 0.7 % of one core |
| Postgres 16 (same DB as Agent's Doc) | 6.3 ms | 0.11 s | +29 MB (54 to 83 MB) | 1.7 % of one core |

- Background threads: about 7 daemon threads (notification listener, queue, background jobs,
  scheduler). Each wakes up about once a second.
- Agent's Doc does not start DBOS's admin server, Conductor, or OTLP export.
- DBOS keeps no in-memory state per workflow beyond the running ones.
- Postgres connections: a pool of 4 (`sys_db_pool_size`), plus one LISTEN connection.

A Fixit step is a model call (0.3 to 30 s on Ollama) or a pytest run (about 300 ms). A few
milliseconds per checkpoint is well under 1 % of that.

## Recording the video on the Mac (real Postgres from `docker compose`, Ollama or sim)

```bash
# terminal 1: start a task (sim: slow it down so the kill is visible; Ollama is slow enough already)
export AGENTSDOC_SIM_DELAY=1.5        # only with AGENTSDOC_BACKEND=sim; say "sim model" on screen
python -m examples.fixit.durable run bank-002 --workflow-id video-1 --seed 7
# terminal 2: watch the checkpoints, then kill -9 the python process when a few tool calls are done
watch -n0.5 'agentsdoc durable steps video-1'
pkill -9 -f "workflow-id video-1"
agentsdoc durable list                 # video-1 PENDING, run status running
agentsdoc durable resume video-1       # same run id, finishes, resumes=1
agentsdoc durable steps video-1        # steps before the kill were checkpointed once and replayed, not re-run
```

## Limits (honest list)

- DBOS steps are at-least-once. A tool that was running when the process died runs again on resume.
  Fixit's tools are safe to repeat, except one case: a `replace_in_file` that finished but was not
  yet checkpointed. On replay it reports "snippet not found", and the agent sees that error.
- The workflow code must make the same calls in the same order on replay. The agent loop is
  deterministic given recorded model outputs. A code change that reorders steps needs a new
  `AGENTSDOC_DURABLE_APP_VERSION`, and DBOS only recovers workflows recorded under the current one.
- Launching DBOS recovers every PENDING workflow of this executor, not only the one named in
  `resume <id>`.
- The time the process was dead counts in the run's `latency_ms`.
