# Running Agent's Doc on a MacBook Air (M5, 16 GB) with real models

This is the setup the real numbers come from. Everything in `docs/results/` so far was measured with the `sim`
test double in a Linux sandbox; this page gets you from a clean Mac to real-model runs, a nightly history of
traffic and faults, and the first real-model re-measurements.

On 16 GB, **memory is the limit, not speed**: macOS, the browser and the editor take 5-6 GB, the Docker services
2-3 GB, and one small local model 2.5-3.5 GB. So the small model runs locally, big-model work goes to free
hosted APIs when you add keys (optional), and an 8B local model is the fallback, not the default.

## 1. Install the tools

```bash
# Homebrew (https://brew.sh) if you don't have it, then:
brew install python@3.12 git
brew install ollama              # or download the app from https://ollama.com/download
brew install --cask docker       # Docker Desktop
```

No Homebrew? `uv` (https://docs.astral.sh/uv/) needs no admin password and brings its own Python 3.12:
`uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[durable,oss,dev]"`. The Ollama app
and Docker Desktop install from their websites. Docker Desktop asks for your Mac password and its terms on
first start, so do that step yourself.

**Run Ollama natively, never in Docker.** Docker on macOS cannot use the Apple GPU, so a model inside a
container runs on the CPU only and is several times slower. Start it with the Ollama app, or
`brew services start ollama`, or `ollama serve` in a terminal.

## 2. Pull the models in `config/models.yaml`

The aliases in `config/models.yaml` name these local models (each chain ends in a local model):

| alias | chain (first reachable wins) | local model to pull | size at 4-bit (about) |
|---|---|---|---|
| `small` (router's cheap tier) | `ollama/qwen3:4b` | `qwen3:4b` | 2.5 GB |
| `big` | Groq gpt-oss-120b -> Cerebras gpt-oss-120b -> `ollama/qwen3:8b` | `qwen3:8b` (fallback) | 5.2 GB |
| `judge` | Gemini 2.5 Flash -> `ollama/gemma3:4b` | `gemma3:4b` (a different family from the agents) | 3.3 GB |
| `investigator` | Groq -> Cerebras -> `ollama/qwen3:8b` | `qwen3:8b` | (same as big) |

```bash
ollama pull qwen3:4b
ollama pull qwen3:8b
ollama pull gemma3:4b
```

`agentsdoc up` and `agentsdoc doctor` read `config/models.yaml` and list any local model that is still missing, so if
the file changes, trust them over this table. Ollama keeps only the models in use in memory and unloads idle
ones after 5 minutes; to keep the 8B fallback from sitting next to the 4B model, set
`OLLAMA_MAX_LOADED_MODELS=1` (in the app's environment, or before `ollama serve`).

**No silent simulation.** The `sim/*` entries at the end of each chain are the test double for CI and tests. They
are used only with `AGENTSDOC_BACKEND=sim`. With `ollama` or `local` they are dropped: if no real model in a chain
answers, the gateway returns HTTP 503 with the reason (Ollama not running, `ollama pull <model>`, missing key).
`agentsdoc doctor` shows the same thing per alias in its "real models" line.

### Context length (set this before the first run)

Ollama's default context window is a few thousand tokens. Agent conversations (a system prompt, tool schemas,
file contents and test output) go past that within a few turns, and Ollama then **drops the start of the
conversation without any error**. Its OpenAI-compatible endpoint, which the gateway uses, ignores a per-request
`num_ctx`, so set the context length on the server, to at least 16384:

```bash
launchctl setenv OLLAMA_CONTEXT_LENGTH 16384    # Ollama app; then quit and reopen the app
# or, when you run it in a terminal:
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

**The Ollama app has its own "Context length" setting (Settings), and it overrides `OLLAMA_CONTEXT_LENGTH`.**
On the first real run here it was set to 256k: `ollama ps` showed `qwen3:4b` at 43 GB, 75% on the CPU, and the
gateway timed out. Set the slider to 16k, or quit the app and run the server yourself:

```bash
OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

With 16384 `ollama ps` shows `qwen3:4b` at about 5 GB, 100% GPU.

`agentsdoc doctor` reads the context length of each loaded model from Ollama (`ollama ps` shows it too) and warns
when it is below 16384, or above 65536 (memory). A longer context costs memory (the KV cache grows with it); 16384 keeps `qwen3:4b`
around 3.5 GB.

### Qwen3 thinking

Qwen3 "thinks" before it answers by default: slower on a laptop, and the `<think>...</think>` text gets in the way
of tool calls and answers. For the model-name prefixes in `providers.ollama.no_think_models` (default `qwen3`),
the gateway sends `"think": false` and adds Qwen3's soft switch `/no_think` to the system message. Agents, the
judge and the investigator also strip any `<think>` block that still comes back (`agentsdoc/llm/text.py`), so
it never enters the history or the graded answer. Remove `qwen3` from that list to let it think.

### Model swapping on 16 GB

With no API key set, `big` and `investigator` fall back to `qwen3:8b` (about 5-6 GB) and the judge to
`gemma3:4b`. Together with `qwen3:4b` that is more than 16 GB can hold, so Ollama swaps models in and out, and
each swap costs several seconds. Two ways to keep it light:

- `OLLAMA_MAX_LOADED_MODELS=1`: only one model in memory at a time (slower when tiers alternate, never out of memory).
- One local model for everything except the judge: in `config/models.yaml` replace `ollama/qwen3:8b` with
  `ollama/qwen3:4b` in the `big` and `investigator` chains. The router's small/big split then only matters for
  hosted models, so say so next to any routing numbers you publish. Keep the judge on a different family
  (`gemma3:4b`).

## 3. Docker Desktop: cap its memory

Docker Desktop -> Settings -> Resources -> Memory: **3 GB** (4 GB at most), CPUs 4, swap 1 GB. (A fresh install
starts at 8 GB.) The first `agentsdoc up` downloads about 1 GB of images and prints nothing while it does; on a
home connection that took about 15 minutes. The compose
file gives every service a `mem_limit` that adds up to about 2.4 GB (Postgres 512 MB, Tempo 768 MB, Prometheus
512 MB, Grafana 512 MB, Collector 192 MB), so 3 GB leaves room for the VM itself and the services can never
starve the model.

## 4. Python environment and settings

```bash
git clone https://github.com/Prithvi100x/Agent-s-Doc.git agents-doc && cd agents-doc
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[durable,oss,dev]"     # durable = DBOS crash-resume, oss = OpenAI Agents SDK example
cp .env.example .env                    # defaults: Postgres from compose, gateway on :8787, AGENTSDOC_BACKEND=ollama
```

`.env` is git-ignored. Leave `AGENTSDOC_BACKEND=ollama` (the full chains: local models plus any free APIs whose key
is set) or use `AGENTSDOC_BACKEND=local` to never call a hosted API. Values already exported in your shell override
`.env`.

## 5. Start the stack and the gateway

```bash
agentsdoc up                  # Postgres, OTel Collector, Tempo, Prometheus, Grafana; creates the tables; checks Ollama
agentsdoc gateway             # in a second terminal, or the launchd job deploy/schedule/com.agentsdoc.gateway.plist; listens on 127.0.0.1:8787
agentsdoc db-roles            # creates the restricted investigator role and prints its URL
agentsdoc doctor              # every check should be OK; WARN on API keys is fine
```

Put the URL `agentsdoc db-roles` prints into `.env` as `AGENTSDOC_INVESTIGATOR_DB_URL`. Only then does the
investigator run under the restricted Postgres role that cannot write evals, gate thresholds or approval rules;
without it the investigator runs with the owner database role and `agentsdoc doctor` warns.

Grafana: <http://localhost:3000> (admin/admin, dashboard *Agent's Doc overview*). All ports bind to 127.0.0.1 only.
If several agents run at once, `uvicorn agentsdoc.gateway.app:app --port 8787 --workers 2` is a reasonable
alternative to `agentsdoc gateway` (see `docs/results/loadtest.md`).

## 6. First Fixit run, and the trace

```bash
python -m examples.fixit.agent bank-002          # one task: read, edit, run tests, finish
agentsdoc runs -n 5                                   # status, cost, steps, trace id
python deploy/smoke_trace.py                     # checks SDK -> gateway -> Collector -> Tempo end to end
```

Open the dashboard, click the run's `trace_id`, and you see the `invoke_agent` span with its `chat` and
`execute_tool` children, tokens and `agentsdoc.cost.usd`. A first run on a 4B model takes tens of seconds; that is
normal. Then the Helpdesk and Ledger agents:

```bash
agentsdoc eval --agent fixit --set smoke --repeats 1      # 20 cases, a first look
agentsdoc eval --agent helpdesk --set golden --repeats 1
agentsdoc eval --agent oss --set golden --repeats 1       # Ledger, the OpenAI Agents SDK agent
```

## 7. Nightly traffic and chaos (start this early and never stop)

The weekly charts need a long history, so give the demo agents work every night and inject faults on a
schedule. Details: [deploy/schedule/README.md](../deploy/schedule/README.md).

```bash
mkdir -p logs
sed "s|__AGENTSDOC_HOME__|$PWD|g" deploy/schedule/com.agentsdoc.traffic.plist > ~/Library/LaunchAgents/com.agentsdoc.traffic.plist
launchctl load ~/Library/LaunchAgents/com.agentsdoc.traffic.plist     # 02:00: 12 tasks every 10 min for 5 h
```

Chaos: one seeded-random fault from `taskbank/chaos-plan.yaml` per slot, logged in `chaos_events` (the answer
key for the catch rate). With cron (`crontab -e`), next to the traffic job:

```cron
AGENTSDOC_HOME=/Users/you/agents-doc      # the repo checkout; cron does not read your shell profile
10 2 * * * cd "$AGENTSDOC_HOME" && .venv/bin/agentsdoc chaos schedule --plan taskbank/chaos-plan.yaml >> logs/chaos.log 2>&1
10 4 * * * cd "$AGENTSDOC_HOME" && .venv/bin/agentsdoc chaos schedule --plan taskbank/chaos-plan.yaml --seed-offset 1 >> logs/chaos.log 2>&1
```

(or copy the traffic plist and change its program arguments). Then run the loop during the day, or as another
scheduled job:

```bash
agentsdoc loop --interval 900          # detect -> learn -> investigate -> gate; waits for you to confirm/approve
agentsdoc chaos report                 # catch rate, time to catch, fixed
```

A sleeping MacBook runs no jobs: keep it on power with sleep disabled overnight, or
`sudo pmset repeat wakeorpoweron MTWRFSU 01:55:00`. Every traffic run is tagged `source=traffic`, and charts
label it as generated traffic.

## 8. Overnight full eval

Run long suites overnight, plugged in. A full golden pass is 50 Fixit cases x 3 repeats (150 runs), plus
Helpdesk and Ledger:

```bash
caffeinate -i sh -c '
  agentsdoc eval --agent fixit --set golden --repeats 3 --json logs/eval-fixit.json &&
  agentsdoc eval --agent helpdesk --set golden --repeats 3 --json logs/eval-helpdesk.json &&
  agentsdoc eval --agent oss --set golden --repeats 3 --json logs/eval-oss.json
' >> logs/eval.log 2>&1
```

Keep `--concurrency` at 2-4: the model is the bottleneck, and more parallel calls only queue inside Ollama.

## 9. Optional free API keys

Never required: every chain ends in a local model and the platform must work with none of them. They make
the big tier, the investigator and the judge faster and better. Put keys in `.env`.

| key | provider | used for | free tier (as reported Sep 2026 - **limits change; check the provider's page**) |
|---|---|---|---|
| `GROQ_API_KEY` | [Groq](https://console.groq.com) | `big` tier and the investigator (gpt-oss-120b) | about 30 requests/min, 1,000/day |
| `CEREBRAS_API_KEY` | [Cerebras](https://cloud.cerebras.ai) | `big` / investigator fallback, batch eval runs | about 30 requests/min, about 1M tokens/day |
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com) | `judge` (a different model family from the agents) | 5-15 requests/min, 20-1,500/day by model; prompts may be used for training outside the EU/UK |
| `GITHUB_MODELS_TOKEN` | GitHub Models | optional CI judge | 15 requests/min, 150-1,000/day |
| `OPENROUTER_API_KEY` | OpenRouter free models | occasional cross-checks | 20 requests/min, 50/day |

Model names on free tiers change often; `agentsdoc doctor` shows which providers are configured and reachable. A
full overnight eval can exceed a daily cap; when a provider refuses, the gateway falls through to the next
entry in the chain (ending at the local model), so results stay valid but slower. Note which provider served
each result (`llm_calls.model`) before quoting numbers.

## 10. Heat and power

The Air has no fan. Under a long eval it warms up and throttles, so throughput falls and latency rises after
the first several minutes. Run long evals and the load test **overnight, plugged in**, keep the CI smoke suite
small, and do not compare latency numbers from a cool machine with numbers from a hot one (the gate's latency
check is wall-clock and load-sensitive; see `docs/failure-report.md`).

## 11. Memory budget (estimates, not measurements)

| what | memory |
|---|---|
| macOS, browser, editor | 5-6 GB |
| Docker services (compose `mem_limit` total 2.4 GB; Docker Desktop cap 3 GB) | 2-3 GB |
| `qwen3:4b` in Ollama (small tier) | 2.5-3.5 GB |
| Agent's Doc gateway + one agent process (Python) | 0.3-0.5 GB |
| free headroom | 3-5 GB |
| *only when no API key is set:* `qwen3:8b` fallback (big/investigator) | about 5-6 GB: close the browser and other apps, or let Ollama swap models (`OLLAMA_MAX_LOADED_MODELS=1`) |

Check the real numbers in Activity Monitor (Memory tab, "Memory Pressure" should stay green) and
`docker stats`, and replace this table with them.

Storage: models plus traces need roughly 30-60 GB. Prometheus keeps 30 days (`--storage.tsdb.retention.time=30d`);
check Tempo's retention in `deploy/tempo.yaml`.

## 12. First real-model checklist

The sim numbers **will** differ from real ones; that is the point of running here. The first time real models
answer, verify each item and write down what you find (a new file in `docs/results/`, never over a sim report):

- [ ] `agentsdoc doctor` is all OK (WARN only for API keys you chose not to set).
- [ ] `python deploy/smoke_trace.py` passes: one trace in Tempo holds the SDK and gateway spans.
- [ ] Fixit, Helpdesk and Ledger each complete a task. Real models break tool-call JSON, skip tool calls and
      time out; look at a few failed runs in Tempo before tuning anything.
- [ ] Measure the noise margin on real models (it will be larger than the sim's 3.3 pp), and commit it so CI
      on the Mac or a self-hosted runner uses it:
      `agentsdoc eval-noise --agent fixit --set smoke --runs 4 --repeats 3 --out evals/noise/fixit-smoke.json`.
- [ ] Re-run the router comparison: `agentsdoc eval-routing --agent fixit --set golden --repeats 3`. Router v1's rules
      were tuned to the sim (which decides the root cause at turn 2); expect to retune them.
- [ ] Retrain router v2 on real data: `agentsdoc router train -a fixit -a helpdesk -a oss`, then `agentsdoc router show`.
      Do not `agentsdoc router apply` until it beats v1 on the held-out set (see `docs/results/routing-v2.md` for why
      it is not switched on yet).
- [ ] Hand-label 50 outputs and measure judge agreement:
      `agentsdoc judge label --agent fixit -n 50 --source eval`, then `agentsdoc judge agreement --agent fixit`.
      Treat Cohen's kappa below 0.6 as "fix the rubric first" (the sim judge scored 0.09).
- [ ] Re-run the red-team set: `agentsdoc redteam run --agent helpdesk --repeats 3` and `agentsdoc redteam fp`. How often a
      real model obeys an injection is the number that matters, and the sim cannot give it.
- [ ] Check the gate's cost and latency limits against real variance: run `agentsdoc gate` on one proposal twice and
      compare `scores.cost`/latency between the runs.
- [ ] Re-run the crash-resume demo against the compose Postgres (`docs/results/crash-resume.md`) and the
      rollback demo (`docs/results/phase4-rollback.md`); record both on video for the demo.
- [ ] Load test the real path: `agentsdoc gateway` with Ollama, then
      `python -m loadtest.loadgen ramp --url http://127.0.0.1:8787 --levels 1,2,4,8`.
- [ ] Note the memory you actually see (Activity Monitor, `docker stats`) and replace the estimates above.
- [ ] After a week of nightly traffic and chaos: `agentsdoc chaos report` (catch rate), `agentsdoc status`, and the first
      weekly chart. Label every chart "synthetic traffic".
