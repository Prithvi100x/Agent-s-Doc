# Quick-start check: a stranger follows the README to a first trace

Phase 2 gate item: *"A stranger can follow the quick start to a first trace."* Done on 2026-12-14 in the Linux
sandbox (x86_64, Docker 29.9, Python 3.13 as `python3`), from a fresh clone, following the README's quick-start
block literally. There is no Ollama here, so the README's own "no Ollama yet" line switched the backend to the
`sim` test double: **every model answer below is sim**.

Because the docs being checked were not committed yet, each clone was the committed repo plus the uncommitted
working-tree files copied on top (README, docs, workflows). Docker images were already in the local cache, so
image pulls (a few hundred MB on a first run) are not in the times below.

## Pass 1: by hand, as a stranger

| step | command | result | fixed in the README |
|---|---|---|---|
| clone | `git clone <repo> /tmp/stranger && cd /tmp/stranger` | ok | |
| install | `python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[durable,oss,dev]"` | ok, 10 s (wheels cached) | |
| settings | `cp .env.example .env`, then the README's first draft: `echo "AGENTSDOC_BACKEND=sim" >> .env` | **stuck**: still `backend=ollama`. `.env` is read with "first value wins" (`os.environ.setdefault`), and `.env.example` already sets `AGENTSDOC_BACKEND=ollama` on line 17, so an appended line is ignored | yes: the README now edits the line in place, `sed -i.bak 's/^AGENTSDOC_BACKEND=.*/AGENTSDOC_BACKEND=sim/' .env` (works with GNU and BSD/macOS sed), and says that the first value wins and shell exports override `.env` |
| stack | `agentsdoc up` | ok in 6 s: 5 containers, Postgres healthy, tables created; WARN Ollama not reachable (expected) with the `ollama pull` lines | |
| | | the first run found rows from earlier sandbox work: the compose project name `agentsdoc` reuses the `agentsdoc_pgdata` volume. A real stranger starts with no volume, so I ran `agentsdoc down --volumes` and started again from empty volumes | no (not something a stranger hits) |
| gateway | `agentsdoc gateway > gateway.log 2>&1 &` | ok: listens on 127.0.0.1:8787 and the Docker bridge (so Prometheus can scrape it) | README now adds `sleep 3` so the next command does not race the gateway's start-up |
| first run | `python -m examples.fixit.agent bank-002` | `status success cost $0.00242 steps 5 [sim model]`, 4 checks PASS | |
| see it | `agentsdoc runs` | the run listed, `source real` | |
| trace | Tempo API `GET /api/traces/<runs.trace_id>` | **one trace, 24 spans**: `invoke_agent fixit`, 6 `execute_tool` (run_tests x2, read_file x2, replace_in_file, finish), 5 GenAI `chat` spans from the gateway (`chat small` x2, `chat big` x3) plus FastAPI spans | |
| Grafana | `GET /api/search`, `/api/datasources` | dashboard *Agent's Doc overview* provisioned; data sources Agent's Doc DB (Postgres), Prometheus, Tempo | |
| doctor | `agentsdoc doctor` | 7 OK, 3 WARN (sim backend, no Ollama, no API keys), 0 FAIL; Prometheus targets gateway/collector/tempo/prometheus all `up` | |
| eval | `agentsdoc eval --set smoke` | 20 cases x 3 repeats, 60 runs, 0 errors, 48 s; pass rate 100.0% [94-100%], $0.00159/task, labelled *sim model results* | |
| no Docker | `AGENTSDOC_DB_URL=sqlite:///.agentsdoc/agentsdoc.db AGENTSDOC_GATEWAY_URL=embedded AGENTSDOC_TRACING=0 python -m examples.fixit.agent bank-001`, `agentsdoc runs` | ok (SQLite file created, run listed) | README now names all three variables for the no-Docker path |

Other things a stranger would trip on, fixed:

* `gateway.log` and `.env.bak` showed up in `git status`: `.gitignore` now ignores `*.log`, `logs/` and `.env.bak`.
* `pyproject.toml` names `readme = "README.md"`, which did not exist (setuptools installed anyway, but the package's
  long description and the GitHub landing page were empty). The README now exists.

## Pass 2: the final README block, run as a script

The bash block under "Quick start" in the final README was extracted and run unchanged with `set -e`, except the
clone URL (local path). Result: **exit 0 in 60 s**: install, `.env` with `AGENTSDOC_BACKEND=sim`, `agentsdoc up`, gateway,
one Fixit run, `agentsdoc runs`, `agentsdoc eval --set smoke` (60 runs, 100.0% [94-100%], sim). The Fixit run this time
**failed** (`tests_pass: 6 failed, 1 passed`; honest claim `fixed=False`): with no `--seed`, the sim's choices vary
from run to run, as a real model's do. The README now says the first run may pass or fail. Its trace in Tempo:
24 spans (1 `invoke_agent`, 6 `execute_tool`, 5 `chat`). `agentsdoc status`: 61 runs (60 eval, 1 real).

## CI workflows, replayed locally

Each workflow's steps, run in a fresh clone (`/tmp/ci-sim`) with a fresh venv, exactly as the YAML does:

| check | before | after |
|---|---|---|
| `pip install -e ".[dev]"`, then `AGENTSDOC_BACKEND=sim AGENTSDOC_TRACING=0 python -m pytest -q` (Python 3.12, as `setup-python` installs) | **3 failures**: `tests/test_durable.py` imports DBOS, which is in the `durable` extra, not `dev` (`ModuleNotFoundError: No module named 'dbos'`). The `oss` tests were skipped for the same reason | both workflows now install `".[durable,oss,dev]"`: **all tests pass, 1 skipped**, 171 s; install 17 s with no cache |
| eval-gate step: base `config/` and noise file via `git fetch` + `git archive origin/<base>`, then the workflow's `agentsdoc eval ... --compare-config-dir ... --fail-on-regression --noise-file ...` | | exit 0 in 34 s: 100.0% -> 100.0%, verdict NO_CHANGE, margin 3.3 pp, job summary written |
| whole eval-gate job | | about 3 min 45 s, well inside `timeout-minutes: 10` (GitHub runners are similar: 4 CPUs) |
| Python 3.11 (the minimum in `pyproject.toml`) | | fresh clone and venv: **158 passed, 1 skipped** in 148 s |

Other workflow fixes:

* `ci.yml` ran on pushes to `main` only, but the repository's branch is `master`: it now runs on `[main, master]`.
  (Pull requests use `github.base_ref`, so the eval gate is unaffected. When publishing, either keep `master` or
  rename it to `main`; both work now.)
* `actions/setup-python` with `cache: pip` looks for a `requirements.txt` by default and this repo has none;
  both workflows now set `cache-dependency-path: pyproject.toml`.

Not checked here: the run on GitHub itself (needs a push), and `docker compose` image pulls on a slow network.

All containers and volumes were brought down afterwards (`agentsdoc down --volumes`).
