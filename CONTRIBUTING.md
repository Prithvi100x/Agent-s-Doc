# Contributing to Agent's Doc

Thanks for looking. Issues, questions and pull requests are all welcome, including "I tried the quick start
and got stuck at step N" (that is a bug in the docs, and it is the most useful report there is).

## Set up

```bash
git clone https://github.com/Prithvi100x/Agent-s-Doc.git agents-doc && cd agents-doc
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[durable,oss,dev]"
python -m pytest              # SQLite, in-process gateway and the sim model: no Docker, no GPU, no keys
```

Python 3.11 or newer. CI runs Python 3.12 on `ubuntu-latest`.

## Before you open a pull request

* `python -m pytest` passes, and `ruff check .` is clean for the files you touched.
* New behaviour has a test in `tests/test_<area>.py`. Tests must be fast (a whole file well under a minute)
  and must not need Docker, Ollama or network access; the autouse fixture in `tests/conftest.py` gives each
  test a fresh SQLite database, the `sim` backend, the embedded gateway and a private copy of `config/`.
* If you change anything the agents read (prompts, `config/routing.yaml`, `config/guardrails.yaml`), the
  **eval gate** (`.github/workflows/eval-gate.yml`) compares your PR's config with the base branch on the
  Fixit smoke set and fails if the pass rate drops beyond the measured noise margin. You can run the same
  check locally:

  ```bash
  AGENTSDOC_BACKEND=sim AGENTSDOC_DB_URL=sqlite:////tmp/gate.db \
    agentsdoc eval --agent fixit --set smoke --config-dir config --compare-config-dir /path/to/base/config \
    --fail-on-regression
  ```

* Do not widen the noise margin in `evals/noise/` in the same PR as a config change: CI reads it from the base
  branch on purpose.

## Ground rules for the code

* **Never fake a result.** Anything measured with the `sim` test double must say "sim" where the number appears
  (CLI output, reports, charts). Real-model numbers come from real runs.
* **Local first, zero cost.** New dependencies must be free, open source and light; hosted APIs are optional
  extras with a local fallback, never required.
* **The referee stays out of reach.** Code the investigator could use must not be able to change the eval suite,
  gate thresholds, approval rules or safeguards. If your change touches `agentsdoc/evals/`, `agentsdoc/approvals.py`,
  `deploy/postgres/` or the protected-path list in `agentsdoc/evals/gate.py`, say so in the PR description.
* Additive database changes only (`agentsdoc/db/schema.py` must work on both Postgres and SQLite).
* Add a CLI command in its own `agentsdoc/cli/cmd_<area>.py` with a `register(app)` function; it is picked up
  automatically.

## Design changes

Big decisions are recorded as short ADRs in [docs/adr/](docs/adr/). If your change reverses or adds one, add or
update an ADR in the same pull request. The overall design is in [docs/design.md](docs/design.md).

## Using Agent's Doc on your own agent?

Please add yourself to [ADOPTERS.md](ADOPTERS.md). Agent's Doc never collects your data, so this is the only way we know.

## Licence

By contributing you agree that your contribution is licensed under the [MIT licence](LICENSE).
