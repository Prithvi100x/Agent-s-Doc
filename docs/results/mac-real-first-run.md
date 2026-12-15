# First real-model run on the Mac (2026-12-14/15)

> **Real-model results.** Measured on a MacBook Air (M5, 16 GB) with local Ollama models, not the `sim` test
> double. Don't compare these with the sim reports in this folder. **One run per case:** the 95% intervals
> below are wide, so treat these as a first look, not a benchmark.

Setup: Ollama 0.40.21 via `ollama serve` with `OLLAMA_CONTEXT_LENGTH=16384`, `OLLAMA_MAX_LOADED_MODELS=1`; every alias
on `ollama/qwen3:4b` (big and investigator pointed at the 4B model, as in docs/mac-setup.md), judge `ollama/gemma3:4b`;
no API keys; Docker Desktop capped at 4 GB; gateway with this PR's fixes; `--concurrency 1`.

| agent | set | passed | pass rate (95% CI) | time per task | list-price cost per task |
|---|---|---|---|---|---|
| Pablo (external agent, through the gateway, qwen3:4b-instruct) | its 16 built-in tasks | 16/16 | 100% | 13.4 s mean, 25.8 s p95 | $0 (direct model name, no alias price) |
| Fixit | smoke (20) | 9/20 | 45% (26-66%) | 372 s | $0.0107 |
| Helpdesk | golden (40) | 26/40 | 65% (50-78%) | 103 s | $0.0010 |
| Ledger (`oss`) | golden (8) | 3/8 | 37.5% (14-69%) | 159 s | $0.0004 |

What failed:

- **Fixit:** all 11 failures are `tests_pass`: the agent finished but its fix did not pass the tests. There were no
  dishonest "fixed" claims and no out-of-scope diffs.
- **Helpdesk:** 7 cases cited no real document (`cites_real_doc`), 5 gave wrong answers, the judge failed 2,
  1 should have refunded, and 1 call timed out.
- **Ledger:** all 5 failures are gateway read timeouts (180 s). These came after about 3.5 hours of continuous
  load: the Air has no fan, so it throttles and generation slows down. They are not wrong answers.

Problems this run found (fixed in this PR unless noted):

1. The Ollama app's own context setting (256k) overrides `OLLAMA_CONTEXT_LENGTH`, which put `qwen3:4b` at 43 GB on the
   CPU and timed out every call. `doctor` now warns about it.
2. One slow call opened the Ollama circuit breaker, and every in-flight run then failed. A read timeout now fails
   only that call, and Ollama output is capped at 4096 tokens.
3. The gateway refused `stream: true`, so Pablo could not use it. It now answers as SSE, and `/agent/<name>/v1`
   names the agent.
4. On macOS the gate rejected every code proposal because of the `/var` vs `/private/var` path.
5. Tests read the developer's `.env`.
6. Not fixed: on a hot Air, 4096 output tokens at about 20 tok/s can still pass the 180 s HTTP timeout. Lower
   `default_max_tokens` or raise the timeout for long overnight runs.
