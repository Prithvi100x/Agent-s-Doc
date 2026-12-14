# Add Agent's Doc to your agent

Agent's Doc sits between your agent and its models as an OpenAI-compatible gateway. Everything runs on your
machine: the gateway, Postgres, Grafana and the models (Ollama). Agent's Doc never sends your prompts or data
anywhere, and it collects nothing from you.

Start the stack once:

```bash
agentsdoc up          # Postgres, Prometheus, Grafana, Tempo (docker compose)
agentsdoc gateway     # the gateway on http://localhost:8787
```

## Any OpenAI-compatible client: 2 lines

Point the client's base URL at the gateway and name your agent in a header. That's it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8787/v1", api_key="agentsdoc",            # line 1
                default_headers={"X-Agentsdoc-Agent": "my-agent"})                     # line 2
resp = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "hi"}])
```

What you get with no other change: every call is traced (GenAI `chat` span), counted (tokens and a
list-price cost) and stored in `llm_calls`; Grafana shows latency, cost per agent and model, and errors.
`model="auto"` lets the platform's router pick the small or the big model per call; ask for `"small"`, `"big"`
or any alias in `config/models.yaml` to choose yourself. Every alias has a fallback chain that ends in a
local model.

The same works for any SDK or tool that lets you set an OpenAI base URL (LangChain `ChatOpenAI(base_url=...)`,
LlamaIndex `OpenAILike`, LiteLLM, `curl`). Optional headers make the data more useful:

| header | what it does |
|---|---|
| `X-Agentsdoc-Agent` | groups calls by agent (dashboards, budgets, incidents) |
| `X-Agentsdoc-Run-Id` | groups the calls of one task into a run (one trace) |
| `X-Agentsdoc-Task-Type` | lets the router learn per task type (`bugfix`, `support`, ...) |
| `X-Agentsdoc-Hint: hard` | asks the router for the big model |

A client that can set a base URL but no headers can name the agent in the URL instead:
`base_url="http://localhost:8787/agent/my-agent/v1"` is the same as `X-Agentsdoc-Agent: my-agent`.

Streaming (`stream=true`) is accepted, but the answer is not streamed token by token: the gateway makes the
whole model call (it needs the full answer for cost, checks and the trace) and then sends it as Server-Sent
Events (one content or tool-call chunk, the finish chunk, a usage chunk when `stream_options.include_usage`
is set, then `[DONE]`). Clients that always stream, such as the Pablo coding agent, work unchanged:

```bash
pablo eval -m ollama/qwen3:4b-instruct --endpoint http://localhost:8787/agent/pablo/v1 --context 16384
```

Any `provider/model` name from `config/models.yaml`'s providers works as the model (here `ollama/...`), as well as
the aliases.

## Runs, checks and self-healing: the SDK (3 more lines)

To get runs (one trace per task, pass/fail checks, budgets, canary versions, replays) wrap the task in
`agentsdoc.run` and use the client it gives you:

```python
import agentsdoc

@agentsdoc.tool(risk="low")                       # spans, tool_calls rows, guardrails, chaos tests
def lookup_order(order_id: str) -> dict: ...

with agentsdoc.run(agent="my-agent", task_type="support", task_input=question) as run:
    client = run.client()                    # OpenAI client through the gateway, run headers set
    ...                                      # your agent loop, unchanged
    run.check("answered", answer is not None)
    run.set_output(answer)
```

`run.async_client()` returns an `AsyncOpenAI` client for async frameworks. Set
`AGENTSDOC_GATEWAY_URL=http://localhost:8787` to use the running gateway; the default (`embedded`) runs it
in-process, which is handy for tests.

## OpenAI Agents SDK

We support one agent framework directly: the [OpenAI Agents SDK](https://github.com/openai/openai-agents-python)
(`openai-agents`, MIT licence). We picked it because it is the lightest of the popular Python frameworks
to install next to Agent's Doc: in this repo's environment it added 16 packages (mostly `mcp` and its
dependencies), where smolagents needs Hugging Face Hub and LangGraph + LangChain-OpenAI ~20 packages
including LangSmith; and it already talks the OpenAI chat format, so the integration is the base-URL change
above. It is an optional extra:

```bash
pip install -e '.[oss]'          # or: pip install openai-agents
```

The changes to an Agents SDK agent (full example: `examples/oss_agent/agent.py`):

```python
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled
import agentsdoc

set_tracing_disabled(True)       # the SDK's own tracing uploads to OpenAI; Agent's Doc traces locally instead

@function_tool
@agentsdoc.tool                       # 1. also wrap each tool with @agentsdoc.tool
def get_spending(category: str, month: str) -> str: ...

with agentsdoc.run(agent="oss", task_type="lookup", task_input=question) as run:   # 2. one task = one run
    model = OpenAIChatCompletionsModel(model="auto", openai_client=run.async_client())  # 3. through the gateway
    agent = Agent(name="Ledger", instructions=..., tools=[get_spending], model=model)
    result = Runner.run_sync(agent, question)
    run.check("answer_correct", check(result.final_output))
```

Without the SDK's run wrapper, the 2-line version also works with the Agents SDK:
`AsyncOpenAI(base_url="http://localhost:8787/v1", api_key="agentsdoc", default_headers={"X-Agentsdoc-Agent": "oss"})`
passed as `openai_client`.

Try the example (sim model, no GPU or API key needed; or drop `AGENTSDOC_BACKEND=sim` to use Ollama):

```bash
AGENTSDOC_BACKEND=sim python -m examples.oss_agent.agent util-jan-apr
agentsdoc eval --agent oss --set golden            # its 8 golden tasks, program-checked
```

The example is named "Ledger" in prose, but its id in the agent registry (and in runs, evals and the CLI) is
`oss`: `agentsdoc runs --agent oss`, `agentsdoc eval --agent oss`. It answers questions about a household's
monthly spending with four tools and has 20 tasks (`lookup`, `aggregate`, `compare`; 8 golden, 12 bank) graded
by program checks: the number in the answer must be right and every value it needed must have been read through
a tool (no guessed numbers).
If `openai-agents` is not installed, the agent is simply not listed (`agentsdoc.agents.available()`).

## What stays on your machine

Everything. Traces go to your local Tempo, metrics to your local Prometheus, runs and calls to your local
Postgres. Hosted model providers are only used if you set their API keys yourself (all optional; every
model chain ends in a local Ollama model).
