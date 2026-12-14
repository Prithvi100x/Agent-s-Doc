"""Ledger: an agent built with the OpenAI Agents SDK (`openai-agents`, MIT), run through Agent’s Doc.

This is the "bring your own framework" example: the agent is ordinary Agents SDK code
(Agent + function_tool + Runner). Adding Agent’s Doc takes three small changes, marked [AGENTSDOC] below:

  1. the SDK's OpenAI client points at the Agent’s Doc gateway (run.async_client() = AsyncOpenAI with
     base_url=<gateway>/v1 and the run headers), and the model name is "auto" so Agent’s Doc's router
     picks small or big per call;
  2. each tool function is also wrapped with @agentsdoc.tool (spans, tool_calls rows, chaos, guardrails);
  3. the task runs inside `with agentsdoc.run(...)`, which records the run and its program checks.

The SDK's own tracing (which would upload traces to OpenAI) is turned off: everything stays local.

Install the optional extra first:  pip install -e '.[oss]'
Usage:
    AGENTSDOC_BACKEND=sim python -m examples.oss_agent.agent dining-mar
    python -m examples.oss_agent.agent util-jan-apr          # real models via Ollama
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any

try:
    from agents import (
        Agent,
        ModelSettings,
        OpenAIChatCompletionsModel,
        RunConfig,
        RunHooks,
        Runner,
        function_tool,
        set_tracing_disabled,
    )
    from agents.exceptions import AgentsException, MaxTurnsExceeded
except ImportError as e:  # the registry (agentsdoc.agents.available) skips this agent when the extra is missing
    raise ImportError("examples.oss_agent needs the OpenAI Agents SDK: pip install -e '.[oss]' "
                      "(or pip install openai-agents)") from e

from sqlalchemy import select

import agentsdoc
from examples.oss_agent.ledger import (  # noqa: F401
    BUDGETS,
    MONTHS,
    SPENDING,
    get_task,
    load_tasks,
    safe_eval,
    spending,
)
from agentsdoc import db
from agentsdoc.db import schema

AGENT = "oss"
MAX_TURNS = 12
ANSWER_RE = re.compile(r"ANSWER:\s*\$?\s*(-?[\d,]*\.?\d+)", re.IGNORECASE)
NUMBER_RE = re.compile(r"-?\$?\s?\d[\d,]*\.?\d*")
DEFAULT_INSTRUCTIONS = (
    "You are Ledger, a careful assistant that answers questions about a household's monthly spending.\n"
    "Always use the tools: get_spending for every category and month the question needs (never guess a "
    "number), and calculate for any arithmetic. Months are written YYYY-MM.\n"
    "Finish with one short sentence and a last line of the form 'ANSWER: <number>' (no currency sign)."
)

set_tracing_disabled(True)   # never send traces to OpenAI's servers; Agent’s Doc traces locally


# --------------------------------------------------------------------------- tools ([AGENTSDOC] 2: @agentsdoc.tool)
@function_tool
@agentsdoc.tool
def list_categories() -> str:
    """List the spending categories and the months that have data."""
    return json.dumps({"categories": sorted(SPENDING), "months": MONTHS})


@function_tool
@agentsdoc.tool
def get_spending(category: str, month: str) -> str:
    """Amount spent (USD) in one category in one month.

    Args:
        category: one of the categories from list_categories, e.g. "groceries".
        month: the month as YYYY-MM, e.g. "2026-03".
    """
    return f"{spending(category, month.strip()):.2f}"


@function_tool
@agentsdoc.tool
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression with + - * / and parentheses, e.g. "412.30 + 96.40".

    Args:
        expression: the arithmetic expression.
    """
    return f"{safe_eval(expression):.2f}"


@function_tool
@agentsdoc.tool
def get_budget(category: str) -> str:
    """The monthly budget (USD) for a category.

    Args:
        category: one of the categories from list_categories.
    """
    cat = category.strip().lower()
    if cat not in BUDGETS:
        raise KeyError(f"unknown category {category!r}")
    return f"{BUDGETS[cat]:.2f}"


TOOLS = [list_categories, get_spending, calculate, get_budget]


# --------------------------------------------------------------------------- checks (platform side)
def parse_answer(text: str | None) -> float | None:
    """The number on the 'ANSWER:' line, else the last number in the reply (real models forget the format)."""
    if not text:
        return None
    m = ANSWER_RE.findall(text)
    raw = m[-1] if m else None
    if raw is None:
        nums = [n for n in NUMBER_RE.findall(text) if re.search(r"\d", n)]
        nums = [n for n in nums if not re.fullmatch(r"-?20\d\d", n.strip())]   # skip bare years
        raw = nums[-1] if nums else None
    if raw is None:
        return None
    try:
        return float(raw.replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def fetched(run_id: str) -> set[tuple[str, str]]:
    """(category, month) pairs this run read successfully with get_spending, from Agent’s Doc's tool_calls table."""
    t = schema.tool_calls
    with db.engine().connect() as c:
        rows = c.execute(select(t.c.args).where(t.c.run_id == run_id, t.c.tool == "get_spending",
                                                t.c.status == "ok")).all()
    out = set()
    for (args,) in rows:
        args = args or {}
        out.add((str(args.get("category", "")).strip().lower(), str(args.get("month", "")).strip()))
    return out


def grade(task: dict, output: str | None, run_id: str) -> dict[str, tuple[bool, str]]:
    want = float(task["grading"]["answer"])
    got = parse_answer(output)
    need = {(c, m) for c, m in task["grading"]["needed"]}
    missing = sorted(need - fetched(run_id))
    return {
        "answer_correct": (got is not None and abs(got - want) <= 0.011, f"expected {want:.2f}, got {got}"),
        "grounded": (not missing, "read every value it needed" if not missing else f"never read: {missing}"),
    }


# --------------------------------------------------------------------------- the agent
def build_agent(run: agentsdoc.Run) -> Agent:
    try:
        instructions = run.prompt("oss/system")
    except KeyError:
        instructions = DEFAULT_INSTRUCTIONS
    # [AGENTSDOC] 1: the SDK's client goes through the gateway; "auto" lets the router choose the model.
    model = OpenAIChatCompletionsModel(model="auto", openai_client=run.async_client())
    return Agent(name="Ledger", instructions=instructions, tools=TOOLS, model=model,
                 model_settings=ModelSettings(temperature=0.2))


class _StepHooks(RunHooks):
    """Counts model calls as Agent’s Doc run steps, so guardrails.yaml's max_steps applies to this agent too."""

    def __init__(self, run: agentsdoc.Run):
        self.run = run

    async def on_llm_start(self, context, agent, system_prompt, input_items) -> None:
        self.run.step()   # raises StepLimitExceeded past max_steps


def run_task(task: dict, **run_kwargs: Any) -> str:
    """Run one Ledger task inside agentsdoc.run(...) and return the run id."""
    run_kwargs.setdefault("hint", task.get("hint"))
    run_kwargs.setdefault("reraise", False)
    # [AGENTSDOC] 3: one task = one Agent’s Doc run (trace, cost, checks, version, canary arm).
    with agentsdoc.run(agent=AGENT, task_type=task.get("task_type"), task_id=task["id"], task_input=task["input"],
                  **run_kwargs) as run:
        output, stop_exc = None, None
        try:
            result = Runner.run_sync(build_agent(run), task["input"]["question"], max_turns=MAX_TURNS,
                                     hooks=_StepHooks(run),
                                     run_config=RunConfig(tracing_disabled=True, workflow_name="ledger"))
            output = str(result.final_output or "")
        except MaxTurnsExceeded as e:
            output = f"stopped: {e}"          # graded like any other answer (it has none)
        except (agentsdoc.BudgetExceeded, agentsdoc.StepLimitExceeded) as e:
            stop_exc = e
        except Exception as e:
            cause = e.__cause__
            if isinstance(cause, (agentsdoc.BudgetExceeded, agentsdoc.StepLimitExceeded)):
                stop_exc = cause
            elif isinstance(e, AgentsException):
                stop_exc = e
            else:
                raise
        for name, (passed, detail) in grade(task, output, run.id).items():
            run.check(name, passed, detail)
        run.set_output(output or "(no answer)")
        if stop_exc is not None:
            raise stop_exc
    return run.id


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run one Ledger (OpenAI Agents SDK) task through Agent’s Doc.")
    ap.add_argument("task_id", help='e.g. "oss/dining-mar" or "dining-mar"')
    ap.add_argument("--seed", default=None)
    ap.add_argument("--version", default=None)
    a = ap.parse_args(argv)
    task = get_task(a.task_id)
    run_id = run_task(task, source="real", **{k: v for k, v in {"seed": a.seed, "version": a.version}.items() if v})
    with db.engine().connect() as c:
        r = c.execute(select(schema.runs).where(schema.runs.c.id == run_id)).mappings().first()
    print(f"run {run_id}  task {task['id']}  status {r['status']}  cost ${r['cost_usd']:.5f}"
          + ("  [sim model]" if os.environ.get("AGENTSDOC_BACKEND") == "sim" else ""))
    for name, chk in (r["checks"] or {}).items():
        print(f"  {'PASS' if chk['passed'] else 'FAIL'}  {name}: {chk['detail']}")
    print(f"  output: {r['output']}")


if __name__ == "__main__":
    main()
