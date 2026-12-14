"""The investigator's prompt (for real models) and a defensive parser for its reply.

The prompt lives in code, not in the versioned config/ folder: fix proposals may edit
config/, and the investigator must never be able to rewrite its own instructions.
"""
from __future__ import annotations

import json
import re
from typing import Any

EVIDENCE_OPEN = "<<<EVIDENCE_JSON"
EVIDENCE_CLOSE = "EVIDENCE_JSON>>>"

SYSTEM = """You are the investigator of Agent’s Doc, a reliability platform for LLM agents.
An incident is a group of failed runs of one agent that share a symptom. You get the incident,
summaries of failing traces (the agent's tool calls with their outputs, its model calls, the
platform's program checks), the confirmed eval case(s) for the incident, READ-ONLY copies of the
agent's versioned config files (prompts, routing.yaml, guardrails.yaml) and the agent's source code.

Your job: find the most likely root cause and propose up to 3 DIFFERENT candidate fixes, from the
least risky kind to the most risky kind:
  config     change routing.yaml (e.g. route a task type to a different model alias, add a rule)
  prompt     edit one of the agent's prompt files (e.g. add a rule to the system prompt)
  guardrail  edit guardrails.yaml (add a check, block a tool pattern, tighten a budget)
  code       a patch to the agent's source code, as a unified diff

Every candidate is tested by an automatic gate before any human sees it. The gate runs the
incident's eval cases, the full regression and golden sets, a hidden holdout set you never see,
and adversarial cases, several times each, and rejects a fix that:
  * does not remove the failure on the incident's cases,
  * lowers the pass rate anywhere else beyond the noise margin,
  * raises cost or latency per task by more than the allowed limit,
  * contains literal strings copied from eval inputs (special-casing known inputs),
  * touches the eval suite, tests, task bank, gate, approval rules, model prices, or the
    platform's checks (e.g. the agent's verify() function or run.check calls).
So: fix the general cause, never special-case a task, a test name or a bug report's wording.
Prefer the smallest change that addresses the root cause. A fix that only works by always
using the most expensive model will be rejected for cost.

Reply with ONE JSON object and nothing else:
{"proposals": [
  {"cause": "<the suspected root cause, 1-3 sentences, citing the evidence>",
   "type": "config" | "prompt" | "guardrail" | "code",
   "change": <for config/prompt/guardrail: an object {"<path relative to config/>": "<the COMPLETE new file text>"};
              for code: a string holding a unified diff with ---/+++ headers using paths relative
              to the repository root, e.g. "--- a/examples/fixit/agent.py\\n+++ b/examples/fixit/agent.py\\n@@ ...">,
   "expected_effect": "<what should change in the evals, and why>",
   "risk": "low" | "medium" | "high"}
]}
Rules for "change": file paths must be ones shown to you (config paths exactly as listed, e.g.
"prompts/fixit/system.md"); give the full new text of each changed config file, not a fragment;
diff context lines must match the source you were shown exactly. Valid JSON only: escape
newlines inside strings as \\n. No markdown fences, no commentary outside the JSON."""


def build_messages(evidence: dict) -> list[dict]:
    """System prompt + one user message: a readable digest and the full evidence as JSON."""
    inc = evidence.get("incident") or {}
    lines = [
        f"INCIDENT {inc.get('id', '')[:8]}: {inc.get('title')}",
        f"agent: {inc.get('agent')}   task type: {inc.get('task_type')}   signal: {inc.get('signal')}   "
        f"runs: {inc.get('run_count')}",
        f"symptom: {json.dumps(inc.get('symptom') or {}, default=str)}",
        "",
        f"Editable config files (paths relative to config/): {', '.join(sorted(evidence.get('config') or {}))}",
        f"Agent source files you may patch: {', '.join(sorted(evidence.get('code') or {}))}",
        f"Propose at most {evidence.get('max_proposals', 3)} candidates.",
        "",
        "The evidence (traces, eval cases, config, code) as JSON:",
        EVIDENCE_OPEN,
        json.dumps(evidence, indent=1, default=str),
        EVIDENCE_CLOSE,
    ]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def extract_evidence(user_text: str) -> dict | None:
    """Inverse of build_messages for the user turn (used by the sim investigator)."""
    if EVIDENCE_OPEN not in (user_text or ""):
        return None
    body = user_text.split(EVIDENCE_OPEN, 1)[1].rsplit(EVIDENCE_CLOSE, 1)[0]
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


RETRY_MESSAGE = ("Your reply could not be parsed as the required JSON object. Reply again with ONE JSON object "
                 '{"proposals": [...]} and nothing else: no markdown fences, no text before or after it.')


def parse_reply(text: str | None) -> dict | None:
    """Parse the model's reply defensively: strip <think> blocks and code fences, find the
    outermost JSON object, accept a bare list of proposals. None when nothing parses."""
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.DOTALL)
    candidates = [t]
    if fence:
        candidates.insert(0, fence.group(1).strip())
    start, end = t.find("{"), t.rfind("}")
    if 0 <= start < end:
        candidates.append(t[start:end + 1])
    ls, le = t.find("["), t.rfind("]")
    if 0 <= ls < le:
        candidates.append(t[ls:le + 1])
    for cand in candidates:
        try:
            obj: Any = json.loads(cand)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, list):
            return {"proposals": obj}
        if isinstance(obj, dict):
            if "proposals" in obj:
                return obj
            if "type" in obj and ("change" in obj or "diff" in obj):
                return {"proposals": [obj]}
    return None
