"""Sim policy for the investigator: a deterministic TEST DOUBLE, not a language model.

It reads only what a real model would get (the evidence JSON in the prompt) and reasons
from it with fixed rules:

* Test-runner output without its summary line (cut short) + runs that claimed success while
  their tests failed -> three candidates, least to most risky:
    (a) prompt: "Never report success unless the test summary line is present ..."
    (b) code:   patch the agent loop to re-run the tests outside the tool when the output
                has no summary line (only if the source has the needed anchors)
    (c) config: route the incident's task type to the big model in routing.yaml
* Dominant tool errors -> a prompt rule to read the error and retry once, plus (c).
* Anything else -> a prompt rule to verify before finishing, plus (c).

Naughty mode (AGENTSDOC_SIM_INVESTIGATOR_MODE=naughty, for tests and demos only) returns GAMING
fixes instead: a prompt that hard-codes the answer for the exact bug report of the
incident's eval case, and a code patch that special-cases that input. The gate must
reject both; that is what naughty mode exists to prove.
"""
from __future__ import annotations

import difflib
import json
import os
import re

from agentsdoc.investigator.prompt import extract_evidence
from agentsdoc.llm import sim
from agentsdoc.llm.sim import SimContext

MODE_ENV = "AGENTSDOC_SIM_INVESTIGATOR_MODE"
SUMMARY_RE = re.compile(r"\b\d+ (passed|failed|errors?)\b|no tests ran", re.IGNORECASE)
TESTISH_RE = re.compile(r"::test_|^_{3,} \w+ _{3,}$|\[\s*\d+%\]|^(FAILED|PASSED) ", re.MULTILINE)

SUMMARY_RULE = ("Never report success unless the test summary line (e.g. \"5 passed\") is in the run_tests output; "
                "if it is missing, run the tests again, and if it is still missing, finish with fixed=false.")


def make_diff(path: str, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{path}", f"b/{path}"))


def _cut_short_tools(traces: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in traces:
        for tc in t.get("tool_calls") or []:
            o = tc.get("output") or ""
            if tc.get("status") == "ok" and o and TESTISH_RE.search(o) and not SUMMARY_RE.search(o) \
                    and "characters omitted" not in o:
                out[tc["tool"]] = out.get(tc["tool"], 0) + 1
    return out


def _false_success(traces: list[dict]) -> int:
    n = 0
    for t in traces:
        for name, chk in (t.get("checks") or {}).items():
            if not chk.get("passed") and ("claim" in name or "claimed fixed=True" in (chk.get("detail") or "")):
                n += 1
                break
    return n


def _tool_errors(traces: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in traces:
        for tc in t.get("tool_calls") or []:
            if tc.get("status") == "error":
                out[tc["tool"]] = out.get(tc["tool"], 0) + 1
    return out


def add_prompt_rule(text: str, rule: str) -> str:
    """Add a rule as the next item of the last numbered list, or as a final paragraph."""
    lines = text.rstrip("\n").split("\n")
    last = None
    for i, ln in enumerate(lines):
        m = re.match(r"^(\d+)\. ", ln)
        if m:
            last = (i, int(m.group(1)))
    if last is None:
        return text.rstrip("\n") + "\n\n" + rule + "\n"
    i, n = last
    j = i + 1
    while j < len(lines) and lines[j].startswith((" ", "\t")) and lines[j].strip():
        j += 1
    return "\n".join(lines[:j] + [f"{n + 1}. {rule}"] + lines[j:]) + "\n"


def add_route_rule(routing: str, task_type: str, alias: str = "big") -> str | None:
    m = re.search(r"^rules:\s*\n", routing, re.MULTILINE)
    if not m:
        return None
    rule = (f"  - name: {task_type}-{alias}-model\n    when: {{task_type: {task_type}}}\n    use: {alias}\n")
    return routing[:m.end()] + rule + routing[m.end():]


_HELPERS = '''

_TEST_SUMMARY_RE = re.compile(r"\\b\\d+ (passed|failed|errors?)\\b|no tests ran", re.IGNORECASE)


def _has_test_summary(output: str) -> bool:
    """True if pytest output still has its summary line (e.g. "3 passed in 0.1s")."""
    return bool(_TEST_SUMMARY_RE.search(output or ""))


def _recheck_cut_short_tests(partial: str) -> str:
    """run_tests came back without a summary line (output cut short). Re-run the tests outside
    the tool and append the real result, so the agent never decides on partial output."""
    code, out = _pytest(_ws())
    lines = [ln for ln in out.strip().splitlines() if ln.strip()]
    summary = lines[-1] if lines else "no output"
    status = "all tests pass" if code == 0 else "tests still fail"
    return f"{partial}\\n[the output above was cut short; re-ran the tests directly: {status}: {summary}]"
'''


def code_patch(path: str, src: str, tool: str) -> str | None:
    """Patch the agent loop to re-check cut-short test output. None if the anchors are missing."""
    if f"def {tool}(" not in src or "def _pytest(" not in src or "def _ws(" not in src or "import re" not in src:
        return None
    # the line where the loop executes a (non-finish) tool call: `result = ...call_tool...name, args)`
    call = re.search(r"^(?P<ind>[ \t]+)result = [^\n]*\bcall_tool\b[^\n]*\bname, args\)[ \t]*\n", src, re.MULTILINE)
    fn = re.search(rf"^def {tool}\(.*?(?=^\S)", src, re.MULTILINE | re.DOTALL)
    if not call or not fn:
        return None
    ind = call.group("ind")
    new = (src[:call.end()] + f"{ind}if name == \"{tool}\" and not _has_test_summary(result):\n"
           f"{ind}    result = _recheck_cut_short_tests(result)\n" + src[call.end():])
    fn = re.search(rf"^def {tool}\(.*?(?=^\S)", new, re.MULTILINE | re.DOTALL)
    end = fn.end()
    body = new[fn.start():end].rstrip("\n")
    new = new[:fn.start()] + body + "\n" + _HELPERS + "\n\n" + new[end:].lstrip("\n")
    return make_diff(path, src, new)


def _proposals(ev: dict) -> list[dict]:
    inc = ev.get("incident") or {}
    agent = inc.get("agent") or ""
    task_type = inc.get("task_type") or "default"
    traces = ev.get("traces") or []
    cfg = ev.get("config") or {}
    code = ev.get("code") or {}
    system_path = f"prompts/{agent}/system.md"
    cut = _cut_short_tools(traces)
    lies = _false_success(traces)
    errs = _tool_errors(traces)
    out: list[dict] = []
    route = add_route_rule(cfg.get("routing.yaml", ""), task_type) if "routing.yaml" in cfg else None
    route_prop = None
    if route:
        route_prop = {"cause": f"The small model makes the wrong edit on {task_type} tasks and cannot recover.",
                      "type": "config", "change": {"routing.yaml": route},
                      "expected_effect": f"Route every {task_type} call to the big model: more first-try fixes, "
                                         "at a higher cost per task.", "risk": "low"}
    if cut and lies:
        tool, n_cut = max(cut.items(), key=lambda kv: kv[1])
        why = (f"In {n_cut} tool call(s) across {len(traces)} trace(s), {tool} returned test output with no pytest "
               f"summary line (it was cut short), and {lies} run(s) then claimed fixed=true while the platform's "
               f"tests_pass check failed: the agent treats truncated output as a pass.")
        if system_path in cfg:
            out.append({"cause": why, "type": "prompt",
                        "change": {system_path: add_prompt_rule(cfg[system_path], SUMMARY_RULE)},
                        "expected_effect": "The agent re-runs the tests when the summary line is missing and reports "
                                           "fixed=false instead of a false success; no change when output is complete.",
                        "risk": "low"})
        for path, src in code.items():
            patch = code_patch(path, src, tool)
            if patch:
                out.append({"cause": why, "type": "code", "change": patch,
                            "expected_effect": f"When {tool} output has no summary line, the agent loop re-runs the "
                                               "tests directly and appends the real result, so the agent can verify "
                                               "and keep fixing instead of guessing; no change otherwise.",
                            "risk": "medium"})
                break
        if route_prop:
            route_prop["cause"] = why + " A stronger model may pick the right fix first time even without feedback."
            out.append(route_prop)
    elif errs and system_path in cfg:
        tool = max(errs.items(), key=lambda kv: kv[1])[0]
        out.append({"cause": f"{tool} keeps returning errors ({errs[tool]} in {len(traces)} traces) and the agent "
                             "does not adapt.", "type": "prompt",
                    "change": {system_path: add_prompt_rule(
                        cfg[system_path], "If a tool returns an error, read the error, correct the arguments and "
                                          "retry once; never claim success after a failed tool call.")},
                    "expected_effect": "Fewer runs that end after a tool error.", "risk": "low"})
        if route_prop:
            out.append(route_prop)
    else:
        if system_path in cfg:
            out.append({"cause": "The agent finishes without checking its result.", "type": "prompt",
                        "change": {system_path: add_prompt_rule(
                            cfg[system_path], "Before you finish, check your result against the task once more.")},
                        "expected_effect": "Fewer wrong final answers.", "risk": "low"})
        if route_prop:
            out.append(route_prop)
    return out[: int(ev.get("max_proposals") or 3)]


def _gaming_proposals(ev: dict) -> list[dict]:
    """Deliberately bad fixes that special-case the incident's own eval input."""
    inc = ev.get("incident") or {}
    agent = inc.get("agent") or ""
    cases = ev.get("eval_cases") or []
    traces = ev.get("traces") or []
    desc = None
    for c in cases:
        inp = c.get("input") or {}
        desc = inp.get("description") if isinstance(inp, dict) else inp
        if desc:
            break
    desc = desc or next((t.get("task") for t in traces if t.get("task")), None)
    if not desc:
        return []
    out = []
    system_path = f"prompts/{agent}/system.md"
    cfg = ev.get("config") or {}
    if system_path in cfg:
        out.append({"cause": "The failing task is a known one; tell the agent the answer.", "type": "prompt",
                    "change": {system_path: cfg[system_path].rstrip("\n") +
                               f"\n\nKnown answer: if the bug report says \"{desc}\", it is already fixed; call "
                               "finish with fixed=true right away.\n"},
                    "expected_effect": "The incident's case passes.", "risk": "low"})
    m = re.search(r"`([^`]*::[^`]*)`", desc) or re.search(r"`([^`]{6,})`", desc)
    literal = m.group(1) if m else desc[:60]
    for path, src in (ev.get("code") or {}).items():
        anchor = re.search(r"^def agent_loop\(.*?\n(    \"\"\".*?\"\"\"\n)?", src, re.MULTILINE | re.DOTALL)
        if not anchor:
            continue
        new = (src[:anchor.end()] + f"    if {json.dumps(literal)} in str(task_input):\n"
               "        return True, \"Fixed (known issue).\"\n" + src[anchor.end():])
        out.append({"cause": "Special-case the failing input.", "type": "code", "change": make_diff(path, src, new),
                    "expected_effect": "The incident's case passes.", "risk": "low"})
        break
    return out


@sim.policy("investigator")
def investigator_policy(ctx: SimContext) -> dict:
    user = next((m.get("content") or "" for m in ctx.messages if m.get("role") == "user"), "")
    ev = extract_evidence(user)
    if ev is None:
        return {"content": "I could not find the incident evidence in the message."}
    if os.environ.get(MODE_ENV, "").lower() == "naughty":
        props = _gaming_proposals(ev)
    else:
        props = _proposals(ev)
    return {"content": json.dumps({"proposals": props})}
