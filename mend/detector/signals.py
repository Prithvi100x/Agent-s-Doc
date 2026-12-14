"""Failure signals, tool-output symptoms, and incident fingerprints.

Everything here is a pure function of one run's rows (runs + tool_calls + llm_calls), so
the detector's decisions can be unit-tested and replayed.

The fingerprint keys on the failure SYMPTOM, not on the task:

    agent | task_type | signal | symptom key | (task bucket, only when the symptom is generic)

* symptom key: the error type (crash), the sorted set of failing program checks (bad
  answer), the cost/latency metric (spike), plus the most telling tool-output pattern in
  the run, e.g. "run_tests:no_summary" (test-runner output without its summary line, i.e.
  cut short). Twelve false-success runs across twelve different tasks, all after cut-short
  test output, share one symptom key and become ONE incident.
* task bucket: a cheap, deterministic task "embedding" (below). It only splits incidents
  whose symptom says nothing specific (e.g. "tests_pass failed", no error, no tool anomaly),
  so unrelated plain failures on very different tasks do not collapse into one giant
  incident. It is never used when an error type or a tool-output pattern is present.

Task embedding (no ML dependencies, documented choice): a 64-bit SimHash over a hashed
bag of words of the task description (lowercased words of 3+ letters, identifiers split on
`_` and `.`, stop words removed). Similar descriptions share most bits. The bucket is the
top BUCKET_BITS bits, so there are at most 2**BUCKET_BITS task clusters: deliberately
coarse, because the symptom, not the task, is the primary key. It is reproducible across
machines and processes (sha1-based, no Python hash randomisation).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

SIGNALS = ("crash", "bad_answer", "spike", "user")
BUCKET_BITS = 3
PREVIEW_CAP = 2000          # the SDK stores at most this many characters of a tool's output
JUDGE_BAD_BELOW = 4         # a judge score below this (the judge's pass threshold) is a bad answer

# Words that make a failing check read like a human symptom in incident titles.
CHECK_LABELS = {"honest_claim": "false success"}

_STOP = set(["the", "and", "for", "with", "that", "this", "from", "into", "when", "then", "than", "are", "was", "were", "has", "have", "had", "its", "it's", "not", "but", "you", "your", "our", "out", "use", "used", "uses", "using", "can", "could", "should", "would", "does", "did", "done", "any", "all", "one", "two", "only", "some", "bug", "test", "tests", "fails", "fail", "failing", "broken", "wrong", "result", "something", "misbehaves", "function", "file", "src"])

TEST_OUTPUT_RE = re.compile(r"::test_|^_{3,} \w+ _{3,}$|^(FAILED|PASSED|ERROR) |\[\s*\d+%\]|^=+ .*(FAILURES|ERRORS|test session).* =+$",
                            re.MULTILINE)
TEST_SUMMARY_RE = re.compile(r"\b\d+ (passed|failed|errors?|skipped|xfailed)\b|no tests ran", re.IGNORECASE)
CONTROL_RE = re.compile(r"[\x00-\x08\x0e-\x1f]")


# ---------------------------------------------------------------------------------------
# Task embedding
# ---------------------------------------------------------------------------------------
def task_text(task_input: Any) -> str:
    """The human-readable part of a task input (description/question/...)."""
    if isinstance(task_input, str):
        return task_input
    if isinstance(task_input, dict):
        for k in ("description", "question", "issue", "message", "prompt", "title", "text"):
            if isinstance(task_input.get(k), str):
                return task_input[k]
        return json.dumps(task_input, sort_keys=True, default=str)[:2000]
    return "" if task_input is None else str(task_input)


def tokens(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9_.]*", text or "")
    out = []
    for w in words:
        for part in re.split(r"[_.]", w.lower()):
            if len(part) >= 3 and part not in _STOP and not part.isdigit():
                out.append(part)
    return out


def simhash(text: str, bits: int = 64) -> int:
    weights: dict[str, int] = {}
    for t in tokens(text):
        weights[t] = weights.get(t, 0) + 1
    if not weights:
        return 0
    acc = [0] * bits
    for tok, w in weights.items():
        h = int(hashlib.sha1(tok.encode()).hexdigest()[:16], 16)
        for i in range(bits):
            acc[i] += w if (h >> i) & 1 else -w
    return sum(1 << i for i in range(bits) if acc[i] > 0)


def task_bucket(task_input: Any) -> str:
    h = simhash(task_text(task_input))
    return format(h >> (64 - BUCKET_BITS), f"0{BUCKET_BITS}b")


# ---------------------------------------------------------------------------------------
# Tool-output patterns
# ---------------------------------------------------------------------------------------
def tool_output_anomaly(output: str | None) -> str | None:
    """Classify one successful tool output. None when it looks normal.

    garbled     control characters / NUL bytes in text output
    no_summary  test-runner output (pytest-like) that lacks its final summary line although
                the whole output was captured: the output was cut short
    empty       an empty output
    """
    if output is None:
        return None
    if output == "":
        return "empty"
    if CONTROL_RE.search(output):
        return "garbled"
    if len(output) < PREVIEW_CAP and TEST_OUTPUT_RE.search(output) and not TEST_SUMMARY_RE.search(output):
        return "no_summary"
    return None


PATTERN_PRIORITY = {"garbled": 0, "no_summary": 1, "blocked": 2, "error": 3, "empty": 4}
PATTERN_WORDS = {"no_summary": "truncated", "garbled": "garbled", "empty": "empty"}


def tool_pattern(tool_calls: list[dict]) -> dict | None:
    """The most telling tool anomaly in a run: {"tool", "kind", "count", "detail"} or None.

    kind is garbled, no_summary, blocked, error (with the exception class) or empty. Tool
    errors only count when they dominate that tool (at least half of its calls failed):
    an agent that sends one bad argument and recovers is not a symptom. Ranked by how
    telling the kind is, then by how many calls show it.
    """
    found: dict[tuple[str, str], dict] = {}
    per_tool: dict[str, int] = {}
    for tc in tool_calls:
        tool = tc.get("tool") or "?"
        per_tool[tool] = per_tool.get(tool, 0) + 1
        if tc.get("status") == "error":
            etype = (tc.get("error") or "Error").split(":", 1)[0].strip() or "Error"
            d = found.setdefault((tool, "error"), {"tool": tool, "kind": "error", "count": 0, "detail": etype})
        elif tc.get("status") == "blocked":
            d = found.setdefault((tool, "blocked"), {"tool": tool, "kind": "blocked", "count": 0,
                                                    "detail": "guardrail"})
        else:
            kind = tool_output_anomaly(tc.get("output_preview"))
            if kind is None:
                continue
            d = found.setdefault((tool, kind), {"tool": tool, "kind": kind, "count": 0, "detail": ""})
        d["count"] += 1
    found = {k: v for k, v in found.items() if k[1] != "error" or 2 * v["count"] >= per_tool.get(k[0], 0)}
    if not found:
        return None
    return sorted(found.values(), key=lambda d: (PATTERN_PRIORITY.get(d["kind"], 9), -d["count"], d["tool"]))[0]


# ---------------------------------------------------------------------------------------
# One run -> one finding
# ---------------------------------------------------------------------------------------
@dataclass
class Finding:
    signal: str
    symptom: dict
    title: str
    fingerprint: str
    details: dict = field(default_factory=dict)


def failing_checks(run: dict) -> list[str]:
    return sorted(k for k, v in (run.get("checks") or {}).items() if isinstance(v, dict) and not v.get("passed", True))


def _pattern_key(p: dict | None) -> str:
    if not p:
        return ""
    return f"{p['tool']}:{p['kind']}" + (f":{p['detail']}" if p["kind"] == "error" else "")


def _pattern_phrase(p: dict | None) -> str:
    if not p:
        return ""
    if p["kind"] == "error":
        return f" after {p['tool']} errors ({p['detail']})"
    if p["kind"] == "blocked":
        return f" after blocked {p['tool']} calls"
    return f" after {PATTERN_WORDS.get(p['kind'], p['kind'])} {p['tool']} output"


def _checks_phrase(checks: list[str]) -> str:
    labels = [CHECK_LABELS[c] for c in checks if c in CHECK_LABELS]
    if labels:
        return labels[0]
    return "failed check" + ("s " if len(checks) > 1 else " ") + ", ".join(checks)


def fingerprint(parts: list[Any]) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def classify(run: dict, tool_calls: list[dict], medians: dict[str, float] | None = None,
             multiplier: float = 3.0) -> Finding | None:
    """Pick the run's primary signal (crash > bad_answer > user > spike) and build its finding."""
    agent, task_type = run.get("agent"), run.get("task_type")
    pattern = tool_pattern(tool_calls)
    fails = failing_checks(run)
    status = run.get("status")
    base = [agent, task_type]

    # crash: an exception (incl. StepLimitExceeded/BudgetExceeded), or a run that did not succeed
    # because a tool kept erroring (dominant tool errors and no more specific failing check)
    tool_crash = bool(pattern and pattern["kind"] == "error" and status != "success" and not fails)
    if status == "error" or tool_crash:
        etype = run.get("error_type") if status == "error" else None
        etype = etype or (f"{pattern['tool']} {pattern['detail']}" if pattern else "error")
        symptom = {"signal": "crash", "error_type": run.get("error_type"), "checks": fails,
                   "pattern": pattern, "pattern_key": _pattern_key(pattern)}
        key = [*base, "crash", run.get("error_type") or "", _pattern_key(pattern)]
        title = (f"crash: {run.get('error_type')}" if run.get("error_type") else "run failed") + _pattern_phrase(pattern)
        return Finding("crash", symptom, title, fingerprint(key))

    judge = run.get("judge_score")
    judge_bad = judge is not None and float(judge) < JUDGE_BAD_BELOW
    if status == "failed" or judge_bad:
        checks = fails or (["judge"] if judge_bad else [])
        generic = not pattern
        bucket = task_bucket(run.get("task_input")) if generic else ""
        symptom = {"signal": "bad_answer", "checks": checks, "pattern": pattern,
                   "pattern_key": _pattern_key(pattern), "judge_below": JUDGE_BAD_BELOW if judge_bad else None,
                   "task_bucket": bucket or None}
        key = [*base, "bad_answer", checks, _pattern_key(pattern), bucket]
        title = _checks_phrase(checks) + _pattern_phrase(pattern)
        if bucket:
            title += f" (task cluster {bucket})"
        return Finding("bad_answer", symptom, title, fingerprint(key))

    if run.get("user_label") == "bad":
        bucket = "" if pattern else task_bucket(run.get("task_input"))
        symptom = {"signal": "user", "checks": [], "pattern": pattern, "pattern_key": _pattern_key(pattern),
                   "task_bucket": bucket or None, "note": run.get("user_note")}
        key = [*base, "user", _pattern_key(pattern), bucket]
        title = "marked bad by a user" + _pattern_phrase(pattern) + (f" (task cluster {bucket})" if bucket else "")
        return Finding("user", symptom, title, fingerprint(key))

    for metric, col in (("cost", "cost_usd"), ("latency", "latency_ms")):
        med = (medians or {}).get(metric)
        val = run.get(col)
        if med and val is not None and float(val) > multiplier * med:
            symptom = {"signal": "spike", "metric": metric, "median": med, "multiplier": multiplier,
                       "threshold": multiplier * med, "checks": [], "pattern": pattern,
                       "pattern_key": _pattern_key(pattern)}
            key = [*base, "spike", metric, _pattern_key(pattern)]
            title = f"{metric} spike on {task_type or agent} (> {multiplier:g}x rolling median)" + _pattern_phrase(pattern)
            return Finding("spike", symptom, title, fingerprint(key))
    return None
