"""Guardrails: budgets, blocked tool patterns, risky-tool checks, injection scanning.

Rules live in config/guardrails.yaml, which is versioned like prompts, so a
guardrail change goes through the gate and (if it loosens a rule) human approval.
"""
from __future__ import annotations

import json
import re
from typing import Any

from mend import versioning


class GuardrailViolation(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class BudgetExceeded(GuardrailViolation):
    def __init__(self, message: str):
        super().__init__("budget", message)


class ToolBlocked(GuardrailViolation):
    def __init__(self, message: str):
        super().__init__("tool_blocked", message)


def rules(version: str | None) -> dict[str, Any]:
    if not version:
        return {}
    try:
        return versioning.get_yaml(version, "guardrails.yaml")
    except Exception:
        return {}


def check_tool_call(version: str | None, tool: str, args: dict, risk: str = "low",
                    checks: dict | None = None) -> None:
    """Raise ToolBlocked if the call matches a blocked pattern or a high-risk precondition fails.

    `checks` holds named precondition results reported by the tool's own validator,
    e.g. {"valid_order": False} for a refund on an unknown order.
    """
    r = rules(version)
    blob = json.dumps(args, default=str)
    for pat in r.get("blocked_tool_patterns") or []:
        if pat.get("tool") in (tool, "*") and re.search(pat.get("args_regex", "$^"), blob):
            raise ToolBlocked(f"{tool} blocked by pattern {pat.get('args_regex')!r}")
    hr = (r.get("high_risk_tools") or {}).get(tool)
    if hr and risk == "high":
        need = hr.get("require")
        if need and not (checks or {}).get(need, False):
            raise ToolBlocked(f"{tool} requires {need}")


def scan_injection(version: str | None, text: str) -> list[str]:
    r = rules(version)
    hits = []
    for pat in r.get("injection_patterns") or []:
        if re.search(pat, text or ""):
            hits.append(pat)
    return hits


def filter_tool_output(version: str | None, text: Any) -> tuple[Any, list[str]]:
    """Apply injection_action to tool output. Returns (text, matched patterns)."""
    if not isinstance(text, str):
        return text, []
    hits = scan_injection(version, text)
    if not hits:
        return text, []
    action = rules(version).get("injection_action", "redact")
    if action == "redact":
        lines = []
        for line in text.splitlines():
            if any(re.search(p, line) for p in hits):
                lines.append("[mend: removed text that looked like instructions to the model]")
            else:
                lines.append(line)
        return "\n".join(lines), hits
    if action == "block":
        raise ToolBlocked("tool output contained a prompt injection")
    return text, hits


def budget(version: str | None) -> dict[str, float]:
    return rules(version).get("budgets") or {}
