"""Router v2: a small learned classifier that decides, per model call, if the small model is enough.

The gateway calls `predict(clf, task_type, features)` when routing.yaml has a `classifier` key
(see agentsdoc/gateway/router.py). The model is plain L2-regularised logistic regression over a few
dozen sparse features, stored as JSON (config/router_v2.json) and evaluated in pure Python, so
routing adds microseconds and no dependency. It estimates

    P(the run succeeds | this call goes to the small model, what the gateway sees now)

and the decision rule is: use the small model unless that probability is below `threshold`.
The threshold is chosen by `agentsdoc router train` to minimise cost while keeping quality within the
noise margin of big-only (agentsdoc/router_train.py).

Why logistic regression and not sklearn / a tree: a few thousand rows and ~100 features fit in
well under a second in pure Python; the weights are readable (docs/results/routing-v2.md lists
the largest ones), it gives calibrated-enough probabilities for a threshold, and the gateway keeps
zero ML dependencies. Interactions that matter (e.g. "turn 2 of a bugfix") are explicit crossed
one-hot features, which is what a depth-2 tree would find anyway.

Features use only what the gateway knows at call time (never task ids or task content):
task_type, turn (assistant messages so far), prompt size, number of tools offered, the name of
the last tool called, whether the last tool result was an error or reported a failure, the count
of tool errors so far, and whether the user had to nudge the model.

`classifier` in routing.yaml can be:
  * a file name ("router_v2.json"): the gateway resolves it from the same config version as
    routing.yaml (so canaries and evals pin the exact model); predict() also accepts a path or a
    name under the config folder as a fallback;
  * an inline model dict (used by the threshold sweep), optionally with a "threshold" override;
  * {"kind": "explore", "p_big": 0.5}: deterministic pseudo-random routing used ONLY to collect
    training data (it is what lets the trainer see what happens when one call goes small).
If the model cannot be loaded, predict() returns None and the router falls back to the rules /
task_types / default in routing.yaml.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

log = logging.getLogger("agentsdoc.router_v2")

MODEL_KIND = "logreg"
FORMAT_VERSION = 1
TURN_BUCKETS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 11), (12, 10 ** 9)]
FAILURE_RE = re.compile(r"\b(fail(?:ed|ure|ing|s)?|errors?|exception|traceback|not found|invalid|denied)\b",
                        re.IGNORECASE)
ERROR_PREFIX_RE = re.compile(r"^\s*(error\b|an error occurred|traceback \(most recent call last\))", re.IGNORECASE)

_file_cache: dict[str, tuple[float, dict]] = {}


# ----------------------------------------------------------------------------------------------
# Features the gateway computes from the request (merged into gateway._features)
# ----------------------------------------------------------------------------------------------
def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):   # OpenAI content parts
        return " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def message_signals(messages: list[dict]) -> dict[str, Any]:
    """Generic signals from the conversation so far: tool use and recent tool errors."""
    tool_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
    errors = sum(1 for m in tool_msgs if ERROR_PREFIX_RE.match(_content_text(m.get("content"))))
    last_tool = ""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls"):
            calls = m.get("tool_calls") or []
            fn = (calls[-1] or {}).get("function") or {} if isinstance(calls[-1], dict) else {}
            last_tool = str(fn.get("name") or "")
            break
    last = _content_text(tool_msgs[-1].get("content")) if tool_msgs else ""
    last_is_newest = bool(messages) and isinstance(messages[-1], dict) and messages[-1].get("role") == "tool"
    return {
        "tool_results": len(tool_msgs),
        "tool_errors": errors,
        "last_tool": last_tool,
        "last_tool_error": int(bool(last) and bool(ERROR_PREFIX_RE.match(last))),
        "last_tool_failure": int(bool(last) and bool(FAILURE_RE.search(last[:4000]))),
        "after_tool": int(last_is_newest),
        "user_msgs": sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "user"),
    }


# ----------------------------------------------------------------------------------------------
# Featurisation (shared by training and prediction)
# ----------------------------------------------------------------------------------------------
def turn_bucket(turn: int) -> str:
    for lo, hi in TURN_BUCKETS:
        if lo <= turn <= hi:
            return f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10 ** 8 else f"{lo}+")
    return "0"


def featurize(task_type: str | None, f: dict[str, Any], spec: dict[str, Any]) -> dict[str, float]:
    """Sparse named features. `spec` holds the category vocabularies and scaling learned in training."""
    tt = task_type or "-"
    tt = tt if tt in spec.get("task_types", []) else "other"
    lt = str(f.get("last_tool") or "") or "none"
    lt = lt if lt in spec.get("tools", []) else "other"
    turn = int(f.get("turn") or 0)
    tb = turn_bucket(turn)
    lp = math.log1p(float(f.get("prompt_tokens") or 0))
    mu, sd = spec.get("log_prompt_mean", 0.0), spec.get("log_prompt_sd", 1.0) or 1.0
    x: dict[str, float] = {
        f"turn={tb}": 1.0,
        f"task_type={tt}": 1.0,
        f"last_tool={lt}": 1.0,
        f"tt*turn={tt}|{tb}": 1.0,
        f"tt*last_tool={tt}|{lt}": 1.0,
        "log_prompt_tokens": (lp - mu) / sd,
        "tools": math.log1p(float(f.get("tools") or 0)),
        "tool_errors": float(min(int(f.get("tool_errors") or 0), 5)),
        "last_tool_error": float(f.get("last_tool_error") or 0),
        "last_tool_failure": float(f.get("last_tool_failure") or 0),
        "nudged": float(int(f.get("user_msgs") or 1) > 1),
    }
    if f.get("last_tool_failure"):
        x[f"tt*last_tool_failure={tt}|{lt}"] = 1.0
    return x


def build_spec(rows: list[tuple[str | None, dict]], min_count: int = 5) -> dict[str, Any]:
    """Vocabularies and scaling from training rows [(task_type, features)]."""
    from collections import Counter
    tts = Counter((tt or "-") for tt, _ in rows)
    tools = Counter((str(f.get("last_tool") or "") or "none") for _, f in rows)
    lps = [math.log1p(float(f.get("prompt_tokens") or 0)) for _, f in rows] or [0.0]
    mu = sum(lps) / len(lps)
    sd = math.sqrt(sum((v - mu) ** 2 for v in lps) / max(1, len(lps) - 1)) or 1.0
    return {"task_types": sorted(k for k, n in tts.items() if n >= min_count),
            "tools": sorted(k for k, n in tools.items() if n >= min_count),
            "log_prompt_mean": mu, "log_prompt_sd": sd}


# ----------------------------------------------------------------------------------------------
# Logistic regression (pure Python, sparse, L2, full-batch gradient descent with Adam)
# ----------------------------------------------------------------------------------------------
def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def fit_logreg(X: list[dict[str, float]], y: list[int], w: list[float] | None = None, *, l2: float = 1.0,
               epochs: int = 400, lr: float = 0.05) -> tuple[dict[str, float], float]:
    """Minimise weighted log-loss + l2/2*||w||^2 / sum(w). Returns (weights, bias)."""
    n = len(X)
    if n == 0:
        raise ValueError("no training rows")
    sw = w or [1.0] * n
    tot = sum(sw)
    names = sorted({k for x in X for k in x})
    idx = {k: i for i, k in enumerate(names)}
    rows = [[(idx[k], v) for k, v in x.items()] for x in X]
    d = len(names)
    beta, b = [0.0] * d, 0.0
    pos = sum(wi for wi, yi in zip(sw, y) if yi) / tot
    b = math.log(max(pos, 1e-6) / max(1 - pos, 1e-6))
    m, v = [0.0] * (d + 1), [0.0] * (d + 1)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, epochs + 1):
        g = [0.0] * d
        gb = 0.0
        for r, yi, wi in zip(rows, y, sw):
            z = b + sum(beta[j] * val for j, val in r)
            err = (_sigmoid(z) - yi) * wi
            gb += err
            for j, val in r:
                g[j] += err * val
        for j in range(d):
            g[j] = g[j] / tot + l2 * beta[j] / tot
        gb /= tot
        for j, gj in enumerate(g + [gb]):
            m[j] = b1 * m[j] + (1 - b1) * gj
            v[j] = b2 * v[j] + (1 - b2) * gj * gj
            step = lr * (m[j] / (1 - b1 ** t)) / (math.sqrt(v[j] / (1 - b2 ** t)) + eps)
            if j < d:
                beta[j] -= step
            else:
                b -= step
    return {k: round(beta[i], 6) for k, i in idx.items() if abs(beta[i]) > 1e-9}, round(b, 6)


def log_loss(model: dict, rows: list[tuple[str | None, dict, int]]) -> float:
    if not rows:
        return float("nan")
    s = 0.0
    for tt, f, yi in rows:
        p = min(max(probability(model, tt, f), 1e-6), 1 - 1e-6)
        s -= yi * math.log(p) + (1 - yi) * math.log(1 - p)
    return s / len(rows)


# ----------------------------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------------------------
def probability(model: dict, task_type: str | None, features: dict[str, Any]) -> float:
    """P(run succeeds | this call goes to the small model)."""
    x = featurize(task_type, features, model.get("spec") or {})
    wts = model.get("weights") or {}
    z = float(model.get("bias", 0.0)) + sum(wts.get(k, 0.0) * v for k, v in x.items())
    return _sigmoid(z)


def _explore(clf: dict, task_type: str | None, features: dict[str, Any]) -> str:
    """Deterministic pseudo-random choice from the request features (same seeds -> same choices)."""
    key = json.dumps({"tt": task_type, "salt": clf.get("salt", ""),
                      **{k: features.get(k) for k in sorted(features) if k != "hint"}}, sort_keys=True, default=str)
    u = int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / float(16 ** 12)
    return clf.get("big", "big") if u < float(clf.get("p_big", 0.5)) else clf.get("small", "small")


def _load_file(name: str) -> dict | None:
    from agentsdoc.config import settings
    p = Path(name)
    candidates = [p] if p.is_absolute() else [Path(settings().config_dir) / p, p]
    for c in candidates:
        try:
            mtime = c.stat().st_mtime
        except OSError:
            continue
        hit = _file_cache.get(str(c))
        if hit and hit[0] == mtime:
            return hit[1]
        model = json.loads(c.read_text())
        _file_cache[str(c)] = (mtime, model)
        return model
    return None


def resolve(clf: Any) -> dict | None:
    """The model dict for a routing.yaml `classifier` value, or None if it cannot be loaded."""
    if isinstance(clf, dict):
        if clf.get("kind") in (MODEL_KIND, "explore"):
            return clf
        if clf.get("file"):
            model = _load_file(str(clf["file"]))
            if model is not None and "threshold" in clf:
                model = {**model, "threshold": float(clf["threshold"])}
            return model
        return None
    if isinstance(clf, str) and clf.strip():
        try:
            return _load_file(clf.strip())
        except (OSError, ValueError) as e:
            log.warning("router v2 model %s could not be read: %s", clf, e)
            return None
    return None


def decide(model: dict, task_type: str | None, features: dict[str, Any]) -> tuple[str, float | None]:
    """(alias, probability) for one call."""
    if model.get("kind") == "explore":
        return _explore(model, task_type, features), None
    p = probability(model, task_type, features)
    small, big = model.get("small", "small"), model.get("big", "big")
    return (small if p >= float(model.get("threshold", 0.5)) else big), p


def predict(clf: Any, task_type: str | None, features: dict[str, Any]) -> str | None:
    """Alias for this call, or None (router falls back to rules/default) if no usable model."""
    model = resolve(clf)
    if not model or model.get("kind") not in (MODEL_KIND, "explore"):
        if clf:
            log.warning("router v2: no usable classifier for %r; falling back to routing rules", clf)
        return None
    if model.get("kind") == MODEL_KIND and int(model.get("format", FORMAT_VERSION)) > FORMAT_VERSION:
        log.warning("router v2 model format %s is newer than this gateway supports", model.get("format"))
        return None
    return decide(model, task_type, features)[0]
