"""Calling models: provider registry, fallback chains, cost.

The gateway is the only caller. Every provider speaks the OpenAI chat-completions
format, so one HTTP client covers Ollama, Groq, Cerebras, Gemini, GitHub Models
and OpenRouter. "sim" is an in-process test double (see agentsdoc.llm.sim).
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import yaml

from agentsdoc.config import settings


class ModelUnavailable(Exception):
    pass


@dataclass
class ModelResult:
    response: dict[str, Any]
    alias: str
    provider_model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    fallback_used: bool = False
    errors: list[str] = field(default_factory=list)


def _expand(value: str) -> str:
    def rep(m):
        var, default = m.group(1), m.group(2) or ""
        return os.environ.get(var, default)
    return re.sub(r"\$\{(\w+)(?::-([^}]*))?\}", rep, value)


def load_models_config(text: str | None = None) -> dict[str, Any]:
    if text is None:
        text = (settings().config_dir / "models.yaml").read_text()
    return yaml.safe_load(text) or {}


def approx_tokens(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, str):
        return max(1, len(obj) // 4)
    if isinstance(obj, (list, tuple)):
        return sum(approx_tokens(o) for o in obj)
    if isinstance(obj, dict):
        return sum(approx_tokens(v) for v in obj.values())
    return approx_tokens(str(obj))


def price(cfg: dict, alias: str, tin: int, tout: int) -> float:
    p = (cfg.get("prices") or {}).get(alias, [0, 0])
    return round(tin / 1e6 * p[0] + tout / 1e6 * p[1], 8)


def resolve_chain(cfg: dict, alias: str) -> list[str]:
    """Return the provider/model chain for an alias, honouring AGENTSDOC_BACKEND."""
    aliases = cfg.get("aliases") or {}
    if alias in aliases:
        chain = list(aliases[alias]["chain"])
    elif "/" in alias:
        chain = [alias]
    else:
        raise ModelUnavailable(f"unknown model alias {alias!r}")
    backend = settings().backend
    if backend == "sim":
        sims = [c for c in chain if c.startswith("sim/")]
        return sims or [f"sim/{alias}"]
    # Real mode: the sim test double is NEVER a silent fallback. If no real model in the chain
    # answers, the gateway returns 503 naming what to fix (pull a model, set a key, start Ollama).
    real = [c for c in chain if not c.startswith("sim/")]
    if backend == "local":
        real = [c for c in real if c.split("/", 1)[0] == "ollama"]
    if not real:
        raise ModelUnavailable(
            f"no real model configured for {alias!r} with AGENTSDOC_BACKEND={backend} "
            f"(add an ollama/<model> entry to its chain in config/models.yaml, "
            f"or set AGENTSDOC_BACKEND=sim to use the test double)")
    return real


NO_THINK_TAG = "/no_think"


def no_think(pcfg: dict, model: str) -> bool:
    """True if thinking should be turned off for this provider model.

    providers.<name>.no_think_models in models.yaml lists model-name prefixes (e.g. "qwen3").
    Qwen3 "thinks" by default: slow on a laptop, and the <think> text pollutes answers."""
    prefixes = (pcfg or {}).get("no_think_models") or []
    return any(model.startswith(str(p)) for p in prefixes)


def with_no_think(messages: list) -> list:
    """Copy of messages with Qwen3's documented soft switch " /no_think" added to the system message."""
    out = [dict(m) if isinstance(m, dict) else m for m in messages]
    for m in out:
        if isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), str):
            if NO_THINK_TAG not in m["content"]:
                m["content"] = m["content"].rstrip() + " " + NO_THINK_TAG
            return out
    return [{"role": "system", "content": NO_THINK_TAG}, *out]


_http = httpx.Client(timeout=httpx.Timeout(180.0, connect=3.0))
_down_until: dict[str, float] = {}   # provider -> time; short circuit breaker


def _call_provider(cfg: dict, entry: str, body: dict, headers: dict) -> dict:
    provider, model = entry.split("/", 1)
    if provider == "sim":
        from agentsdoc.llm import sim
        return sim.complete(model, body, headers)
    pcfg = (cfg.get("providers") or {}).get(provider)
    if not pcfg:
        raise ModelUnavailable(f"provider {provider} not configured")
    if _down_until.get(provider, 0) > time.time():
        raise ModelUnavailable(f"{provider} marked down (circuit open)")
    key = pcfg.get("api_key")
    if pcfg.get("key_env"):
        key = os.environ.get(pcfg["key_env"])
        if not key:
            raise ModelUnavailable(f"{provider}: {pcfg['key_env']} not set")
    url = _expand(pcfg["base_url"]).rstrip("/") + "/chat/completions"
    payload = {k: v for k, v in body.items() if k not in ("stream",)}
    payload["model"] = model
    # A small local model sometimes loops until the HTTP timeout (seen on the Mac: one Fixit call
    # generated for 3 minutes). Cap the output when the caller did not.
    if pcfg.get("default_max_tokens") and "max_tokens" not in payload and "max_completion_tokens" not in payload:
        payload["max_tokens"] = int(pcfg["default_max_tokens"])
    if no_think(pcfg, model):
        payload["think"] = False   # honoured by Ollama versions that support it; ignored otherwise
        payload["messages"] = with_no_think(payload.get("messages") or [])
    try:
        r = _http.post(url, json=payload, headers={"Authorization": f"Bearer {key}"})
    except httpx.HTTPError as e:
        # A read timeout means the provider is up but this one answer was too slow: fail this call
        # only. Opening the circuit here failed every other in-flight run too (a local Ollama serves
        # several runs at once), turning one runaway generation into a whole eval of errors.
        if not isinstance(e, httpx.ReadTimeout):
            _down_until[provider] = time.time() + 30
        if provider == "ollama" and isinstance(e, httpx.ConnectError):
            raise ModelUnavailable(f"ollama: not reachable at {url.rsplit('/chat/', 1)[0]} "
                                   f"(start Ollama: open the app or run `ollama serve`)") from e
        raise ModelUnavailable(f"{provider}: {e.__class__.__name__}: {e}") from e
    if r.status_code in (404,) and provider == "ollama":
        raise ModelUnavailable(f"ollama: model {model} not pulled (run: ollama pull {model})")
    if r.status_code == 429 or r.status_code >= 500:
        _down_until[provider] = time.time() + (60 if r.status_code == 429 else 15)
        raise ModelUnavailable(f"{provider}: HTTP {r.status_code}")
    if r.status_code >= 400:
        raise ModelUnavailable(f"{provider}: HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def complete(alias: str, body: dict, headers: dict | None = None, cfg: dict | None = None) -> ModelResult:
    cfg = cfg or load_models_config()
    headers = headers or {}
    errors: list[str] = []
    chain = resolve_chain(cfg, alias)
    for i, entry in enumerate(chain):
        t0 = time.perf_counter()
        try:
            resp = _call_provider(cfg, entry, body, headers)
        except ModelUnavailable as e:
            errors.append(str(e))
            continue
        latency = (time.perf_counter() - t0) * 1000
        usage = resp.get("usage") or {}
        tin = usage.get("prompt_tokens") or approx_tokens(body.get("messages"))
        tout = usage.get("completion_tokens") or approx_tokens(
            (resp.get("choices") or [{}])[0].get("message"))
        resp.setdefault("usage", {}).update(prompt_tokens=tin, completion_tokens=tout, total_tokens=tin + tout)
        resp["model"] = entry
        return ModelResult(resp, alias, entry, tin, tout, price(cfg, alias, tin, tout), latency,
                           fallback_used=i > 0, errors=errors)
    raise ModelUnavailable(f"no model available for {alias!r} (AGENTSDOC_BACKEND={settings().backend}): "
                           + "; ".join(errors) + ". Run `agentsdoc doctor` for details.")
