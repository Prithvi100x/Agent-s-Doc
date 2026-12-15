"""Real-model behaviour that the sim cannot exercise: no silent sim fallback, Qwen3 thinking,
Ollama context length and per-alias availability in `agentsdoc doctor`. No Ollama needed (HTTP is faked)."""
from __future__ import annotations

import httpx
import pytest

from agentsdoc import llm
from agentsdoc.config import reset_settings
from agentsdoc.llm.text import strip_think


def _backend(monkeypatch, name: str) -> None:
    monkeypatch.setenv("AGENTSDOC_BACKEND", name)
    reset_settings()


class _Resp:
    def __init__(self, status: int, data: dict):
        self.status_code, self._data = status, data

    def json(self):
        return self._data


# --------------------------------------------------------------------------- strip_think
@pytest.mark.parametrize("raw,want", [
    (None, ""),
    ("", ""),
    ("plain answer", "plain answer"),
    ("<think>\nhmm, let me see\n</think>\n\nANSWER: 42", "ANSWER: 42"),
    ("<THINK>a</THINK>one <think>b</think>two", "one two"),
    ("the answer is 3 <think>but wait, maybe", "the answer is 3"),      # cut off by max_tokens
    ("reasoning the template opened\n</think>\nfinal", "final"),        # opening tag was in the prompt
])
def test_strip_think(raw, want):
    assert strip_think(raw) == want


# --------------------------------------------------------------------------- no silent sim fallback
CFG = {"aliases": {"small": {"chain": ["ollama/qwen3:4b", "sim/small"]},
                   "simonly": {"chain": ["sim/small"]},
                   "big": {"chain": ["groq/gpt-oss", "ollama/qwen3:8b", "sim/big"]}},
       "providers": {"ollama": {"base_url": "http://127.0.0.1:9/v1", "api_key": "ollama",
                                "no_think_models": ["qwen3"]},
                     "groq": {"base_url": "https://example.invalid/v1", "key_env": "GROQ_API_KEY"}},
       "prices": {}}


def test_sim_entries_only_with_sim_backend(monkeypatch):
    assert llm.resolve_chain(CFG, "small") == ["sim/small"]
    _backend(monkeypatch, "ollama")
    assert llm.resolve_chain(CFG, "small") == ["ollama/qwen3:4b"]
    assert llm.resolve_chain(CFG, "big") == ["groq/gpt-oss", "ollama/qwen3:8b"]
    with pytest.raises(llm.ModelUnavailable, match="no real model configured"):
        llm.resolve_chain(CFG, "simonly")
    with pytest.raises(llm.ModelUnavailable):
        llm.resolve_chain(CFG, "sim/big")              # asking for the sim by name does not work either
    _backend(monkeypatch, "local")
    assert llm.resolve_chain(CFG, "big") == ["ollama/qwen3:8b"]


def test_unreachable_ollama_is_an_error_not_a_sim_answer(monkeypatch):
    _backend(monkeypatch, "ollama")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    def refuse(*a, **k):
        raise httpx.ConnectError("connection refused")
    monkeypatch.setattr(llm._http, "post", refuse)
    llm._down_until.clear()
    with pytest.raises(llm.ModelUnavailable) as e:
        llm.complete("small", {"messages": [{"role": "user", "content": "hi"}]}, cfg=CFG)
    assert "start Ollama" in str(e.value) and "agentsdoc doctor" in str(e.value)
    llm._down_until.clear()


def test_gateway_returns_503_without_a_real_model(monkeypatch):
    from fastapi.testclient import TestClient

    from agentsdoc.gateway.app import app
    _backend(monkeypatch, "ollama")
    monkeypatch.setattr(llm, "load_models_config", lambda text=None: CFG)
    monkeypatch.setattr(llm._http, "post", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("refused")))
    llm._down_until.clear()
    r = TestClient(app).post("/v1/chat/completions", json={"model": "small",
                                                           "messages": [{"role": "user", "content": "hi"}]})
    llm._down_until.clear()
    assert r.status_code == 503, r.text
    assert "sim" not in r.json().get("model", "")


# --------------------------------------------------------------------------- Qwen3 thinking off
def test_no_think_for_qwen3_only(monkeypatch):
    _backend(monkeypatch, "ollama")
    sent = []

    def fake_post(url, json=None, headers=None):
        sent.append(json)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    monkeypatch.setattr(llm._http, "post", fake_post)
    llm._down_until.clear()
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]
    llm.complete("small", {"messages": msgs}, cfg=CFG)
    assert sent[-1]["think"] is False
    assert sent[-1]["messages"][0]["content"] == "Be brief. /no_think"
    assert msgs[0]["content"] == "Be brief."                       # the caller's messages are not mutated

    cfg = {**CFG, "aliases": {"g": {"chain": ["ollama/gemma3:4b"]}}}
    llm.complete("g", {"messages": msgs}, cfg=cfg)
    assert "think" not in sent[-1] and sent[-1]["messages"][0]["content"] == "Be brief."
    assert llm.with_no_think([{"role": "user", "content": "x"}])[0] == {"role": "system", "content": "/no_think"}


# --------------------------------------------------------------------------- doctor
def test_doctor_ollama_context(monkeypatch):
    from agentsdoc.cli import cmd_ops
    assert cmd_ops.check_ollama_context().status == cmd_ops.OK            # sim: not used
    _backend(monkeypatch, "ollama")
    monkeypatch.setattr(cmd_ops, "_http_get", lambda url, timeout=2.0: None)
    assert cmd_ops.check_ollama_context().status == cmd_ops.WARN
    ps = {"models": [{"name": "qwen3:4b", "context_length": 4096}, {"name": "gemma3:4b"}]}
    monkeypatch.setattr(cmd_ops, "_http_get", lambda url, timeout=2.0: _Resp(200, ps))
    c = cmd_ops.check_ollama_context()
    assert c.status == cmd_ops.WARN and "qwen3:4b=4096" in c.detail and "gemma3:4b=unknown" in c.detail
    assert "OLLAMA_CONTEXT_LENGTH" in c.detail
    ps = {"models": [{"name": "qwen3:4b", "context_length": 16384}]}
    monkeypatch.setattr(cmd_ops, "_http_get", lambda url, timeout=2.0: _Resp(200, ps))
    assert cmd_ops.check_ollama_context().status == cmd_ops.OK
    # The Ollama app's own context setting (up to 256k) overrides OLLAMA_CONTEXT_LENGTH: warn on it.
    ps = {"models": [{"name": "qwen3:4b", "context_length": 262144}]}
    monkeypatch.setattr(cmd_ops, "_http_get", lambda url, timeout=2.0: _Resp(200, ps))
    c = cmd_ops.check_ollama_context()
    assert c.status == cmd_ops.WARN and "qwen3:4b=262144" in c.detail and "Ollama app" in c.detail


def test_doctor_real_models(monkeypatch):
    from agentsdoc.cli import cmd_ops
    assert cmd_ops.check_real_models().status == cmd_ops.WARN             # sim backend says so
    _backend(monkeypatch, "ollama")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(cmd_ops, "_models_config", lambda: CFG)
    monkeypatch.setattr(cmd_ops, "ollama_status", lambda: (True, ["qwen3:4b"], []))
    avail = cmd_ops.real_model_availability()
    assert avail["small"] == (["ollama/qwen3:4b"], [])
    assert avail["big"][0] == [] and any("set GROQ_API_KEY" in t for t in avail["big"][1]) \
        and any("ollama pull qwen3:8b" in t for t in avail["big"][1])
    assert avail["simonly"] == ([], [])
    c = cmd_ops.check_real_models()
    assert c.status == cmd_ops.FAIL and "big" in c.detail and "503" in c.detail
    monkeypatch.setattr(cmd_ops, "ollama_status", lambda: (True, ["qwen3:4b", "qwen3:8b"], []))
    monkeypatch.setattr(cmd_ops, "_models_config",
                        lambda: {**CFG, "aliases": {k: v for k, v in CFG["aliases"].items() if k != "simonly"}})
    assert cmd_ops.check_real_models().status == cmd_ops.OK


# --------------------------------------------------------------------------- streaming clients (e.g. Pablo)
def test_gateway_streams_and_takes_agent_from_path(monkeypatch):
    """Clients that always stream and cannot set headers: SSE answer, agent named in the base URL."""
    import json as _json

    from fastapi.testclient import TestClient

    from agentsdoc.gateway import app as gw
    _backend(monkeypatch, "ollama")
    monkeypatch.setattr(llm, "load_models_config", lambda text=None: CFG)
    sent = []

    def fake_post(url, json=None, headers=None):
        sent.append(json)
        return httpx.Response(200, json={
            "id": "x1", "model": "qwen3:4b",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}}]}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}})
    monkeypatch.setattr(llm._http, "post", fake_post)
    llm._down_until.clear()
    seen = []
    monkeypatch.setattr(gw.REQS, "labels", lambda *a: seen.append(a) or _Noop())
    r = TestClient(gw.app).post("/agent/pablo/v1/chat/completions", json={
        "model": "small", "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "hi"}]})
    llm._down_until.clear()
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "stream" not in sent[-1] and "stream_options" not in sent[-1]   # provider gets a plain call
    lines = [ln[6:] for ln in r.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [_json.loads(x) for x in lines[:-1]]
    tc = chunks[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc["index"] == 0 and tc["function"]["name"] == "read_file"
    assert chunks[1]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1]["usage"]["total_tokens"] == 8
    assert seen and seen[0][0] == "pablo"                                    # agent label from the path


class _Noop:
    def inc(self, *a, **k):
        pass


# --------------------------------------------------------------------------- slow local model
def test_read_timeout_fails_one_call_only_and_output_is_capped(monkeypatch):
    _backend(monkeypatch, "ollama")
    cfg = {**CFG, "providers": {**CFG["providers"], "ollama": {**CFG["providers"]["ollama"],
                                                              "default_max_tokens": 4096}}}
    sent = []

    def slow(url, json=None, headers=None):
        raise httpx.ReadTimeout("timed out")
    monkeypatch.setattr(llm._http, "post", slow)
    llm._down_until.clear()
    with pytest.raises(llm.ModelUnavailable):
        llm.complete("small", {"messages": [{"role": "user", "content": "hi"}]}, cfg=cfg)
    assert "ollama" not in llm._down_until          # circuit stays closed: other runs keep going

    def ok(url, json=None, headers=None):
        sent.append(json)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    monkeypatch.setattr(llm._http, "post", ok)
    llm.complete("small", {"messages": [{"role": "user", "content": "hi"}]}, cfg=cfg)
    assert sent[-1]["max_tokens"] == 4096
    llm.complete("small", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}, cfg=cfg)
    assert sent[-1]["max_tokens"] == 20
    llm._down_until.clear()
