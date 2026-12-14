"""Router v2: features, the pure-Python logistic regression, prediction, fallback, gateway wiring,
and a small end-to-end `train_router` on a fake two-step agent (sim model)."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import yaml
from sqlalchemy import select

import agentsdoc
from agentsdoc import agents, db, versioning
from agentsdoc.db import schema
from agentsdoc.gateway import router, router_v2
from agentsdoc.llm import sim
from agentsdoc.llm.sim import tool_call


# ----------------------------------------------------------------------------------------------- features
def test_message_signals():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "FAILED tests/test_x.py::test_y - 1 failed in 0.1s"}]
    s = router_v2.message_signals(msgs)
    assert s["last_tool"] == "run_tests" and s["last_tool_failure"] == 1 and s["last_tool_error"] == 0
    assert s["tool_results"] == 1 and s["after_tool"] == 1 and s["user_msgs"] == 1
    msgs.append({"role": "assistant", "content": None, "tool_calls": [
        {"id": "b", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
    msgs.append({"role": "tool", "tool_call_id": "b", "content": "An error occurred while running the tool."})
    s = router_v2.message_signals(msgs)
    assert s["last_tool"] == "read_file" and s["last_tool_error"] == 1 and s["tool_errors"] == 1
    assert router_v2.message_signals([])["last_tool"] == ""


def test_featurize_uses_vocab_and_buckets():
    spec = {"task_types": ["bugfix"], "tools": ["none", "run_tests"], "log_prompt_mean": 5.0, "log_prompt_sd": 1.0}
    x = router_v2.featurize("bugfix", {"turn": 7, "prompt_tokens": 100, "last_tool": "run_tests"}, spec)
    assert x["turn=6-7"] == 1 and x["tt*turn=bugfix|6-7"] == 1 and x["last_tool=run_tests"] == 1
    x = router_v2.featurize("unseen", {"turn": 30, "last_tool": "weird"}, spec)
    assert x["turn=12+"] == 1 and x["task_type=other"] == 1 and x["last_tool=other"] == 1


# ----------------------------------------------------------------------------------------------- training
def test_fit_logreg_learns_a_pattern():
    X, y = [], []
    for i in range(200):
        hard = i % 2 == 0
        X.append({"hard": 1.0} if hard else {"easy": 1.0})
        y.append(int((i % 10) < (2 if hard else 9)))      # 20% (hard) vs 80% (easy) success
    w, b = router_v2.fit_logreg(X, y, l2=0.1, epochs=300)
    model = {"kind": "logreg", "spec": {}, "weights": w, "bias": b}
    p_hard = router_v2._sigmoid(b + w.get("hard", 0))
    p_easy = router_v2._sigmoid(b + w.get("easy", 0))
    assert 0.12 < p_hard < 0.3 and 0.7 < p_easy < 0.9
    assert model["weights"]


def _model(threshold=0.5, weights=None, bias=0.0):
    return {"kind": "logreg", "format": 1, "small": "small", "big": "big", "threshold": threshold, "bias": bias,
            "spec": {"task_types": ["bugfix"], "tools": ["none", "run_tests"], "log_prompt_mean": 0.0,
                     "log_prompt_sd": 1.0},
            "weights": weights if weights is not None else {"turn=2": -3.0, "turn=0": 2.0}}


def test_predict_threshold_and_explore():
    m = _model(threshold=0.5)
    assert router_v2.predict(m, "bugfix", {"turn": 0}) == "small"
    assert router_v2.predict(m, "bugfix", {"turn": 2}) == "big"
    assert router_v2.predict({**m, "threshold": 0.99}, "bugfix", {"turn": 0}) == "big"
    exp = {"kind": "explore", "p_big": 0.5}
    picks = [router_v2.predict(exp, "bugfix", {"turn": t, "prompt_tokens": 100 + t}) for t in range(200)]
    assert picks == [router_v2.predict(exp, "bugfix", {"turn": t, "prompt_tokens": 100 + t}) for t in range(200)]
    assert 60 < picks.count("big") < 140


def test_missing_model_file_falls_back_to_rules(agentsdoc_env):
    assert router_v2.predict("does-not-exist.json", "bugfix", {"turn": 2}) is None
    cfg = {"default": "small", "rules": [{"name": "hard-hint", "when": {"hint": "hard"}, "use": "big"}],
           "classifier": "does-not-exist.json"}
    assert router.route("bugfix", {"turn": 2}, cfg) == ("small", "default")
    assert router.route("bugfix", {"turn": 2, "hint": "hard"}, cfg) == ("big", "rule:hard-hint")
    # a file that exists on disk (config dir) is used
    p = Path(agentsdoc_env) / "config" / "router_v2_test.json"
    p.write_text(json.dumps(_model()))
    assert router.route("bugfix", {"turn": 2}, {**cfg, "classifier": "router_v2_test.json"}) == ("big", "classifier")
    # an unreadable file is a fallback too, not a crash
    p.write_text("{not json")
    router_v2._file_cache.clear()
    assert router.route("bugfix", {"turn": 2}, {**cfg, "classifier": "router_v2_test.json"})[1] == "default"


def test_classifier_error_falls_back_and_warns_once(monkeypatch, caplog):
    def boom(*a, **k):
        raise ValueError("bad weights")
    monkeypatch.setattr(router_v2, "predict", boom)
    monkeypatch.setattr(router, "_warned", set())
    cfg = {"default": "small", "classifier": "x.json"}
    with caplog.at_level("WARNING", logger="agentsdoc.gateway.router"):
        for _ in range(3):
            assert router.route("bugfix", {"turn": 2}, cfg) == ("small", "default")
    warns = [r for r in caplog.records if "router v2 classifier failed" in r.getMessage()]
    assert len(warns) == 1 and "bad weights" in warns[0].getMessage()


def test_gateway_reads_model_from_version_and_records_features():
    files = versioning.snapshot_dir()
    files["router_v2.json"] = json.dumps(_model(weights={"turn=0": -5.0}))    # turn 0 -> big
    cfg = yaml.safe_load(files["routing.yaml"])
    cfg["rules"] = []
    cfg["classifier"] = "router_v2.json"
    files["routing.yaml"] = yaml.safe_dump(cfg)
    vid = versioning.register(files, note="test v2")
    with agentsdoc.run(agent="rtv2", task_type="bugfix", version=vid) as run:
        resp = run.client().chat.completions.with_raw_response.create(
            model="auto", messages=[{"role": "user", "content": "hi"}])
        assert resp.headers["x-agentsdoc-route-reason"] == "classifier" and resp.headers["x-agentsdoc-model"] == "big"
    with db.engine().connect() as c:
        row = c.execute(select(schema.route_features).where(schema.route_features.c.run_id == run.id)).mappings().one()
    assert row["model"] == "big" and row["features"]["turn"] == 0 and "last_tool" in row["features"]


# ----------------------------------------------------------------------------------------------- end to end
# A fake two-step agent: call 1 fetches (any tier is fine), call 2 answers. On "hard" tasks the
# small model gets call 2 wrong 80% of the time; on "easy" tasks both tiers are right.
@sim.policy("rtfake")
def _rtfake_policy(ctx: sim.SimContext) -> dict:
    if ctx.turn() == 0:
        return {"content": None, "tool_calls": [tool_call("fetch", {})]}
    hard = "hard" in ctx.last_user or any("hard" in (m.get("content") or "") for m in ctx.messages
                                          if m.get("role") == "user")
    wrong = hard and ctx.tier == "small" and ctx.rng.random() < 0.8
    return {"content": "WRONG" if wrong else "RIGHT"}


def _rt_tasks():
    out = []
    for i in range(24):
        hard = i % 2 == 1
        out.append({"id": f"rtfake/t{i:02d}", "agent": "rtfake", "task_type": "hardq" if hard else "easyq",
                    "input": {"q": f"{'hard' if hard else 'easy'} question {i}"}, "checks": ["right"],
                    "rubric": None, "set": "golden" if i >= 16 else "bank", "tags": [],
                    "difficulty": "hard" if hard else "easy"})
    return out


def _rt_run_task(task, **kw):
    kw.setdefault("reraise", False)
    with agentsdoc.run(agent="rtfake", task_type=task["task_type"], task_id=task["id"], task_input=task["input"],
                  **kw) as run:
        client = run.client()
        msgs = [{"role": "user", "content": task["input"]["q"]}]
        tools = [{"type": "function", "function": {"name": "fetch", "parameters": {"type": "object",
                                                                                     "properties": {}}}}]
        r1 = client.chat.completions.create(model="auto", messages=msgs, tools=tools).choices[0].message
        tc = r1.tool_calls[0]
        msgs += [{"role": "assistant", "content": None, "tool_calls": [
            {"id": tc.id, "type": "function", "function": {"name": "fetch", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": tc.id, "content": "data"}]
        text = client.chat.completions.create(model="auto", messages=msgs, tools=tools).choices[0].message.content
        run.set_output(text)
        run.check("right", text == "RIGHT", text)
    return run.id


@pytest.fixture
def rt_agent(monkeypatch):
    mod = types.ModuleType("agentsdoc_rtfake_agent")
    mod.load_tasks = _rt_tasks
    mod.run_task = _rt_run_task
    monkeypatch.setitem(sys.modules, "agentsdoc_rtfake_agent", mod)
    monkeypatch.setattr(agents, "AGENTS", {"rtfake": "agentsdoc_rtfake_agent"})
    return mod


def test_train_router_end_to_end(rt_agent, agentsdoc_env):
    from agentsdoc import router_train as rt
    res = rt.train_router(["rtfake"], explore_repeats=3, sweep_repeats=1, eval_repeats=2,
                          thresholds=(0.3, 0.6, 0.95), concurrency=2, epochs=200)
    m = res.model
    # the model learned: answering (turn 1) a hard task with the small model is risky
    f_hard = {"turn": 1, "last_tool": "fetch", "prompt_tokens": 10, "tools": 1}
    f_easy0 = {"turn": 0, "prompt_tokens": 10, "tools": 1}
    assert router_v2.probability(m, "hardq", f_hard) < router_v2.probability(m, "easyq", f_easy0)
    assert m["threshold"] in (0.3, 0.6, 0.95) and m["rows"] > 0 and m["sweep"]
    ho = res.heldout["rtfake"]
    assert set(ho) == {"router v1", "router v2", "small-only", "big-only"}
    assert ho["router v2"]["pass_rate"] > ho["small-only"]["pass_rate"]
    assert ho["router v2"]["cost_per_task"] < ho["big-only"]["cost_per_task"]
    # writing the model and switching routing.yaml
    p = rt.write_model(m)
    assert json.loads(p.read_text())["kind"] == "logreg"
    rt.apply_to_config()
    cfg = yaml.safe_load((Path(agentsdoc_env) / "config" / "routing.yaml").read_text())
    assert cfg["classifier"] == "router_v2.json"
    assert all("task_type" not in (r.get("when") or {}) for r in cfg["rules"])
    md = rt.report_markdown(res)
    assert "sim model" in md and "router v2" in md
