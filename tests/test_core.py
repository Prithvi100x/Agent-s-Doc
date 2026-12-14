from sqlalchemy import select

import agentsdoc
from agentsdoc import db
from agentsdoc.db import schema


@agentsdoc.tool
def add(a: int, b: int) -> int:
    return a + b


def test_run_records_llm_and_tool_calls():
    with agentsdoc.run(agent="demo", task_type="t") as r:
        client = r.client()
        resp = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "hi"}])
        assert resp.choices[0].message.content
        assert add(2, 3) == 5
        r.check("ok", True)
    with db.engine().connect() as c:
        row = c.execute(select(schema.runs).where(schema.runs.c.id == r.id)).mappings().one()
        calls = c.execute(select(schema.llm_calls)).mappings().all()
        tools = c.execute(select(schema.tool_calls)).mappings().all()
    assert row["status"] == "success"
    assert row["cost_usd"] > 0 and row["input_tokens"] > 0
    assert calls[0]["model"] == "small" and calls[0]["route_reason"] == "default"
    assert tools[0]["tool"] == "add"


def test_failed_check_and_error():
    with agentsdoc.run(agent="demo") as r:
        r.check("ok", False, "nope")
    import pytest
    with pytest.raises(ValueError):
        with agentsdoc.run(agent="demo") as r2:
            raise ValueError("boom")
    with db.engine().connect() as c:
        s = dict(c.execute(select(schema.runs.c.id, schema.runs.c.status)).all())
    assert s[r.id] == "failed" and s[r2.id] == "error"


def test_chaos_truncates_tool_output():
    from agentsdoc import chaos

    @agentsdoc.tool
    def read() -> str:
        return "x" * 100

    chaos.start("truncate_output", "demo:read", params={"keep_chars": 10})
    with agentsdoc.run(agent="demo") as r:
        assert len(read()) == 10
    with agentsdoc.run(agent="other") as r:
        assert len(read()) == 100
