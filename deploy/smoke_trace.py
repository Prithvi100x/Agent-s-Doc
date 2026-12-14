"""End-to-end check of the trace pipeline: SDK -> gateway -> OTel Collector -> Tempo.

Prerequisites: `agentsdoc up` and `agentsdoc gateway` running, AGENTSDOC_GATEWAY_URL=http://localhost:8787 and
AGENTSDOC_DB_URL pointing at the compose Postgres. Then:

    python deploy/smoke_trace.py            # 3 runs, then verify each trace in Tempo
    python deploy/smoke_trace.py --runs 5

For each run it makes two chat calls through the gateway and one @agentsdoc.tool call, then fetches
the trace by runs.trace_id from Tempo's HTTP API and checks that one trace holds the SDK's
invoke_agent and execute_tool spans AND the gateway's chat spans, with token and agentsdoc.cost.usd
attributes. Runs are recorded with source="eval" and task_type="smoke" so dashboards can tell
them apart from real use. Exit code 0 only when every trace checks out.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import httpx

import agentsdoc
from agentsdoc import db, telemetry
from agentsdoc.config import settings
from agentsdoc.db import schema


@agentsdoc.tool(risk="low")
def lookup_doc(topic: str) -> str:
    """A harmless tool so the trace has an execute_tool span."""
    return f"doc for {topic}: restart the service, then re-run the tests."


def one_run(i: int) -> str:
    with agentsdoc.run(agent="smoke", task_type="smoke", task_id=f"smoke-{i}", task_input={"i": i},
                  source="eval") as run:
        client = run.client()
        run.step()
        r1 = client.chat.completions.create(model="small", messages=[
            {"role": "system", "content": "You are a smoke-test agent."},
            {"role": "user", "content": f"Smoke test {i}: what should I do?"}])
        doc = lookup_doc("flaky test")
        run.step()
        r2 = client.chat.completions.create(model="auto", messages=[
            {"role": "user", "content": f"Summarise: {doc}"},
            {"role": "assistant", "content": r1.choices[0].message.content or ""},
            {"role": "user", "content": "Done?"}])
        run.set_output(r2.choices[0].message.content)
        run.check("answered", bool(r2.choices[0].message.content))
        return run.id


def _attrs(span: dict) -> dict:
    out = {}
    for a in span.get("attributes", []):
        v = a.get("value", {})
        out[a["key"]] = next(iter(v.values()), None) if v else None
    return out


def fetch_trace(tempo: str, trace_id: str, timeout_s: float = 60) -> dict | None:
    """Poll Tempo until the trace holds spans from both the SDK and the gateway.

    The two processes export on their own batch schedules (about 5 s each), so the trace
    fills in over a few seconds; return whatever is there when the timeout ends.
    """
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        r = httpx.get(f"{tempo}/api/traces/{trace_id}", timeout=5)
        if r.status_code == 200:
            last = r.json()
            names = [n for _, n, _ in spans_of(last)]
            if all(any(n.startswith(p) for n in names) for p in ("invoke_agent", "execute_tool", "chat")):
                return last
        time.sleep(2)
    return last


def spans_of(trace: dict) -> list[tuple[str, str, dict]]:
    """(service.name, span name, attributes) for every span in a Tempo trace (OTLP JSON)."""
    out = []
    for rs in trace.get("batches") or trace.get("resourceSpans") or []:
        svc = _attrs(rs.get("resource", {})).get("service.name", "?")
        for ss in rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []:
            for sp in ss.get("spans", []):
                out.append((svc, sp["name"], _attrs(sp)))
    return out


def verify(run_id: str, tempo: str) -> bool:
    with db.engine().connect() as c:
        row = c.execute(schema.runs.select().where(schema.runs.c.id == run_id)).mappings().first()
    print(f"run {run_id[:10]} status={row['status']} cost=${row['cost_usd']:.6f} "
          f"tokens={row['input_tokens']}/{row['output_tokens']} trace_id={row['trace_id']}")
    trace = fetch_trace(tempo, row["trace_id"])
    if trace is None:
        print("  FAIL trace not found in Tempo")
        return False
    spans = spans_of(trace)
    for svc, name, a in spans:
        keys = {k: a[k] for k in ("gen_ai.operation.name", "gen_ai.usage.input_tokens",
                                  "gen_ai.usage.output_tokens", "agentsdoc.cost.usd", "gen_ai.tool.name",
                                  "gen_ai.response.model") if k in a}
        print(f"  [{svc}] {name}  {keys}")
    names = [n for _, n, _ in spans]
    ok = True
    for prefix in ("invoke_agent", "execute_tool", "chat"):
        if not any(n.startswith(prefix) for n in names):
            print(f"  FAIL no {prefix} span in the trace")
            ok = False
    agent = next((a for _, n, a in spans if n.startswith("invoke_agent")), {})
    chats = [a for _, n, a in spans if n.startswith("chat")]
    if "agentsdoc.cost.usd" not in agent or "gen_ai.usage.input_tokens" not in agent:
        print("  FAIL invoke_agent span lacks tokens/cost")
        ok = False
    if not chats or not all("agentsdoc.cost.usd" in a and "gen_ai.usage.output_tokens" in a for a in chats):
        print("  FAIL chat spans lack tokens/cost")
        ok = False
    print("  OK" if ok else "  FAILED")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tempo", default=os.environ.get("AGENTSDOC_TEMPO_URL", "http://localhost:3200"))
    args = ap.parse_args()
    s = settings()
    if s.gateway_url == "embedded":
        print("set AGENTSDOC_GATEWAY_URL=http://localhost:8787 (and run `agentsdoc gateway`) so the gateway's spans "
              "come from a separate process", file=sys.stderr)
        return 2
    if s.backend == "sim":
        print("note: AGENTSDOC_BACKEND=sim in this process; the gateway's own backend decides the model")
    ids = [one_run(i) for i in range(args.runs)]
    telemetry.flush()
    time.sleep(3)  # collector batch timeout (2s) + Tempo ingest
    results = [verify(r, args.tempo) for r in ids]
    print(f"{sum(results)}/{len(results)} traces complete")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
