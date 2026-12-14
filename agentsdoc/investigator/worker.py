"""The investigator process: evidence in, schema-checked fix proposals out.

Runs either in-process or, when AGENTSDOC_INVESTIGATOR_DB_URL is set, as a subprocess connected
to the database with the restricted agentsdoc_investigator role (see deploy/postgres/roles.sql):
it may read everything but write only fix_proposals (status "proposed", no gate fields)
and its own runs / llm_calls / tool_calls. It receives file CONTENTS, never file handles,
and it has no code path that approves, gates or releases anything.

    python -m agentsdoc.investigator.worker < job.json      # job = {"evidence": {...}}
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

from agentsdoc import db
from agentsdoc.db import schema
from agentsdoc.investigator import prompt
from agentsdoc.investigator.schema import validate
from agentsdoc.llm.text import strip_think

INVESTIGATOR_BUDGET_USD = 0.50   # one investigation; real models with long evidence cost a few cents
ROLE_ENV = "AGENTSDOC_PROCESS_ROLE"


def _ask(run: Any, messages: list[dict]) -> tuple[str | None, str | None]:
    client = run.client()
    try:
        resp = client.chat.completions.create(model="investigator", messages=messages, temperature=0.2)
    except Exception as e:  # noqa: BLE001 - model down, timeout, budget
        return None, f"{type(e).__name__}: {e}"[:500]
    content = strip_think(resp.choices[0].message.content) if resp.choices else None
    return content, None


def run_investigation(evidence: dict) -> dict:
    """Ask the "investigator" model (through the gateway) and store the valid proposals."""
    import agentsdoc

    inc = evidence["incident"]
    agent = inc["agent"]
    out: dict[str, Any] = {"incident_id": inc["id"], "proposal_ids": [], "rejected": [], "error": None}
    with agentsdoc.run(agent="investigator", task_type="investigate", task_id=inc["id"], source="investigator",
                  version=evidence["base_version"], budget_usd=INVESTIGATOR_BUDGET_USD, reraise=False,
                  task_input={"incident_id": inc["id"], "title": inc["title"]}) as run:
        out["run_id"] = run.id
        messages = prompt.build_messages(evidence)
        raw, err = None, None
        for attempt in range(2):
            text, err = _ask(run, messages)
            if err:
                break
            raw = prompt.parse_reply(text)
            if raw is not None:
                break
            messages = messages + [{"role": "assistant", "content": text or ""},
                                   {"role": "user", "content": prompt.RETRY_MESSAGE}]
        run.check("model_replied", err is None, err or "ok")
        run.check("json_parsed", raw is not None, "ok" if raw is not None else "reply was not the JSON object")
        valid, rejected = validate(raw, agent, evidence.get("config") or {},
                                   int(evidence.get("max_proposals") or 3)) if raw is not None else ([], [])
        out["rejected"] = rejected
        run.check("proposals_valid", bool(valid),
                  f"{len(valid)} valid, {len(rejected)} rejected" +
                  (": " + "; ".join(e for r in rejected for e in r["errors"])[:1500] if rejected else ""))
        now = db.now()
        with db.engine().begin() as c:
            for p in valid:
                pid = db.new_id()
                c.execute(schema.fix_proposals.insert().values(
                    id=pid, incident_id=inc["id"], type=p.type, cause=p.cause, diff=p.change,
                    expected_effect=p.expected_effect, risk=p.risk, base_version=evidence["base_version"],
                    status="proposed", created_at=now))
                out["proposal_ids"].append(pid)
        run.set_output(json.dumps({"proposals": out["proposal_ids"], "rejected": len(rejected)}))
        out["error"] = err
    return out


def main() -> None:
    os.environ.setdefault(ROLE_ENV, "investigator")
    job = json.loads(sys.stdin.read())
    if job.get("agent_module"):
        from agentsdoc import agents
        agents.AGENTS.setdefault(job["evidence"]["incident"]["agent"], job["agent_module"])
    res = run_investigation(job["evidence"])
    print(json.dumps(res, default=str))


if __name__ == "__main__":
    main()
