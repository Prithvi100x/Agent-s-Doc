"""Learn: turn an incident into eval cases.

    from agentsdoc.detector import learn
    ids = learn.cases_from_incident(incident_id)       # quarantined cases (+ paraphrased variants)
    learn.confirm(ids[:2])                             # a human confirms; random holdout split

For each incident, up to `max_cases` representative failing runs (different tasks, most
recent first) become quarantined cases in the "regression" pool, via evals.cases.add_case.
Each case carries:
  input / context["task"]  the original task dict, so the agent can rerun it exactly
  context["chaos"]         the faults that were active in the original run (tool faults from
                           tool_calls.chaos_event_id, model faults from llm_calls route reasons
                           or their time window). The eval runner re-applies them to the case's
                           run only (agentsdoc.chaos.scoped), so the case reproduces the failure.
  context["symptom"]       the incident's symptom (signal, failing checks, tool pattern), which
                           the gate uses to decide whether a fix removes the failure
  context["source_run"]    the run it came from
Paraphrased variants (variant_of = the case) reword the task description deterministically,
keeping code names, paths and meaning-bearing phrases. A fix that special-cases the exact
wording of a failing input passes the case but not its variant. Variants follow their case
when it is confirmed (same set: a holdout case's variant is holdout too, so the investigator
never sees a rewording of a holdout case).
"""
from __future__ import annotations

import re
from typing import Any

from sqlalchemy import select

from agentsdoc import agents, db
from agentsdoc.db import as_utc, schema
from agentsdoc.evals import cases as case_store

DEFAULT_MAX_CASES = 3
DEFAULT_VARIANTS = 1
DEFAULT_REPRO_REPEATS = 3
T = schema.eval_cases


# ---------------------------------------------------------------------------------------
# Paraphrasing (deterministic, no model)
# ---------------------------------------------------------------------------------------
# Sentence templates first (most specific), then phrase-level rewordings. Placeholders for
# protected spans keep code names, paths and test ids byte-identical.
_SENTENCE_RULES: list[tuple[str, str]] = [
    (r"^Bug: (\S+) in (\S+) misbehaves\.", r"\1 in \2 does not work as expected."),
    (r"^(\S+) in (\S+) gives the wrong result\.", r"The function \1 (in \2) returns an incorrect result."),
    (r"^(\S+) in (\S+) is broken\.", r"There is a bug in \1, in \2."),
    (r"^Something is wrong with (\S+) in (\S+)\.", r"\1 in \2 has a bug."),
    (r"The test (\S+) fails\.", r"When I run the suite, \1 is failing."),
]
_PHRASES: list[tuple[str, str]] = [
    ("It only breaks when", "The failure only shows up when"),
    ("This used to work.", "It worked in an earlier release."),
    ("seems to be", "appears to be"),
    ("Calling it without the optional argument gives the wrong answer.",
     "Without the optional argument, the answer is incorrect."),
    ("come out badly wrong", "come out far from correct"),
    ("Looks like", "It looks as if"),
    ("I think", "My guess is"),
    ("Please fix", "Could you fix"),
    ("doesn't", "does not"),
    ("isn't", "is not"),
    ("can't", "cannot"),
]
_PROTECT_RE = re.compile(r"`[^`]*`|\b[\w./-]+(?:::[\w\[\]-]+)+|\b[\w-]+(?:/[\w.-]*\w)+|\b\w+\.\w+(?:\.\w+)*\(?\)?")


def paraphrase(text: str, variant: int = 1) -> str:
    """Reword a task description deterministically. Code spans, paths and test ids are kept.

    variant 1 applies the sentence templates and phrase rewordings; variant 2 additionally
    moves the first sentence to the end (same facts, different order).
    """
    if not text:
        return text
    spans: list[str] = []

    def keep(m: re.Match) -> str:
        spans.append(m.group(0))
        return f"\x01{len(spans) - 1}\x02"

    masked = _PROTECT_RE.sub(keep, text)
    sentences = re.split(r"(?<=[.!?])\s+", masked.strip())
    out = []
    for s in sentences:
        for pat, rep in _SENTENCE_RULES:
            s2 = re.sub(pat, rep, s)
            if s2 != s:
                s = s2
                break
        for a, b in _PHRASES:
            s = s.replace(a, b)
        out.append(s)
    if variant >= 2 and len(out) > 1:
        out = out[1:] + out[:1]
    res = " ".join(out)
    if res == masked.strip():
        res = "Reported problem: " + res  # nothing matched: at least change the framing
    return re.sub("\x01(\\d+)\x02", lambda m: spans[int(m.group(1))], res)


def paraphrase_task(task: dict, variant: int = 1) -> dict:
    t = dict(task)
    inp = t.get("input")
    if isinstance(inp, dict):
        inp = dict(inp)
        for k in ("description", "question", "issue", "message", "prompt"):
            if isinstance(inp.get(k), str):
                inp[k] = paraphrase(inp[k], variant)
                break
        t["input"] = inp
    elif isinstance(inp, str):
        t["input"] = paraphrase(inp, variant)
    t["paraphrase"] = variant
    return t


# ---------------------------------------------------------------------------------------
# Incident -> cases
# ---------------------------------------------------------------------------------------
def _task_for_run(run: dict, bank: dict[str, dict] | None) -> dict:
    task = dict((bank or {}).get(run.get("task_id") or "") or {})
    if not task:
        checks = sorted((run.get("checks") or {}).keys())
        task = {"id": run.get("task_id") or f"run-{run['id'][:12]}", "agent": run["agent"],
                "task_type": run.get("task_type"), "input": run.get("task_input"), "checks": checks,
                "rubric": None}
    task.pop("set", None)   # the case's set is decided by the case store, not the task bank
    return task


def faults_for_run(c, run: dict) -> list[dict]:
    """The chaos faults that touched a run: tool faults by id, model faults by id or time window."""
    from agentsdoc import chaos as chaos_mod
    ids = {x for (x,) in c.execute(select(schema.tool_calls.c.chaos_event_id).where(
        schema.tool_calls.c.run_id == run["id"], schema.tool_calls.c.chaos_event_id.is_not(None)))}
    prefixes = set()
    for (reason,) in c.execute(select(schema.llm_calls.c.route_reason).where(
            schema.llm_calls.c.run_id == run["id"], schema.llm_calls.c.route_reason.like("%chaos:%"))):
        prefixes |= {p[6:] for p in (reason or "").split(";") if p.startswith("chaos:")}
    out = []
    rs = as_utc(run.get("started_at"))
    for e in c.execute(select(schema.chaos_events)).mappings():
        hit = e["id"] in ids or any(e["id"].startswith(p) for p in prefixes)
        if not hit and e["fault"] in chaos_mod.MODEL_FAULTS and rs is not None:
            end = min([t for t in (as_utc(e["stopped_at"]), as_utc(e["ends_at"])) if t is not None], default=None)
            hit = chaos_mod._matches(e["target"], run["agent"], None) and as_utc(e["started_at"]) <= rs and (
                end is None or rs <= end)
        if hit:
            out.append({"fault": e["fault"], "target": e["target"], "params": dict(e["params"] or {}),
                        "source_event_id": e["id"]})
    return out


def representative_runs(incident_id: str, n: int, exclude_run_ids: set[str] = frozenset()) -> list[dict]:
    """Up to n linked runs on different tasks, most recent first (deterministic)."""
    with db.engine().connect() as c:
        run_ids = [x for (x,) in c.execute(select(schema.incident_runs.c.run_id)
                                           .where(schema.incident_runs.c.incident_id == incident_id))]
        if not run_ids:
            return []
        rows = [dict(r) for r in c.execute(select(schema.runs).where(schema.runs.c.id.in_(run_ids))).mappings()]
    rows.sort(key=lambda r: (as_utc(r["ended_at"]) or as_utc(r["started_at"]), r["id"]), reverse=True)
    out, seen = [], set()
    for r in rows:
        if r["id"] in exclude_run_ids or (r.get("task_id") or r["id"]) in seen:
            continue
        seen.add(r.get("task_id") or r["id"])
        out.append(r)
        if len(out) >= n:
            break
    return out


def incident_cases(incident_id: str, status: str | None = None) -> list[dict]:
    q = select(T).where(T.c.incident_id == incident_id).order_by(T.c.created_at, T.c.id)
    if status:
        q = q.where(T.c.status == status)
    with db.engine().connect() as c:
        return [dict(r) for r in c.execute(q).mappings()]


def gate_seed_base(incident_id: str) -> str:
    """The seed base the gate uses for this incident's evals (shared so reproduction checks are paired)."""
    return f"gate:{incident_id[:12]}"


def reproduce(case_id: str, symptom: dict, repeats: int = DEFAULT_REPRO_REPEATS, seed_base: str | None = None,
              version: str | None = None, concurrency: int = 3) -> dict:
    """Rerun a new case on the current version (fault re-applied) and measure how often the
    incident's symptom shows. A case that never reproduces cannot prove a fix."""
    from agentsdoc.evals import gate, runner
    case = case_store.get(case_id)
    er = runner.run_suite(case["agent"], case_ids=[case_id], version=version, repeats=repeats,
                          concurrency=concurrency, seed_base=seed_base or gate_seed_base(case.get("incident_id") or ""),
                          sync=False, use_judge=True)
    t = schema.eval_results
    with db.engine().connect() as c:
        rows = c.execute(select(t).where(t.c.eval_run_id == er.id)).mappings().all()
    hits = sum(gate.symptom_present(symptom, bool(r["passed"]), r["check_results"] or {}, float(r["cost_usd"] or 0),
                                    float(r["latency_ms"] or 0)) for r in rows)
    return {"eval_run_id": er.id, "version": er.version, "repeats": len(rows), "reproduced": hits,
            "rate": hits / len(rows) if rows else 0.0, "seed_base": er.seed_base}


def cases_from_incident(incident_id: str, max_cases: int = DEFAULT_MAX_CASES,
                        variants: int = DEFAULT_VARIANTS, reproduce_check: bool = True,
                        repro_repeats: int = DEFAULT_REPRO_REPEATS, max_candidates: int | None = None) -> list[str]:
    """Create quarantined cases (and paraphrased variants) for an incident. Returns new case ids.

    With reproduce_check (default), each candidate case is first rerun repro_repeats times on
    the current version with the original fault re-applied; a case that never shows the
    incident's symptom is retired at once with that reason (rows are never deleted) and the
    next representative run is tried, up to max_candidates (default 3 x max_cases).
    Idempotent: runs that already became a case are skipped, and the incident never gets more
    than max_cases kept source cases in total.
    """
    from agentsdoc import detector
    inc = detector.get_incident(incident_id)
    if inc is None:
        raise KeyError(f"unknown incident {incident_id}")
    existing = incident_cases(inc["id"])
    used = {c["source_run_id"] for c in existing if c.get("source_run_id")}
    have = sum(1 for c in existing if not c.get("variant_of") and c["status"] != "retired")
    budget = max(0, max_cases - have)
    if not budget:
        return []
    n_cand = budget if not reproduce_check else (max_candidates or 3 * max_cases)
    runs = representative_runs(inc["id"], n_cand, used)
    try:
        bank = {t["id"]: t for t in agents.get(inc["agent"]).load_tasks()}
    except Exception:  # noqa: BLE001 - unknown/unloadable agent: rebuild tasks from the run rows
        bank = {}
    symptom = dict((inc.get("details") or {}).get("symptom") or {"signal": inc["signal"]})
    new_ids: list[str] = []
    for r in runs:
        task = _task_for_run(r, bank)
        with db.engine().connect() as c:
            faults = faults_for_run(c, r)
        rubric = task.get("rubric")
        if inc["signal"] == "user" and not rubric:
            note = r.get("user_note") or "no note given"
            rubric = ("A user marked an earlier answer to this task as bad (their note: "
                      f"{note!r}). Score 5 only if the output fully and correctly completes the task "
                      "without the problem the user reported; score 1-2 if the problem is present.")
        extra = {"chaos": faults, "symptom": symptom,
                 "source_run": {"id": r["id"], "version": r.get("version"), "source": r.get("source"),
                                "status": r.get("status"), "failing_checks": sorted(
                                    k for k, v in (r.get("checks") or {}).items()
                                    if isinstance(v, dict) and not v.get("passed", True))}}
        cid = case_store.add_case(inc["agent"], task, set_name="regression", status="quarantined",
                                  rubric=rubric, incident_id=inc["id"], source_run_id=r["id"],
                                  note=f"from incident {inc['id'][:8]}: {inc['title']}")
        _merge_context(cid, extra)
        if reproduce_check:
            rep = reproduce(cid, symptom, repro_repeats)
            _merge_context(cid, {"reproduction": rep})
            if rep["reproduced"] == 0:
                case_store.retire(cid, f"did not reproduce the incident's failure in {rep['repeats']} reruns "
                                       f"on version {rep['version']}")
                continue
        new_ids.append(cid)
        for v in range(1, variants + 1):
            vt = paraphrase_task(task, v)
            vid = case_store.add_case(inc["agent"], vt, set_name="regression", status="quarantined",
                                      rubric=rubric, incident_id=inc["id"], source_run_id=r["id"],
                                      variant_of=cid, note=f"paraphrased variant {v} of {cid}")
            _merge_context(vid, {**extra, "paraphrase": v})
            new_ids.append(vid)
        budget -= 1
        if budget <= 0:
            break
    return new_ids


def _merge_context(case_id: str, extra: dict[str, Any]) -> None:
    with db.engine().begin() as c:
        row = c.execute(select(T.c.context).where(T.c.id == case_id)).first()
        ctx = dict(row[0] or {}) if row else {}
        ctx.update(extra)
        c.execute(T.update().where(T.c.id == case_id).values(context=ctx))


# ---------------------------------------------------------------------------------------
# Confirm (human review), variants follow their case
# ---------------------------------------------------------------------------------------
def confirm(case_ids: str | list[str], *, seed: int | None = None) -> dict[str, str]:
    """Confirm quarantined cases (evals.cases.confirm does the random holdout split), then
    move each confirmed case's paraphrased variants into the same set. Confirming a variant
    confirms its case. Returns {case_id: set} for every case touched."""
    ids = [case_ids] if isinstance(case_ids, str) else list(case_ids)
    parents: list[str] = []
    for cid in ids:
        case = case_store.get(cid)
        if case is None:
            raise KeyError(f"unknown case {cid}")
        pid = case.get("variant_of") or cid
        if pid not in parents:
            parents.append(pid)
    out = case_store.confirm(parents, seed=seed)
    with db.engine().begin() as c:
        for pid in parents:
            parent = c.execute(select(T).where(T.c.id == pid)).mappings().first()
            for v in c.execute(select(T).where(T.c.variant_of == pid)).mappings().all():
                if v["status"] != "quarantined" and v["set"] == parent["set"]:
                    out[v["id"]] = v["set"]
                    continue
                if v["status"] == "retired":
                    continue
                ctx = dict(v["context"] or {})
                ctx["placement"] = {**((parent["context"] or {}).get("placement") or {}), "follows": pid}
                c.execute(T.update().where(T.c.id == v["id"]).values(status=parent["status"], set=parent["set"],
                                                                     context=ctx))
                out[v["id"]] = parent["set"]
    return out
