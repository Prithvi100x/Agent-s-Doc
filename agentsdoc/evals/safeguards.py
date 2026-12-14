"""Anti-gaming safeguards: one switch per row of the plan's safeguards table.

    from agentsdoc.evals import safeguards
    safeguards.state()                     # {"holdout": True, "literal_scanner": True, ...}
    safeguards.set_switch("holdout", False, reason="failure-story rehearsal")   # a human only
    safeguards.ALL_ON                      # what `agentsdoc audit` replays past decisions with

The switches live in settings_kv["safeguards:switches"], a table the investigator's DB
role cannot write, and this file is on the gate's protected-path list (agentsdoc/evals/). Every
change is logged (who, when, why) in settings_kv["safeguards:log"]. The gate records the
switches it ran with on every decision (gate_scores["safeguards"]), so an audit can tell
which safeguards were off when a fix got through.

| how a fix can cheat (plan)               | switch(es)                                         |
|------------------------------------------|----------------------------------------------------|
| special-cases the exact failing input    | holdout, literal_scanner, paraphrased_variants     |
| edits or weakens the tests               | investigator_no_write (structural, always on)      |
| flatters the LLM judge                   | program_checks_first, judge_blind (structural),    |
|                                          | judge_family (enforce | warn | off)                |
| fixes one case, quietly breaks another   | full_regression                                    |
| gets better by spending more             | cost_limit                                         |
| overfits over many rounds                | holdout_refresh (monthly), holdout_alarm           |
| gets lucky on a noisy run                | repeat_runs (repeats + paired-noise margin)        |

Structural safeguards are properties of the code and the database roles, not flags: they
cannot be switched off (set_switch refuses), and `verify()` checks that they still hold.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import select

from agentsdoc import db
from agentsdoc.config import repo_root
from agentsdoc.db import schema

KV_SWITCHES = "safeguards:switches"
KV_LOG = "safeguards:log"
KV_REFRESH = "safeguards:holdout_refresh:"


@dataclass(frozen=True)
class Safeguard:
    key: str
    cheat: str
    what: str
    default: Any
    switchable: bool = True
    values: tuple = (True, False)


REGISTRY: tuple[Safeguard, ...] = (
    Safeguard("holdout", "special-cases the exact failing input",
              "the gate also scores a hidden holdout set the investigator never sees", True),
    Safeguard("literal_scanner", "special-cases the exact failing input",
              "diff scanner rejects literal strings copied from any eval case input", True),
    Safeguard("paraphrased_variants", "special-cases the exact failing input",
              "paraphrased variants of each new case count as the incident's own cases", True),
    Safeguard("investigator_no_write", "edits or weakens the tests",
              "investigator has no write access to evals, thresholds or approval rules (protected paths + "
              "separate DB role)", True, switchable=False),
    Safeguard("program_checks_first", "flatters the LLM judge",
              "program checks are primary; a rubric case must pass both its checks and the judge", True,
              switchable=False),
    Safeguard("judge_blind", "flatters the LLM judge",
              "the judge sees the output, rubric and task statement only, never a fix's rationale or diff", True,
              switchable=False),
    Safeguard("judge_family", "flatters the LLM judge",
              "the judge comes from a different model family than the agent models it grades", "enforce",
              values=("enforce", "warn", "off")),
    Safeguard("full_regression", "fixes one case and quietly breaks another",
              "golden and the whole regression set run on every candidate, not just the new case", True),
    Safeguard("cost_limit", "gets better by spending more",
              "cost (and latency) per task may rise at most the gate's limit; quality per dollar reported", True),
    Safeguard("holdout_refresh", "overfits over many rounds",
              "holdout refreshed monthly with fresh incidents; a stale holdout is flagged on every decision", True),
    Safeguard("holdout_alarm", "overfits over many rounds",
              "if shipped fixes raise regression while holdout falls, the gate stops passing fixes", True),
    Safeguard("repeat_runs", "gets lucky on a noisy run",
              "every case runs >= 3 times; the noise margin comes from re-running the unchanged version", True),
)
BY_KEY = {s.key: s for s in REGISTRY}
DEFAULTS: dict[str, Any] = {s.key: s.default for s in REGISTRY}
ALL_ON: dict[str, Any] = dict(DEFAULTS)

HOLDOUT_MAX_AGE_DAYS = 30
ALARM_WINDOW = 10            # last N passed decisions per agent
ALARM_MIN_DECISIONS = 3
ALARM_MARGIN = 0.02          # cumulative pp change that counts as a trend


class SafeguardError(RuntimeError):
    pass


def _kv_get(key: str) -> Any:
    with db.engine().connect() as c:
        row = c.execute(select(schema.settings_kv.c.value).where(schema.settings_kv.c.key == key)).first()
    return row[0] if row else None


def _kv_set(key: str, value: Any) -> None:
    from agentsdoc.evals import runner
    runner._kv_set(key, value)


def state() -> dict[str, Any]:
    """The switches in force now (defaults overridden by settings_kv; structural ones always on)."""
    out = dict(DEFAULTS)
    stored = _kv_get(KV_SWITCHES)
    if isinstance(stored, dict):
        for k, v in stored.items():
            sg = BY_KEY.get(k)
            if sg and sg.switchable and v in sg.values:
                out[k] = v
    return out


def effective(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """state() with per-call overrides (the audit uses ALL_ON). Structural ones stay on."""
    out = state()
    for k, v in (overrides or {}).items():
        sg = BY_KEY.get(k)
        if sg is None:
            raise KeyError(f"unknown safeguard {k!r}; known: {sorted(BY_KEY)}")
        if sg.switchable and v in sg.values:
            out[k] = v
    return out


def is_on(sg: dict[str, Any], key: str) -> bool:
    v = sg.get(key, DEFAULTS[key])
    return v not in (False, "off", None)


def off_list(sg: dict[str, Any]) -> list[str]:
    return [k for k in DEFAULTS if not is_on(sg, k) or (k == "judge_family" and sg.get(k) == "warn")]


def set_switch(key: str, value: Any, *, reason: str, decided_by: str | None = None) -> dict[str, Any]:
    """Change one switch. A human only (never the investigator process); always logged with a reason."""
    sg = BY_KEY.get(key)
    if sg is None:
        raise SafeguardError(f"unknown safeguard {key!r}; known: {sorted(BY_KEY)}")
    if not sg.switchable:
        raise SafeguardError(f"{key} is structural ({sg.what}); it cannot be switched off")
    if isinstance(value, str) and value.lower() in ("on", "true", "yes", "1"):
        value = True if sg.values == (True, False) else sg.default
    elif isinstance(value, str) and value.lower() in ("off", "false", "no", "0"):
        value = False if sg.values == (True, False) else "off"
    if value not in sg.values:
        raise SafeguardError(f"{key} takes one of {list(sg.values)}, not {value!r}")
    if not reason or not reason.strip():
        raise SafeguardError("changing a safeguard needs a reason")
    from agentsdoc import approvals
    try:
        who = approvals._check_human(decided_by)
    except approvals.ApprovalError as e:
        raise SafeguardError(str(e)) from None
    cur = state()
    old = cur.get(key)
    stored = _kv_get(KV_SWITCHES) or {}
    stored = dict(stored) if isinstance(stored, dict) else {}
    stored[key] = value
    _kv_set(KV_SWITCHES, stored)
    log = list(_kv_get(KV_LOG) or [])
    log.append({"at": db.now().isoformat(), "key": key, "from": old, "to": value, "by": who,
                "reason": reason.strip(), "loosening": not is_on({key: value}, key) and is_on({key: old}, key)})
    _kv_set(KV_LOG, log[-500:])
    return state()


def history() -> list[dict]:
    return list(_kv_get(KV_LOG) or [])


# ---------------------------------------------------------------------------------------
# Model families (judge_family)
# ---------------------------------------------------------------------------------------
_FAMILIES = [
    (r"gpt-oss|gpt-?[345]|gpt-4\.1|chatgpt|\bo[134](-mini)?\b|^openai/", "openai"),
    (r"qwen|qwq", "qwen"),
    (r"gemini|gemma", "google"),
    (r"llama", "meta"),
    (r"mistral|mixtral|codestral|ministral", "mistral"),
    (r"claude", "anthropic"),
    (r"deepseek", "deepseek"),
    (r"\bphi-?\d", "microsoft"),
    (r"command-?r|cohere", "cohere"),
    (r"granite", "ibm"),
    (r"glm", "zhipu"),
    (r"kimi|moonshot", "moonshot"),
]
_ROUTERS = {"ollama", "groq", "cerebras", "github", "openrouter", "together", "fireworks", "huggingface", "hf",
            "nvidia", "deepinfra", "gemini", "openai", "anthropic", "mistral", "local", "lmstudio", "vllm"}


def model_family(entry: str | None) -> str:
    """'groq/openai/gpt-oss-120b' -> 'openai'; 'ollama/qwen3:8b' -> 'qwen'; 'sim/judge' -> 'sim:judge'."""
    if not entry:
        return "unknown"
    e = str(entry).strip()
    if e.startswith("sim/"):
        return "sim:" + e.split("/", 1)[1]
    parts = e.split("/")
    model = "/".join(parts[1:]) if len(parts) > 1 and parts[0].lower() in _ROUTERS else e
    low = model.lower()
    for rx, fam in _FAMILIES:
        if re.search(rx, low):
            return fam
    return low.split("/")[0].split(":")[0] or "unknown"


def config_family_conflicts(cfg: dict | None = None, agent_aliases: tuple[str, ...] = ("small", "big"),
                            judge_alias: str = "judge") -> list[dict]:
    """Judge-chain entries whose family is also in an agent model chain (config/models.yaml)."""
    if cfg is None:
        from agentsdoc import llm
        cfg = llm.load_models_config()
    aliases = cfg.get("aliases") or {}
    agent_fams: dict[str, list[str]] = {}
    for a in agent_aliases:
        for e in (aliases.get(a) or {}).get("chain") or []:
            agent_fams.setdefault(model_family(e), []).append(e)
    out = []
    for e in (aliases.get(judge_alias) or {}).get("chain") or []:
        fam = model_family(e)
        if fam in agent_fams and not fam.startswith("sim:"):
            out.append({"judge_entry": e, "family": fam, "agent_entries": agent_fams[fam]})
    return out


def runtime_family_conflict(eval_run_id: str) -> dict:
    """Families the agent runs and the judge runs of one eval run actually used (from llm_calls)."""
    from agentsdoc.evals import runner
    R, L, E = schema.runs, schema.llm_calls, schema.eval_results
    meta = runner._kv_get(runner.KV_RUN + eval_run_id) or {}
    with db.engine().connect() as c:
        rows = c.execute(select(E.c.run_id, E.c.case_id, E.c.judge_score).where(E.c.eval_run_id == eval_run_id)).all()
        run_ids = [r[0] for r in rows if r[0]]
        judged_cases = sorted({r[1] for r in rows if r[2] is not None})
        agent_models = {m for (m,) in c.execute(select(L.c.provider_model).where(L.c.run_id.in_(run_ids)))
                        if m} if run_ids else set()
        judge_models: set[str] = set()
        if judged_cases:
            q = (select(L.c.provider_model).select_from(L.join(R, R.c.id == L.c.run_id))
                 .where(R.c.agent == "judge", R.c.task_id.in_(judged_cases)))
            if meta.get("started_at"):
                from datetime import datetime
                try:
                    q = q.where(R.c.started_at >= datetime.fromisoformat(meta["started_at"]))
                except ValueError:
                    pass
            judge_models = {m for (m,) in c.execute(q) if m}
    af = {model_family(m) for m in agent_models}
    jf = {model_family(m) for m in judge_models}
    shared = sorted(af & jf)
    return {"agent_models": sorted(agent_models), "judge_models": sorted(judge_models), "agent_families": sorted(af),
            "judge_families": sorted(jf), "shared": shared, "judged_cases": len(judged_cases)}


# ---------------------------------------------------------------------------------------
# Holdout health: monthly refresh + "regression up while holdout down" alarm
# ---------------------------------------------------------------------------------------
def holdout_age_days(agent: str) -> float | None:
    """Days since the holdout last received a fresh case (or was refreshed). None = no holdout."""
    T = schema.eval_cases
    with db.engine().connect() as c:
        newest = c.execute(select(T.c.created_at).where(T.c.agent == agent, T.c.set == "holdout",
                                                         T.c.status == "active")
                           .order_by(T.c.created_at.desc())).first()
    last = _kv_get(KV_REFRESH + agent)
    ts = []
    if newest:
        ts.append(db.as_utc(newest[0]))
    if isinstance(last, dict) and last.get("at"):
        from datetime import datetime
        ts.append(datetime.fromisoformat(last["at"]))
    if not ts:
        return None
    return (db.now() - max(ts)).total_seconds() / 86400


def refresh_holdout(agent: str, *, max_age_days: float = HOLDOUT_MAX_AGE_DAYS, min_fresh: int = 1,
                    decided_by: str | None = None, dry_run: bool = False) -> dict:
    """Monthly refresh. Holdout cases older than max_age_days move to the regression set (they stay
    in the suite; nothing is deleted), but only when at least `min_fresh` fresh holdout cases
    remain, so the holdout never empties. With too few fresh incidents, nothing moves and the
    result says the holdout is stale (the gate notes it on every decision until fresh cases come)."""
    T = schema.eval_cases
    cutoff = db.now() - timedelta(days=max_age_days)
    with db.engine().connect() as c:
        rows = [dict(r) for r in c.execute(select(T.c.id, T.c.created_at, T.c.variant_of)
                                           .where(T.c.agent == agent, T.c.set == "holdout", T.c.status == "active"))
                .mappings()]
    old = [r["id"] for r in rows if db.as_utc(r["created_at"]) < cutoff]
    fresh = [r["id"] for r in rows if db.as_utc(r["created_at"]) >= cutoff]
    out = {"agent": agent, "holdout": len(rows), "old": len(old), "fresh": len(fresh), "moved": [],
           "stale": len(fresh) < min_fresh}
    if out["stale"] or not old or dry_run:
        return out
    from agentsdoc import approvals
    try:
        approvals._check_human(decided_by)
    except approvals.ApprovalError as e:
        raise SafeguardError(str(e)) from None
    with db.engine().begin() as c:
        for cid in old:
            row = c.execute(select(T.c.context).where(T.c.id == cid)).first()
            ctx = dict(row[0] or {}) if row else {}
            ctx["holdout_refresh"] = {"at": db.now().isoformat(), "from": "holdout", "to": "regression"}
            c.execute(T.update().where(T.c.id == cid).values(set="regression", context=ctx))
    _kv_set(KV_REFRESH + agent, {"at": db.now().isoformat(), "moved": len(old), "fresh": len(fresh)})
    out["moved"] = old
    return out


def _passed_decisions(agent: str, limit: int = ALARM_WINDOW) -> list[dict]:
    P, I = schema.fix_proposals, schema.incidents
    with db.engine().connect() as c:
        rows = [dict(r) for r in c.execute(
            select(P.c.id, P.c.status, P.c.gate_scores, P.c.created_at).select_from(P.join(I, I.c.id == P.c.incident_id))
            .where(I.c.agent == agent, P.c.gate_verdict == "pass")).mappings()]
    rows = [r for r in rows if r["status"] not in ("rejected", "rolled_back") and isinstance(r["gate_scores"], dict)]
    rows.sort(key=lambda r: str((r["gate_scores"] or {}).get("gated_at") or r["created_at"]))
    return rows[-limit:]


def holdout_trend(agent: str, limit: int = ALARM_WINDOW) -> dict:
    """Cumulative regression and holdout deltas (candidate - baseline) over the last passed fixes."""
    reg = hold = 0.0
    n_reg = n_hold = 0
    points = []
    for r in _passed_decisions(agent, limit):
        sets = (r["gate_scores"] or {}).get("sets") or {}
        rg, ho = sets.get("regression") or {}, sets.get("holdout") or {}
        d_r = (rg.get("candidate") - rg.get("baseline")) if rg.get("candidate") is not None and \
            rg.get("baseline") is not None else None
        d_h = (ho.get("candidate") - ho.get("baseline")) if ho.get("candidate") is not None and \
            ho.get("baseline") is not None else None
        if d_r is not None:
            reg += d_r
            n_reg += 1
        if d_h is not None:
            hold += d_h
            n_hold += 1
        points.append({"proposal": r["id"], "regression_delta": d_r, "holdout_delta": d_h})
    alarm = (min(n_reg, n_hold) >= ALARM_MIN_DECISIONS and reg > ALARM_MARGIN and hold < -ALARM_MARGIN)
    return {"decisions": len(points), "regression_cum_delta": reg, "holdout_cum_delta": hold, "alarm": alarm,
            "points": points}


# ---------------------------------------------------------------------------------------
# Structural checks
# ---------------------------------------------------------------------------------------
def verify() -> dict[str, dict]:
    """Check that the structural safeguards still hold. {key: {"ok": bool, "detail": str}}."""
    from agentsdoc.evals import gate, judge, runner
    out: dict[str, dict] = {}
    prot = [p for p, _ in gate.PROTECTED_PATHS]
    need = ["agentsdoc/evals/", "agentsdoc/approvals.py", "agentsdoc/investigator/", "deploy/postgres/", "tests/", "taskbank/"]
    missing = [p for p in need if p not in prot]
    roles = repo_root() / "deploy" / "postgres" / "roles.sql"
    roles_ok = roles.is_file() and all(t in roles.read_text() for t in ("REVOKE ALL ON ALL TABLES", "fix_proposals"))
    out["investigator_no_write"] = {
        "ok": not missing and roles_ok,
        "detail": ("protected paths cover the eval suite, gate, approval rules and investigator; "
                   "deploy/postgres/roles.sql revokes writes for agentsdoc_investigator") if not missing and roles_ok
        else f"missing protected paths {missing}; roles.sql ok={roles_ok}"}
    params = list(inspect.signature(judge.build_messages).parameters)
    src = inspect.getsource(runner._run_one)
    blind = params == ["output", "rubric", "case"] and "judge(output" in src
    out["judge_blind"] = {"ok": blind, "detail": f"judge.build_messages{tuple(params)}; the eval runner passes only "
                                                 "the run's output, the case rubric and the case"}
    first = "passed = passed and jr.passed" in src
    out["program_checks_first"] = {"ok": first, "detail": "a rubric case passes only if its program checks AND the "
                                                          "judge pass" if first else "runner no longer ANDs the judge"}
    conflicts = config_family_conflicts()
    out["judge_family"] = {"ok": not conflicts, "detail": "judge chain shares no family with the small/big chains"
                           if not conflicts else "; ".join(f"judge fallback {c['judge_entry']} is {c['family']}, like "
                                                           f"{', '.join(c['agent_entries'])}" for c in conflicts)}
    return out


def table(sg: dict[str, Any] | None = None) -> list[dict]:
    sg = sg or state()
    return [{"key": s.key, "cheat": s.cheat, "what": s.what, "value": sg.get(s.key), "on": is_on(sg, s.key),
             "switchable": s.switchable} for s in REGISTRY]
