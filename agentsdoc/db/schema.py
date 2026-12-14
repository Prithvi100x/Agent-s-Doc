"""Database schema. Works on Postgres (default) and SQLite (tests, no-Docker mode).

Every stage of the self-healing loop writes a row here, so any fix can be traced
back to the failure that started it:
chaos_events -> runs -> incidents -> eval_cases -> fix_proposals -> approvals -> releases
"""
from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)

metadata = MetaData()

# A snapshot of the versioned config (prompts, routing, guardrails). id = content hash.
config_versions = Table(
    "config_versions", metadata,
    Column("id", String(40), primary_key=True),
    Column("parent_id", String(40), nullable=True),
    Column("files", JSON, nullable=False),          # {relative_path: text}
    Column("code_commit", String(64), nullable=True),
    Column("note", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

runs = Table(
    "runs", metadata,
    Column("id", String(32), primary_key=True),
    Column("agent", String(64), nullable=False, index=True),
    Column("version", String(40), nullable=True, index=True),
    Column("task_type", String(64), nullable=True, index=True),
    Column("task_id", String(128), nullable=True, index=True),
    Column("task_input", JSON, nullable=True),
    Column("status", String(16), nullable=False, default="running"),   # running|success|failed|error
    Column("error_type", String(128), nullable=True),
    Column("error", Text, nullable=True),
    Column("output", Text, nullable=True),
    Column("checks", JSON, nullable=True),          # {name: {"passed": bool, "detail": str}}
    Column("cost_usd", Float, nullable=False, default=0.0),
    Column("input_tokens", Integer, nullable=False, default=0),
    Column("output_tokens", Integer, nullable=False, default=0),
    Column("latency_ms", Float, nullable=True),
    Column("steps", Integer, nullable=False, default=0),
    Column("trace_id", String(32), nullable=True),
    Column("source", String(16), nullable=False, default="real"),       # real|replay|chaos|eval|traffic
    Column("arm", String(16), nullable=True),       # baseline|canary|shadow
    Column("user_label", String(16), nullable=True),  # "bad" when marked by hand
    Column("user_note", Text, nullable=True),
    Column("judge_score", Float, nullable=True),
    Column("started_at", DateTime(timezone=True), nullable=False, index=True),
    Column("ended_at", DateTime(timezone=True), nullable=True),
)

llm_calls = Table(
    "llm_calls", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(32), nullable=True, index=True),
    Column("version", String(40), nullable=True),
    Column("task_type", String(64), nullable=True),
    Column("requested_model", String(128), nullable=True),
    Column("model", String(128), nullable=False),     # resolved alias, e.g. "small"
    Column("provider_model", String(128), nullable=True),
    Column("route_reason", String(256), nullable=True),
    Column("input_tokens", Integer, nullable=False, default=0),
    Column("output_tokens", Integer, nullable=False, default=0),
    Column("cost_usd", Float, nullable=False, default=0.0),
    Column("latency_ms", Float, nullable=False, default=0.0),
    Column("status", String(16), nullable=False, default="ok"),
    Column("error", Text, nullable=True),
    Column("fallback_used", Boolean, nullable=False, default=False),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
)

tool_calls = Table(
    "tool_calls", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(32), nullable=True, index=True),
    Column("step", Integer, nullable=False, default=0),
    Column("tool", String(128), nullable=False),
    Column("args", JSON, nullable=True),
    Column("status", String(16), nullable=False),   # ok|error|blocked
    Column("error", Text, nullable=True),
    Column("output_preview", Text, nullable=True),
    Column("latency_ms", Float, nullable=False, default=0.0),
    Column("chaos_event_id", String(32), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

incidents = Table(
    "incidents", metadata,
    Column("id", String(32), primary_key=True),
    Column("fingerprint", String(64), nullable=False, unique=True),
    Column("agent", String(64), nullable=False),
    Column("task_type", String(64), nullable=True),
    Column("signal", String(32), nullable=False),   # crash|bad_answer|spike|user
    Column("title", Text, nullable=False),
    Column("details", JSON, nullable=True),
    Column("status", String(16), nullable=False, default="open"),  # open|fixing|fixed|ignored
    Column("run_count", Integer, nullable=False, default=0),
    Column("first_seen", DateTime(timezone=True), nullable=False),
    Column("last_seen", DateTime(timezone=True), nullable=False),
)

incident_runs = Table(
    "incident_runs", metadata,
    Column("incident_id", String(32), ForeignKey("incidents.id"), primary_key=True),
    Column("run_id", String(32), primary_key=True),
)

eval_cases = Table(
    "eval_cases", metadata,
    Column("id", String(64), primary_key=True),
    Column("agent", String(64), nullable=False, index=True),
    Column("task_type", String(64), nullable=True),
    Column("input", JSON, nullable=False),
    Column("context", JSON, nullable=True),
    Column("checks", JSON, nullable=False),         # list of program-check specs
    Column("rubric", Text, nullable=True),          # LLM-judge rubric, only when no program check exists
    Column("set", String(16), nullable=False),      # golden|regression|holdout|adversarial|smoke
    Column("status", String(16), nullable=False, default="active"),  # quarantined|active|retired
    Column("retired_reason", Text, nullable=True),
    Column("incident_id", String(32), nullable=True),
    Column("source_run_id", String(32), nullable=True),
    Column("variant_of", String(64), nullable=True),  # paraphrased variant of another case
    Column("created_at", DateTime(timezone=True), nullable=False),
)

eval_results = Table(
    "eval_results", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("eval_run_id", String(32), nullable=False, index=True),
    Column("case_id", String(64), nullable=False, index=True),
    Column("version", String(40), nullable=False, index=True),
    Column("repeat", Integer, nullable=False, default=0),
    Column("passed", Boolean, nullable=False),
    Column("check_results", JSON, nullable=True),
    Column("judge_score", Float, nullable=True),
    Column("cost_usd", Float, nullable=False, default=0.0),
    Column("latency_ms", Float, nullable=False, default=0.0),
    Column("run_id", String(32), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

fix_proposals = Table(
    "fix_proposals", metadata,
    Column("id", String(32), primary_key=True),
    Column("incident_id", String(32), nullable=False, index=True),
    Column("type", String(16), nullable=False),     # config|prompt|guardrail|code
    Column("cause", Text, nullable=False),
    Column("diff", JSON, nullable=False),           # {relative_path: new_text} for config/prompt/guardrail; unified diff for code
    Column("expected_effect", Text, nullable=True),
    Column("risk", String(16), nullable=False),     # low|medium|high
    Column("base_version", String(40), nullable=True),
    Column("candidate_version", String(40), nullable=True),
    Column("status", String(16), nullable=False, default="proposed"),
    # proposed|gate_passed|gate_failed|approved|rejected|released|rolled_back
    Column("gate_verdict", String(8), nullable=True),
    Column("gate_reasons", JSON, nullable=True),
    Column("gate_scores", JSON, nullable=True),
    Column("needs_approval", Boolean, nullable=True),
    Column("pr_url", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

approvals = Table(
    "approvals", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("proposal_id", String(32), nullable=False, index=True),
    Column("decision", String(16), nullable=False),  # approve|reject
    Column("decided_by", String(128), nullable=False),
    Column("reason", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

releases = Table(
    "releases", metadata,
    Column("id", String(32), primary_key=True),
    Column("agent", String(64), nullable=False, index=True),
    Column("proposal_id", String(32), nullable=True),
    Column("baseline_version", String(40), nullable=False),
    Column("candidate_version", String(40), nullable=False),
    Column("canary_percent", Integer, nullable=False, default=0),
    Column("status", String(16), nullable=False, default="active"),  # active|promoted|rolled_back|aborted
    Column("step_history", JSON, nullable=True),
    Column("metrics_snapshot", JSON, nullable=True),
    Column("outcome_reason", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

# Which config version is live for each agent (what 100% of traffic gets outside a canary).
active_versions = Table(
    "active_versions", metadata,
    Column("agent", String(64), primary_key=True),
    Column("version", String(40), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

chaos_events = Table(
    "chaos_events", metadata,
    Column("id", String(32), primary_key=True),
    Column("fault", String(64), nullable=False),     # truncate_output|slow_tool|flaky_tool|malformed_output|weak_model|vague_prompt|inject_doc|loop_bait
    Column("target", String(128), nullable=False),   # e.g. "fixit:run_tests" or "helpdesk:*"
    Column("params", JSON, nullable=True),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("ends_at", DateTime(timezone=True), nullable=True),
    Column("stopped_at", DateTime(timezone=True), nullable=True),
    Column("caught", Boolean, nullable=True),
    Column("caught_incident_id", String(32), nullable=True),
    Column("caught_at", DateTime(timezone=True), nullable=True),
)

# Hand labels used to calibrate the LLM judge.
judge_labels = Table(
    "judge_labels", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("item_id", String(64), nullable=False),
    Column("human_pass", Boolean, nullable=False),
    Column("judge_score", Float, nullable=True),
    Column("judge_model", String(128), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("item_id", name="uq_judge_item"),
)

# Small key-value store for gate thresholds and other protected settings.
settings_kv = Table(
    "settings_kv", metadata,
    Column("key", String(128), primary_key=True),
    Column("value", JSON, nullable=False),
)

# Durable runs (agentsdoc.durable): links a DBOS workflow to the Agent’s Doc run it executes.
# The workflow's checkpoints live in DBOS's own tables (schema "dbos" on Postgres).
durable_runs = Table(
    "durable_runs", metadata,
    Column("workflow_id", String(128), primary_key=True),
    Column("run_id", String(32), nullable=False, index=True),
    Column("agent", String(64), nullable=False),
    Column("task_id", String(128), nullable=True),
    Column("status", String(16), nullable=False, default="running"),   # running|success|failed|error
    Column("resumes", Integer, nullable=False, default=0),             # times recovered after a crash
    Column("replayed_steps", Integer, nullable=False, default=0),      # checkpointed steps replayed on resume
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("last_resumed_at", DateTime(timezone=True), nullable=True),
    Column("ended_at", DateTime(timezone=True), nullable=True),
)

# Router training data (router v2): the request features the gateway saw when it routed a
# model="auto" call inside a run, and the model it chose. Joined to runs.status by run_id to
# learn which calls the small model can handle (agentsdoc router train).
route_features = Table(
    "route_features", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(32), nullable=False, index=True),
    Column("task_type", String(64), nullable=True),
    Column("model", String(128), nullable=False),
    Column("route_reason", String(256), nullable=True),
    Column("features", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

# Tables the investigator must never write (enforced with a separate Postgres role).
PROTECTED_TABLES = ["eval_cases", "eval_results", "settings_kv", "approvals", "releases", "active_versions"]
