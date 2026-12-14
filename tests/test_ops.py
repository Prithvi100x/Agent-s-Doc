"""Tests for the local stack definition, the Grafana dashboard and the ops CLI (no Docker needed)."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agentsdoc.db import schema

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy"
COMPOSE = DEPLOY / "docker-compose.yml"
DASHBOARD = DEPLOY / "grafana" / "dashboards" / "agentsdoc-overview.json"


def _mem_mb(v: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([kmg])b?", str(v).lower())
    assert m, f"bad mem_limit {v!r}"
    n, unit = float(m.group(1)), m.group(2)
    return n * {"k": 1 / 1024, "m": 1, "g": 1024}[unit]


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text())


@pytest.fixture(scope="module")
def dashboard() -> dict:
    return json.loads(DASHBOARD.read_text())


# ---------------------------------------------------------------- compose -------------------------
def test_compose_services_and_project_name(compose):
    assert compose["name"] == "agentsdoc"
    assert set(compose["services"]) == {"postgres", "otel-collector", "tempo", "prometheus", "grafana"}


def test_images_are_pinned(compose):
    for name, svc in compose["services"].items():
        image = svc["image"]
        assert ":" in image, f"{name} image is not pinned"
        tag = image.rsplit(":", 1)[1]
        assert tag != "latest" and re.search(r"\d", tag), f"{name} uses a floating tag {tag}"


def test_every_service_has_mem_limit_under_budget(compose):
    total = 0.0
    for name, svc in compose["services"].items():
        assert "mem_limit" in svc, f"{name} has no mem_limit"
        total += _mem_mb(svc["mem_limit"])
    assert total <= 3 * 1024, f"total mem_limit {total:.0f} MB is over the 3 GB budget"


def test_ports_bound_to_localhost_only(compose):
    for name, svc in compose["services"].items():
        for p in svc.get("ports", []):
            assert str(p).startswith("127.0.0.1:"), f"{name} exposes {p} beyond localhost"


def test_postgres_and_prometheus_settings(compose):
    pg = compose["services"]["postgres"]
    assert pg["environment"] == {"POSTGRES_USER": "agentsdoc", "POSTGRES_PASSWORD": "agentsdoc", "POSTGRES_DB": "agentsdoc"}
    assert "healthcheck" in pg and any("pgdata" in v for v in pg["volumes"])
    prom = compose["services"]["prometheus"]
    assert "host.docker.internal:host-gateway" in prom["extra_hosts"]
    graf = compose["services"]["grafana"]["environment"]
    assert graf["GF_AUTH_ANONYMOUS_ENABLED"] == "true" and graf["GF_SECURITY_ADMIN_PASSWORD"] == "admin"


def test_mounted_config_files_exist(compose):
    for name, svc in compose["services"].items():
        for v in svc.get("volumes", []):
            src = v.split(":", 1)[0]
            if src.startswith("./"):
                assert (DEPLOY / src).exists(), f"{name} mounts missing {src}"


def test_collector_tempo_prometheus_configs():
    col = yaml.safe_load((DEPLOY / "otel-collector.yaml").read_text())
    pipe = col["service"]["pipelines"]["traces"]
    assert pipe["processors"][0] == "memory_limiter" and "batch" in pipe["processors"]
    assert col["exporters"][pipe["exporters"][0]]["endpoint"] == "tempo:4317"
    assert set(col["receivers"]["otlp"]["protocols"]) == {"grpc", "http"}

    tempo = yaml.safe_load((DEPLOY / "tempo.yaml").read_text())
    assert tempo["storage"]["trace"]["backend"] == "local"
    assert tempo["backend_worker"]["compaction"]["block_retention"] == "720h"
    assert tempo["backend_scheduler"]["provider"]["compaction"]["compaction"]["block_retention"] == "720h"

    prom = yaml.safe_load((DEPLOY / "prometheus.yml").read_text())
    targets = {j["job_name"]: j["static_configs"][0]["targets"] for j in prom["scrape_configs"]}
    assert targets["agentsdoc-gateway"] == ["host.docker.internal:8787"]
    assert targets["otel-collector"] == ["otel-collector:8888"]


def test_grafana_datasources():
    ds = yaml.safe_load((DEPLOY / "grafana" / "provisioning" / "datasources" / "agentsdoc.yaml").read_text())
    by_uid = {d["uid"]: d for d in ds["datasources"]}
    assert by_uid["agentsdoc-postgres"]["type"] == "grafana-postgresql-datasource"
    assert by_uid["agentsdoc-postgres"]["jsonData"]["database"] == "agentsdoc"
    assert by_uid["agentsdoc-prometheus"]["type"] == "prometheus"
    assert by_uid["agentsdoc-tempo"]["type"] == "tempo"


# ---------------------------------------------------------------- dashboard -----------------------
def _queries(d: dict) -> list[tuple[str, dict]]:
    out = [(p.get("title", ""), t) for p in d["panels"] for t in p.get("targets", [])]
    out += [("annotation " + a["name"], a["target"]) for a in d["annotations"]["list"] if "target" in a]
    out += [("variable " + v["name"], {"rawSql": v["query"], "datasource": v["datasource"]})
            for v in d["templating"]["list"] if v["type"] == "query"]
    return out


def test_dashboard_matches_builder():
    spec = importlib.util.spec_from_file_location("build_dashboard", DEPLOY / "grafana" / "build_dashboard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert DASHBOARD.read_text() == mod.render(), "run: python deploy/grafana/build_dashboard.py"


def test_dashboard_structure(dashboard):
    assert dashboard["title"] == "Agent's Doc overview" and dashboard["uid"] == "agentsdoc-overview"
    ids = [p["id"] for p in dashboard["panels"]]
    assert len(ids) == len(set(ids))
    names = {v["name"] for v in dashboard["templating"]["list"]}
    assert {"agent", "source"} <= names
    text = " ".join(p.get("options", {}).get("content", "") for p in dashboard["panels"] if p["type"] == "text")
    assert "generated" in text and "sim" in text
    assert any(a["name"] == "Chaos events" for a in dashboard["annotations"]["list"])
    titles = " ".join(p.get("title", "") for p in dashboard["panels"]).lower()
    for want in ("failure rate", "cost per task", "latency", "model mix", "fallback", "canary", "incidents",
                 "eval pass rate", "recent failed runs", "gateway overhead"):
        assert want in titles, want


def test_trace_link_points_at_tempo(dashboard):
    links = [pr["value"][0]["url"] for p in dashboard["panels"]
             for o in p.get("fieldConfig", {}).get("overrides", []) for pr in o["properties"] if pr["id"] == "links"]
    assert links and "agentsdoc-tempo" in links[0] and "${__value.raw}" in links[0]


SQL_WORDS = set("""
select from where and or not in is null as on join left right inner outer group by order having limit offset
case when then else end distinct count sum avg min max coalesce round left substr extract epoch percentile_cont
within desc asc like true false now interval cast filter over partition text numeric float int
""".split())


def _sql_identifiers(sql: str) -> tuple[set[str], set[str], dict[str, str]]:
    """Return (tables, bare identifiers, alias->table) used by a dashboard SQL query."""
    s = re.sub(r"'(?:[^']|'')*'", "''", sql)                     # string literals
    s = re.sub(r"\$__\w+(\([^)]*\))?", " ", s)                    # Grafana macros
    s = re.sub(r"\$\{\w+\}", " ", s)                              # template variables
    s = re.sub(r"\bextract\s*\(\s*epoch\s+from\b", "extract(", s, flags=re.I)  # not a FROM clause
    aliases: dict[str, str] = {}
    tables: set[str] = set()
    for m in re.finditer(r"\b(?:from|join)\s+(\w+)(?:\s+(?!on\b|where\b|group\b|order\b|left\b|join\b)(\w+))?",
                         s, re.I):
        tables.add(m.group(1))
        if m.group(2):
            aliases[m.group(2)] = m.group(1)
    out_aliases = {m.group(1) for m in re.finditer(r"\bas\s+(\w+)", s, re.I)}
    idents = set(re.findall(r"\b([a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)?)\b", s, re.I))
    idents = {i for i in idents if i.lower() not in SQL_WORDS and i not in out_aliases
              and i not in tables and i not in aliases}
    return tables, idents, aliases


def test_dashboard_sql_uses_existing_tables_and_columns(dashboard):
    cols = {t.name: {c.name for c in t.columns} for t in schema.metadata.sorted_tables}
    checked = 0
    for title, q in _queries(dashboard):
        if "rawSql" not in q:
            continue
        checked += 1
        tables, idents, aliases = _sql_identifiers(q["rawSql"])
        assert tables, title
        for t in tables:
            assert t in cols, f"{title}: unknown table {t}"
        allowed = set().union(*(cols[t] for t in tables))
        for ident in idents:
            if "." in ident:
                a, c = ident.split(".", 1)
                assert a in aliases, f"{title}: unknown alias {a}"
                assert c in cols[aliases[a]], f"{title}: {aliases[a]} has no column {c}"
            else:
                assert ident in allowed, f"{title}: unknown column {ident} (tables {sorted(tables)})"
    assert checked >= 20


def test_dashboard_sql_is_grafana_postgres(dashboard):
    for title, q in _queries(dashboard):
        sql = q.get("rawSql")
        if not sql:
            continue
        assert q["datasource"]["uid"] == "agentsdoc-postgres", title
        assert "strftime" not in sql and "datetime(" not in sql, f"{title}: SQLite syntax"
        if "started_at" in sql and "FROM runs" in sql and "$__time" not in sql:
            pytest.fail(f"{title}: runs query without a time filter")


# ---------------------------------------------------------------- CLI -----------------------------
def test_ops_commands_registered():
    from agentsdoc.cli.main import app
    names = {c.name for c in app.registered_commands}
    assert {"up", "down", "doctor", "gateway", "status"} <= names


def test_compose_file_found_from_repo_root():
    from agentsdoc.cli import cmd_ops
    assert cmd_ops.compose_file() == COMPOSE
    assert cmd_ops.compose_cmd("up", "-d")[:4] == ["docker", "compose", "-f", str(COMPOSE)]


def test_required_ollama_models_and_keys():
    from agentsdoc.cli import cmd_ops
    cfg = {"aliases": {"small": {"chain": ["ollama/qwen3:4b", "sim/small"]},
                       "big": {"chain": ["groq/x", "ollama/qwen3:8b", "ollama/qwen3:4b"]}},
           "providers": {"groq": {"key_env": "GROQ_API_KEY"}, "ollama": {"api_key": "ollama"}}}
    assert cmd_ops.required_ollama_models(cfg) == ["qwen3:4b", "qwen3:8b"]
    assert cmd_ops.api_key_envs(cfg) == [("groq", "GROQ_API_KEY")]


def test_doctor_runs_with_nothing_up(monkeypatch):
    # Point every probe at closed ports so nothing is reachable.
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("AGENTSDOC_OTLP_ENDPOINT", "http://127.0.0.1:9")
    for v in ("AGENTSDOC_GRAFANA_URL", "AGENTSDOC_TEMPO_URL", "AGENTSDOC_PROMETHEUS_URL", "AGENTSDOC_COLLECTOR_HEALTH_URL"):
        monkeypatch.setenv(v, "http://127.0.0.1:9")
    from agentsdoc.cli import cmd_ops
    from agentsdoc.cli.main import app
    from agentsdoc.config import reset_settings
    reset_settings()
    monkeypatch.setattr(cmd_ops, "check_docker", lambda: cmd_ops.Check("docker", cmd_ops.WARN, "skipped"))
    res = CliRunner().invoke(app, ["doctor"])
    assert res.exit_code == 0, res.output
    for name in ("database", "otel collector", "tempo", "grafana", "gateway", "ollama", "free API keys"):
        assert name in res.output
    assert "FAIL" in res.output or "WARN" in res.output


def test_doctor_reports_missing_database(monkeypatch):
    monkeypatch.setenv("AGENTSDOC_DB_URL", "postgresql+psycopg://agentsdoc:agentsdoc@127.0.0.1:9/agentsdoc")
    from agentsdoc.cli import cmd_ops
    from agentsdoc.config import reset_settings
    from agentsdoc import db
    reset_settings()
    db.reset_engine()
    c = cmd_ops.check_db()
    assert c.status == cmd_ops.FAIL and "postgres" in c.detail


def test_status_counts():
    from datetime import timedelta

    import agentsdoc
    from agentsdoc import db
    from agentsdoc.cli.main import app
    for i in range(3):
        with agentsdoc.run(agent="ops-test", task_type="t", source="traffic") as r:
            r.check("ok", i != 0)
    with db.engine().begin() as c:
        c.execute(schema.chaos_events.insert().values(id="c1", fault="slow_tool", target="x:*",
                                                     started_at=db.now(), ends_at=db.now() + timedelta(hours=1)))
        c.execute(schema.chaos_events.insert().values(id="c2", fault="slow_tool", target="x:*",
                                                     started_at=db.now() - timedelta(hours=3),
                                                     ends_at=db.now() - timedelta(hours=2)))
    res = CliRunner().invoke(app, ["status"])
    assert res.exit_code == 0, res.output
    assert "runs              3" in res.output
    assert "33.3%" in res.output
    assert "active chaos      1" in res.output


def test_up_fails_cleanly_without_docker(monkeypatch):
    from agentsdoc.cli import cmd_ops
    from agentsdoc.cli.main import app
    monkeypatch.setattr(cmd_ops.subprocess, "call", lambda cmd: (_ for _ in ()).throw(FileNotFoundError()))
    res = CliRunner().invoke(app, ["up"])
    assert res.exit_code == 1
    assert "Docker" in res.output


def test_env_example_documents_settings():
    text = (ROOT / ".env.example").read_text()
    for var in ("AGENTSDOC_DB_URL", "AGENTSDOC_GATEWAY_URL", "AGENTSDOC_BACKEND", "OLLAMA_URL", "AGENTSDOC_OTLP_ENDPOINT",
                "AGENTSDOC_TRACING", "GROQ_API_KEY", "CEREBRAS_API_KEY", "GEMINI_API_KEY", "GITHUB_MODELS_TOKEN"):
        assert var in text, var
    assert "AGENTSDOC_GATEWAY_URL=http://localhost:8787" in text
