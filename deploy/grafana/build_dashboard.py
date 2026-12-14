"""Build deploy/grafana/dashboards/agentsdoc-overview.json (the provisioned "Agent's Doc overview" dashboard).

The dashboard is generated so the SQL lives in one readable place and stays consistent
(filters, data source ids, layout). Re-run after editing:

    python deploy/grafana/build_dashboard.py

tests/test_ops.py checks that the committed JSON matches this script's output and that
every SQL query only uses tables and columns that exist in agentsdoc/db/schema.py.

All SQL is Postgres syntax and uses Grafana's macros ($__timeFilter, $__timeGroupAlias ...).
Filters: ${agent} and ${source} are multi-value variables whose "All" value is the literal
'__all__', so queries stay valid even when a table is still empty.
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

OUT = Path(__file__).resolve().parent / "dashboards" / "agentsdoc-overview.json"

PG = {"type": "grafana-postgresql-datasource", "uid": "agentsdoc-postgres"}
PROM = {"type": "prometheus", "uid": "agentsdoc-prometheus"}
TEMPO = {"type": "tempo", "uid": "agentsdoc-tempo"}

ALL = "'__all__'"


def run_filter(alias: str = "") -> str:
    """SQL condition applying the ${agent} and ${source} dashboard variables to runs."""
    p = f"{alias}." if alias else ""
    return (f"({ALL} IN (${{agent}}) OR {p}agent IN (${{agent}})) "
            f"AND ({ALL} IN (${{source}}) OR {p}source IN (${{source}}))")


def llm_filter() -> str:
    """Filter for llm_calls joined to runs as r; calls made outside a run are kept."""
    return f"(r.id IS NULL OR ({run_filter('r')}))"


FINISHED = "status IN ('success', 'failed', 'error')"


def sql(raw: str, fmt: str = "time_series", ref: str = "A") -> dict:
    return {"refId": ref, "datasource": PG, "editorMode": "code", "rawQuery": True, "format": fmt,
            "rawSql": " ".join(raw.split())}


def promq(expr: str, legend: str, ref: str = "A") -> dict:
    return {"refId": ref, "datasource": PROM, "editorMode": "code", "expr": expr, "legendFormat": legend,
            "range": True}


# ---------------------------------------------------------------- layout -------------------------
class Layout:
    """Places panels left-to-right in rows on Grafana's 24-column grid."""

    def __init__(self) -> None:
        self.x = 0
        self.y = 0
        self.row_h = 0
        self.next_id = 1
        self.panels: list[dict] = []

    def add(self, panel: dict, w: int, h: int) -> dict:
        if self.x + w > 24:
            self.x, self.y, self.row_h = 0, self.y + self.row_h, 0
        panel["id"] = self.next_id
        panel["gridPos"] = {"x": self.x, "y": self.y, "w": w, "h": h}
        self.next_id += 1
        self.x += w
        self.row_h = max(self.row_h, h)
        self.panels.append(panel)
        return panel

    def row(self, title: str) -> None:
        if self.x:
            self.x, self.y, self.row_h = 0, self.y + self.row_h, 0
        self.panels.append({"type": "row", "title": title, "id": self.next_id, "collapsed": False,
                            "gridPos": {"x": 0, "y": self.y, "w": 24, "h": 1}, "panels": []})
        self.next_id += 1
        self.y += 1


def stat(title: str, target: dict, unit: str = "short", desc: str = "", decimals: int | None = None,
         thresholds: list | None = None, ds: dict = PG) -> dict:
    defaults: dict = {"unit": unit, "color": {"mode": "thresholds"},
                      "thresholds": {"mode": "absolute",
                                     "steps": thresholds or [{"color": "text", "value": None}]}}
    if decimals is not None:
        defaults["decimals"] = decimals
    return {"type": "stat", "title": title, "description": desc, "datasource": ds, "targets": [target],
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "colorMode": "value", "graphMode": "none", "textMode": "value",
                        "justifyMode": "center", "orientation": "auto"}}


def timeseries(title: str, targets: list[dict], unit: str = "short", desc: str = "", stack: bool = False,
               draw: str = "line", ds: dict = PG, max_: float | None = None, min_: float | None = 0,
               overrides: list | None = None) -> dict:
    custom = {"drawStyle": draw, "lineWidth": 2, "fillOpacity": 60 if draw == "bars" else 10,
              "pointSize": 5, "showPoints": "auto", "spanNulls": True,
              "stacking": {"mode": "normal" if stack else "none", "group": "A"},
              "axisSoftMin": min_}
    defaults: dict = {"unit": unit, "custom": custom, "color": {"mode": "palette-classic"}}
    if max_ is not None:
        defaults["max"] = max_
    if min_ is not None:
        defaults["min"] = min_
    return {"type": "timeseries", "title": title, "description": desc, "datasource": ds, "targets": targets,
            "fieldConfig": {"defaults": defaults, "overrides": overrides or []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                        "tooltip": {"mode": "multi", "sort": "desc"}}}


def table(title: str, target: dict, desc: str = "", overrides: list | None = None) -> dict:
    return {"type": "table", "title": title, "description": desc, "datasource": PG, "targets": [target],
            "fieldConfig": {"defaults": {"custom": {"align": "auto", "cellOptions": {"type": "auto"}}},
                            "overrides": overrides or []},
            "options": {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}}}


def percent_overrides(*cols: str) -> list[dict]:
    return [{"matcher": {"id": "byName", "options": c},
             "properties": [{"id": "unit", "value": "percentunit"}, {"id": "decimals", "value": 1}]}
            for c in cols]


def usd_overrides(*cols: str) -> list[dict]:
    return [{"matcher": {"id": "byName", "options": c},
             "properties": [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 5}]}
            for c in cols]


def tempo_explore_url() -> str:
    """Grafana Explore link that opens the trace whose id is the clicked cell's value."""
    marker = "TRACE_ID_MARKER"
    panes = {"t": {"datasource": TEMPO["uid"],
                   "queries": [{"refId": "A", "datasource": TEMPO, "queryType": "traceId", "query": marker}],
                   "range": {"from": "now-30d", "to": "now"}}}
    encoded = quote(json.dumps(panes, separators=(",", ":")), safe="")
    return "/explore?schemaVersion=1&orgId=1&panes=" + encoded.replace(marker, "${__value.raw}")


# ---------------------------------------------------------------- panels -------------------------
INTRO = """\
**Agent's Doc overview.** Runs, failures, cost and latency of the agents Agent's Doc watches, read straight from the
Agent's Doc database (Postgres), plus gateway metrics from Prometheus and traces in Tempo.

**Demo traffic is generated.** Rows with `source = traffic` come from the platform's traffic generator
(scheduled synthetic tasks), `eval` from eval runs, `replay` from shadow replays and `chaos` from
fault-injection drills; only `real` is organic use. Use the **source** filter above to include or exclude
them. When the gateway runs with `AGENTSDOC_BACKEND=sim`, answers come from the *sim* test-double model, not a
real LLM: the "Sim share" tile shows how much of the data that is. Costs for local models
are list-price equivalents, not money spent.

Red bands on time charts are chaos events (injected faults)."""


def build() -> dict:
    L = Layout()
    rf = run_filter()

    L.add({"type": "text", "title": "About this data", "options": {"mode": "markdown", "content": INTRO}},
          24, 6)

    # ---- headline tiles ----------------------------------------------------------------------
    L.row("Headline")
    L.add(stat("Runs", sql(f"SELECT count(*) AS runs FROM runs WHERE $__timeFilter(started_at) AND {rf}",
                           "table"), desc="Runs started in the selected time range."), 4, 4)
    L.add(stat("Failure rate", sql(
        f"SELECT avg(CASE WHEN status <> 'success' THEN 1.0 ELSE 0.0 END) AS failure_rate FROM runs "
        f"WHERE $__timeFilter(started_at) AND {FINISHED} AND {rf}", "table"),
        unit="percentunit", decimals=1, desc="Finished runs whose status is failed or error.",
        thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 0.1},
                    {"color": "red", "value": 0.25}]), 4, 4)
    L.add(stat("Avg cost per task", sql(
        f"SELECT avg(cost_usd) AS cost FROM runs WHERE $__timeFilter(started_at) AND {FINISHED} AND {rf}",
        "table"), unit="currencyUSD", decimals=5,
        desc="Mean runs.cost_usd. Local models are charged at a list-price equivalent."), 4, 4)
    L.add(stat("Incidents", sql(
        "SELECT count(*) AS open_incidents FROM incidents WHERE status IN ('open', 'fixing')", "table"),
        thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 1}],
        desc="Incidents with status open or fixing (not limited to the time range)."), 3, 4)
    L.add(stat("Canaries", sql(
        "SELECT count(*) AS active_releases FROM releases WHERE status = 'active'", "table"),
        desc="Releases currently splitting traffic between baseline and canary."), 3, 4)
    L.add(stat("Active chaos", sql(
        "SELECT count(*) AS active_chaos FROM chaos_events WHERE stopped_at IS NULL "
        "AND (ends_at IS NULL OR ends_at > now())", "table"),
        thresholds=[{"color": "text", "value": None}, {"color": "red", "value": 1}],
        desc="Fault injections that are running now."), 3, 4)
    L.add(stat("Sim share", sql(
        f"SELECT avg(CASE WHEN l.provider_model LIKE 'sim/%' THEN 1.0 ELSE 0.0 END) AS sim_share "
        f"FROM llm_calls l LEFT JOIN runs r ON r.id = l.run_id "
        f"WHERE $__timeFilter(l.created_at) AND {llm_filter()}", "table"),
        unit="percentunit", decimals=0,
        desc="Share of model calls answered by the sim test double (AGENTSDOC_BACKEND=sim) instead of a real "
             "model. Anything above 0% means those numbers are simulated."), 3, 4)

    # ---- runs ---------------------------------------------------------------------------------
    L.row("Runs")
    L.add(timeseries("Runs per ${bucket} by agent", [sql(
        f"SELECT $__timeGroupAlias(started_at, '${{bucket}}', 0), agent AS metric, count(*) AS value "
        f"FROM runs WHERE $__timeFilter(started_at) AND {rf} GROUP BY 1, 2 ORDER BY 1")],
        draw="bars", stack=True, desc="Number of runs started, stacked by agent."), 12, 8)
    L.add(timeseries("Failure rate by agent", [sql(
        f"SELECT $__timeGroupAlias(started_at, '${{bucket}}'), agent AS metric, "
        f"avg(CASE WHEN status <> 'success' THEN 1.0 ELSE 0.0 END) AS value "
        f"FROM runs WHERE $__timeFilter(started_at) AND {FINISHED} AND {rf} GROUP BY 1, 2 ORDER BY 1")],
        unit="percentunit", max_=1, desc="Share of finished runs with status failed or error."), 12, 8)
    L.add(timeseries("Cost per task by agent", [sql(
        f"SELECT $__timeGroupAlias(started_at, '${{bucket}}'), agent AS metric, avg(cost_usd) AS value "
        f"FROM runs WHERE $__timeFilter(started_at) AND {FINISHED} AND {rf} GROUP BY 1, 2 ORDER BY 1")],
        unit="currencyUSD", desc="Mean runs.cost_usd per bucket (list-price equivalent for local models)."),
        12, 8)
    L.add(timeseries("Run latency p50 / p95", [sql(
        f"SELECT $__timeGroupAlias(started_at, '${{bucket}}'), "
        f"percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50, "
        f"percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95 "
        f"FROM runs WHERE $__timeFilter(started_at) AND latency_ms IS NOT NULL AND {rf} "
        f"GROUP BY 1 ORDER BY 1")], unit="ms", desc="End-to-end run latency (runs.latency_ms)."), 12, 8)

    # ---- releases -----------------------------------------------------------------------------
    L.row("Canary vs baseline")
    # Same evidence as the release controller (agentsdoc/release/controller.py): runs of the release's
    # agent on its baseline/candidate version, started while the release was active, eval excluded;
    # live arms baseline/canary plus the shadow-replay arms.
    L.add(timeseries("Failure rate: canary vs baseline", [sql(
        f"SELECT $__timeGroupAlias(r.started_at, '${{bucket}}'), r.arm AS metric, "
        f"avg(CASE WHEN r.status <> 'success' THEN 1.0 ELSE 0.0 END) AS value "
        f"FROM runs r JOIN releases rel ON rel.agent = r.agent "
        f"AND r.version IN (rel.baseline_version, rel.candidate_version) AND r.started_at >= rel.created_at "
        f"AND (rel.status = 'active' OR r.started_at <= rel.updated_at) "
        f"WHERE $__timeFilter(r.started_at) AND r.status IN ('success', 'failed', 'error') "
        f"AND r.arm IN ('baseline', 'canary', 'shadow-baseline', 'shadow-canary') AND r.source <> 'eval' "
        f"AND {run_filter('r')} GROUP BY 1, 2 ORDER BY 1")], unit="percentunit", max_=1,
        desc="Failure rate by runs.arm while a release is in progress (what `agentsdoc release tick` compares): "
             "live baseline vs canary, and the shadow replay of recent tasks on both versions.",
        overrides=[{"matcher": {"id": "byName", "options": "canary"},
                    "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": "purple"}}]},
                   {"matcher": {"id": "byName", "options": "baseline"},
                    "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": "blue"}}]},
                   {"matcher": {"id": "byName", "options": "shadow-canary"},
                    "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": "light-purple"}},
                                   {"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 10]}}]},
                   {"matcher": {"id": "byName", "options": "shadow-baseline"},
                    "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": "light-blue"}},
                                   {"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 10]}}]}]),
        12, 8)
    L.add(table("Releases", sql(
        "SELECT created_at AS started, agent, status, canary_percent / 100.0 AS canary_share, "
        "substr(baseline_version, 1, 10) AS baseline, substr(candidate_version, 1, 10) AS candidate, "
        "outcome_reason FROM releases WHERE $__timeFilter(updated_at) OR status = 'active' "
        "ORDER BY created_at DESC LIMIT 20", "table"),
        overrides=percent_overrides("canary_share")), 12, 8)

    # ---- models -------------------------------------------------------------------------------
    L.row("Models")
    L.add(timeseries("Model mix (calls per ${bucket})", [sql(
        f"SELECT $__timeGroupAlias(l.created_at, '${{bucket}}', 0), l.model AS metric, count(*) AS value "
        f"FROM llm_calls l LEFT JOIN runs r ON r.id = l.run_id "
        f"WHERE $__timeFilter(l.created_at) AND {llm_filter()} GROUP BY 1, 2 ORDER BY 1")],
        draw="bars", stack=True, desc="Model calls by resolved alias (llm_calls.model)."), 12, 8)
    L.add({"type": "piechart", "title": "Model mix (providers)", "datasource": PG,
           "description": "Which provider/model actually answered (after fallbacks).",
           "targets": [sql(
               f"SELECT coalesce(l.provider_model, 'failed') AS provider_model, count(*) AS calls "
               f"FROM llm_calls l LEFT JOIN runs r ON r.id = l.run_id "
               f"WHERE $__timeFilter(l.created_at) AND {llm_filter()} GROUP BY 1 ORDER BY 2 DESC", "table")],
           "fieldConfig": {"defaults": {"color": {"mode": "palette-classic"}}, "overrides": []},
           "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": True},
                       "pieType": "donut", "legend": {"displayMode": "table", "placement": "right",
                                                      "showLegend": True, "values": ["value", "percent"]},
                       "tooltip": {"mode": "single"}}}, 6, 8)
    L.add(timeseries("Fallbacks and model errors", [sql(
        f"SELECT $__timeGroupAlias(l.created_at, '${{bucket}}', 0), "
        f"sum(CASE WHEN l.fallback_used THEN 1 ELSE 0 END) AS fallbacks, "
        f"sum(CASE WHEN l.status <> 'ok' THEN 1 ELSE 0 END) AS errors "
        f"FROM llm_calls l LEFT JOIN runs r ON r.id = l.run_id "
        f"WHERE $__timeFilter(l.created_at) AND {llm_filter()} GROUP BY 1 ORDER BY 1")],
        draw="bars", desc="Calls answered by a fallback provider, and calls no provider could answer."), 6, 8)

    # ---- failures -----------------------------------------------------------------------------
    L.row("Failures")
    L.add(table("Top failing task types", sql(
        f"SELECT coalesce(task_type, '-') AS task_type, agent, count(*) AS runs, "
        f"sum(CASE WHEN status <> 'success' THEN 1 ELSE 0 END) AS failures, "
        f"avg(CASE WHEN status <> 'success' THEN 1.0 ELSE 0.0 END) AS failure_rate "
        f"FROM runs WHERE $__timeFilter(started_at) AND {FINISHED} AND {rf} "
        f"GROUP BY 1, 2 HAVING sum(CASE WHEN status <> 'success' THEN 1 ELSE 0 END) > 0 "
        f"ORDER BY failures DESC LIMIT 10", "table"),
        overrides=percent_overrides("failure_rate")), 9, 9)
    L.add(table("Recent failed runs (click trace_id to open the trace)", sql(
        f"SELECT started_at AS time, agent, task_type, status, source, arm, "
        f"coalesce(error_type, '') AS error_type, left(coalesce(error, ''), 120) AS error, "
        f"cost_usd, round(latency_ms) AS latency_ms, id AS run_id, trace_id FROM runs "
        f"WHERE $__timeFilter(started_at) AND status IN ('failed', 'error') AND {rf} "
        f"ORDER BY started_at DESC LIMIT 50", "table"),
        desc="Click a trace_id to open the run's trace (invoke_agent, execute_tool and chat spans) in Tempo.",
        overrides=usd_overrides("cost_usd") + [
            {"matcher": {"id": "byName", "options": "trace_id"},
             "properties": [{"id": "links", "value": [
                 {"title": "Open trace in Tempo", "url": tempo_explore_url(), "targetBlank": False}]}]},
            {"matcher": {"id": "byName", "options": "latency_ms"},
             "properties": [{"id": "unit", "value": "ms"}]}]), 15, 9)
    L.add(table("Open incidents", sql(
        "SELECT last_seen, agent, task_type, signal, title, run_count, status, id FROM incidents "
        "WHERE status IN ('open', 'fixing') ORDER BY last_seen DESC LIMIT 20", "table")), 12, 8)
    L.add(table("Chaos events", sql(
        "SELECT started_at, fault, target, coalesce(stopped_at, ends_at) AS ended, "
        "CASE WHEN caught THEN 'caught' WHEN caught = false THEN 'missed' ELSE 'pending' END AS outcome, "
        "caught_incident_id, id FROM chaos_events "
        "WHERE started_at <= $__timeTo() AND coalesce(stopped_at, ends_at, now()) >= $__timeFrom() "
        "ORDER BY started_at DESC LIMIT 20", "table"),
        desc="Injected faults and whether the detector caught them."), 12, 8)

    # ---- evals --------------------------------------------------------------------------------
    L.row("Evals")
    L.add({"type": "barchart", "title": "Eval pass rate by version", "datasource": PG,
           "description": "Share of eval_results that passed, per config version (latest 15 versions with "
                          "results in range).",
           "targets": [sql(
               "SELECT substr(version, 1, 10) AS version, avg(CASE WHEN passed THEN 1.0 ELSE 0.0 END) "
               "AS pass_rate FROM eval_results WHERE $__timeFilter(created_at) GROUP BY version "
               "ORDER BY max(created_at) DESC LIMIT 15", "table")],
           "fieldConfig": {"defaults": {"unit": "percentunit", "min": 0, "max": 1,
                                        "color": {"mode": "fixed", "fixedColor": "blue"},
                                        "custom": {"fillOpacity": 80, "lineWidth": 0}},
                           "overrides": []},
           "options": {"orientation": "horizontal", "xField": "version", "showValue": "auto",
                       "legend": {"showLegend": False, "displayMode": "list", "placement": "bottom"},
                       "tooltip": {"mode": "single"}}}, 12, 8)
    L.add(table("Eval results by version", sql(
        "SELECT substr(version, 1, 10) AS version, count(DISTINCT eval_run_id) AS eval_runs, "
        "count(*) AS results, avg(CASE WHEN passed THEN 1.0 ELSE 0.0 END) AS pass_rate, "
        "avg(cost_usd) AS cost_per_case, max(created_at) AS last_run FROM eval_results "
        "WHERE $__timeFilter(created_at) GROUP BY version ORDER BY max(created_at) DESC LIMIT 15", "table"),
        overrides=percent_overrides("pass_rate") + usd_overrides("cost_per_case")), 12, 8)

    # ---- gateway (Prometheus) -----------------------------------------------------------------
    L.row("Gateway (Prometheus)")
    L.add(stat("Gateway scrape", promq('max(up{job="agentsdoc-gateway"})', "up"), ds=PROM,
               desc="1 when Prometheus can scrape the gateway on the host (agentsdoc gateway).",
               thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 1}]), 4, 8)
    L.add(timeseries("Gateway request rate by model", [promq(
        "sum by (model, status) (rate(agentsdoc_llm_requests_total[$__rate_interval]))", "{{model}} {{status}}")],
        unit="reqps", ds=PROM, desc="Model calls per second through the gateway."), 10, 8)
    L.add(timeseries("Model call latency (histogram quantiles)", [
        promq("histogram_quantile(0.5, sum by (le) (rate(agentsdoc_llm_latency_seconds_bucket[$__rate_interval])))",
              "p50"),
        promq("histogram_quantile(0.95, sum by (le) (rate(agentsdoc_llm_latency_seconds_bucket[$__rate_interval])))",
              "p95", "B"),
        promq("histogram_quantile(0.99, sum by (le) (rate(agentsdoc_llm_latency_seconds_bucket[$__rate_interval])))",
              "p99", "C")], unit="s", ds=PROM), 10, 8)
    L.add(timeseries("Gateway overhead (excluding the model call)", [
        promq("histogram_quantile(0.5, sum by (le) (rate(agentsdoc_gateway_overhead_seconds_bucket"
              "[$__rate_interval])))", "p50"),
        promq("histogram_quantile(0.95, sum by (le) (rate(agentsdoc_gateway_overhead_seconds_bucket"
              "[$__rate_interval])))", "p95", "B")], unit="s", ds=PROM,
        desc="Routing, bookkeeping and DB writes the gateway adds on top of the model."), 12, 8)
    L.add(timeseries("Gateway spend rate", [
        promq("sum by (model) (rate(agentsdoc_llm_cost_usd_total[$__rate_interval])) * 3600", "{{model}} $/h")],
        unit="currencyUSD", ds=PROM, desc="Spend rate per hour by model (list-price equivalent)."), 12, 8)

    annotations = {"list": [
        {"builtIn": 1, "datasource": {"type": "grafana", "uid": "-- Grafana --"}, "enable": True,
         "hide": True, "iconColor": "rgba(0, 211, 255, 1)", "name": "Annotations & Alerts",
         "type": "dashboard"},
        {"name": "Chaos events", "datasource": PG, "enable": True, "hide": False, "iconColor": "red",
         "target": sql(
             "SELECT extract(epoch FROM started_at) * 1000 AS time, "
             "extract(epoch FROM coalesce(stopped_at, ends_at, now())) * 1000 AS timeend, "
             "'chaos: ' || fault || ' on ' || target AS text, 'chaos,' || fault AS tags FROM chaos_events "
             "WHERE started_at <= $__timeTo() AND coalesce(stopped_at, ends_at, now()) >= $__timeFrom() "
             "ORDER BY started_at", "table")},
        {"name": "Releases", "datasource": PG, "enable": True, "hide": False, "iconColor": "purple",
         "target": sql(
             "SELECT extract(epoch FROM created_at) * 1000 AS time, "
             "'release ' || agent || ': ' || status AS text, 'release' AS tags FROM releases "
             "WHERE $__timeFilter(created_at) ORDER BY created_at", "table")},
    ]}

    templating = {"list": [
        {"name": "agent", "label": "agent", "type": "query", "datasource": PG,
         "query": "SELECT DISTINCT agent FROM runs ORDER BY 1", "definition": "SELECT DISTINCT agent FROM runs",
         "refresh": 2, "multi": True, "includeAll": True, "allValue": ALL,
         "current": {"selected": True, "text": ["All"], "value": ["$__all"]}, "options": [], "sort": 1},
        {"name": "source", "label": "source", "type": "custom", "multi": True, "includeAll": True,
         "allValue": ALL, "query": "real,traffic,eval,replay,chaos",
         "description": "real = organic use; traffic = generated demo traffic; eval/replay/chaos = the platform's own "
                        "eval runs, shadow replays and fault drills.",
         "current": {"selected": True, "text": ["All"], "value": ["$__all"]},
         "options": []},
        {"name": "bucket", "label": "bucket", "type": "custom", "query": "5m,15m,1h,6h,1d",
         "current": {"selected": True, "text": "1h", "value": "1h"}, "options": []},
    ]}

    return {
        "uid": "agentsdoc-overview",
        "title": "Agent's Doc overview",
        "tags": ["agentsdoc"],
        "timezone": "browser",
        "editable": True,
        "graphTooltip": 1,
        "refresh": "1m",
        "schemaVersion": 39,
        "version": 1,
        "time": {"from": "now-24h", "to": "now"},
        "timepicker": {},
        "fiscalYearStartMonth": 0,
        "liveNow": False,
        "links": [{"title": "Traces (Tempo)", "type": "link", "icon": "external link",
                   "url": "/explore?schemaVersion=1&orgId=1&panes=" + quote(json.dumps(
                       {"t": {"datasource": "agentsdoc-tempo", "queries": [
                           {"refId": "A", "datasource": TEMPO, "queryType": "traceqlSearch",
                            "filters": []}], "range": {"from": "now-1h", "to": "now"}}},
                       separators=(",", ":")), safe="")}],
        "annotations": annotations,
        "templating": templating,
        "panels": L.panels,
    }


def render() -> str:
    return json.dumps(build(), indent=2) + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render())
    print(f"wrote {OUT}")
