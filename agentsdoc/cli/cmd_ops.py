"""Operations commands: agentsdoc up, agentsdoc down, agentsdoc doctor, agentsdoc gateway, agentsdoc status.

The local stack (Postgres, OpenTelemetry Collector, Tempo, Prometheus, Grafana) runs in Docker
from deploy/docker-compose.yml. Two things run on the host instead, on purpose:

* Ollama, natively, because Docker on a Mac cannot use the Apple GPU;
* the Agent's Doc gateway (`agentsdoc gateway`), next to Ollama, so model calls never cross the Docker VM.
  Prometheus scrapes it at host.docker.internal:8787.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlparse

import httpx
import typer
import yaml

from agentsdoc.config import repo_root, settings

OK, WARN, FAIL = "OK", "WARN", "FAIL"

DEFAULT_GATEWAY_URL = "http://localhost:8787"


def _url(env: str, default: str) -> str:
    return os.environ.get(env, default).rstrip("/")


def service_urls() -> dict[str, str]:
    """Where the stack's web UIs and APIs live (overridable for non-default port mappings)."""
    return {
        "grafana": _url("AGENTSDOC_GRAFANA_URL", "http://localhost:3000"),
        "tempo": _url("AGENTSDOC_TEMPO_URL", "http://localhost:3200"),
        "prometheus": _url("AGENTSDOC_PROMETHEUS_URL", "http://localhost:9090"),
        "collector_health": _url("AGENTSDOC_COLLECTOR_HEALTH_URL", "http://localhost:13133"),
    }


def compose_file() -> Path:
    return repo_root() / "deploy" / "docker-compose.yml"


def compose_cmd(*args: str) -> list[str]:
    return ["docker", "compose", "-f", str(compose_file()), *args]


# ---------------------------------------------------------------- probes -------------------------
@dataclass
class Check:
    name: str
    status: str
    detail: str


def _http_get(url: str, timeout: float = 2.0) -> httpx.Response | None:
    try:
        return httpx.get(url, timeout=timeout)
    except httpx.HTTPError:
        return None


def _tcp_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _ollama_api_base() -> str:
    """OLLAMA_URL is the OpenAI-compatible base (…/v1); the native API lives at the root."""
    url = settings().ollama_url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def _models_config() -> dict:
    try:
        return yaml.safe_load((settings().config_dir / "models.yaml").read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


def required_ollama_models(cfg: dict | None = None) -> list[str]:
    """Ollama model names named in any alias chain of config/models.yaml, in order, unique."""
    cfg = _models_config() if cfg is None else cfg
    out: list[str] = []
    for spec in (cfg.get("aliases") or {}).values():
        for entry in (spec or {}).get("chain") or []:
            if isinstance(entry, str) and entry.startswith("ollama/"):
                name = entry.split("/", 1)[1]
                if name not in out:
                    out.append(name)
    return out


def _norm_model(name: str) -> str:
    return name if ":" in name else name + ":latest"


def ollama_status() -> tuple[bool, list[str], list[str]]:
    """Return (reachable, pulled model names, required-but-missing model names)."""
    required = required_ollama_models()
    r = _http_get(_ollama_api_base() + "/api/tags", timeout=2.0)
    if r is None or r.status_code != 200:
        return False, [], required
    try:
        pulled = [m.get("name") or m.get("model") for m in r.json().get("models", [])]
    except ValueError:
        pulled = []
    have = {_norm_model(p) for p in pulled if p}
    missing = [m for m in required if _norm_model(m) not in have]
    return True, pulled, missing


def api_key_envs(cfg: dict | None = None) -> list[tuple[str, str]]:
    """(provider, env var) for every hosted provider in config/models.yaml."""
    cfg = _models_config() if cfg is None else cfg
    return [(p, spec["key_env"]) for p, spec in (cfg.get("providers") or {}).items()
            if isinstance(spec, dict) and spec.get("key_env")]


def check_db() -> Check:
    url = settings().db_url
    kind = "postgres" if url.startswith("postgres") else url.split(":", 1)[0]
    try:
        from sqlalchemy import inspect

        from agentsdoc import db
        eng = db.engine()
        with eng.connect():
            pass
        n = len(inspect(eng).get_table_names())
        return Check("database", OK, f"{kind} reachable, {n} tables")
    except Exception as e:  # noqa: BLE001 - doctor reports, never crashes
        from agentsdoc import db
        db.reset_engine()
        return Check("database", FAIL, f"{kind}: {type(e).__name__}: {str(e).splitlines()[0][:120]}")


def check_collector() -> Check:
    ep = urlparse(settings().otlp_endpoint)
    host, port = ep.hostname or "localhost", ep.port or 4318
    if not _tcp_open(host, port):
        state = "tracing is off (AGENTSDOC_TRACING=0)" if not settings().tracing else "spans will be dropped"
        return Check("otel collector", WARN, f"nothing listening on {host}:{port}; {state}")
    r = _http_get(service_urls()["collector_health"])
    healthy = r is not None and r.status_code == 200
    return Check("otel collector", OK, f"OTLP on {host}:{port}" + ("" if healthy else " (health endpoint not reachable)"))


def _check_http(name: str, url: str, what: str) -> Check:
    r = _http_get(url)
    if r is None:
        return Check(name, WARN, f"not reachable at {url} (run `agentsdoc up`)")
    if r.status_code != 200:
        return Check(name, WARN, f"{url} answered HTTP {r.status_code} (still starting?)")
    return Check(name, OK, what)


def check_tempo() -> Check:
    u = service_urls()["tempo"]
    return _check_http("tempo", u + "/ready", f"ready at {u}")


def check_prometheus() -> Check:
    u = service_urls()["prometheus"]
    c = _check_http("prometheus", u + "/-/ready", f"ready at {u}")
    if c.status != OK:
        return c
    r = _http_get(u + "/api/v1/query?query=" + 'up{job="agentsdoc-gateway"}')
    try:
        res = r.json()["data"]["result"] if r is not None else []
        if res and res[0]["value"][1] == "1":
            c.detail += "; scraping the gateway"
        else:
            c.detail += "; gateway not scraped yet (is `agentsdoc gateway` running?)"
    except (ValueError, KeyError, IndexError):
        pass
    return c


def check_grafana() -> Check:
    u = service_urls()["grafana"]
    return _check_http("grafana", u + "/api/health", f"up at {u} (admin/admin; anonymous viewers allowed)")


def check_gateway() -> Check:
    url = settings().gateway_url
    if url == "embedded":
        r = _http_get(DEFAULT_GATEWAY_URL + "/healthz", timeout=1.0)
        if r is not None and r.status_code == 200:
            return Check("gateway", OK, f"AGENTSDOC_GATEWAY_URL=embedded (in-process); a server also runs at "
                                        f"{DEFAULT_GATEWAY_URL}")
        return Check("gateway", WARN, "AGENTSDOC_GATEWAY_URL=embedded: agents run the gateway in-process; "
                                      "Prometheus sees nothing. Run `agentsdoc gateway` and set "
                                      f"AGENTSDOC_GATEWAY_URL={DEFAULT_GATEWAY_URL}")
    r = _http_get(url.rstrip("/") + "/healthz", timeout=2.0)
    if r is None or r.status_code != 200:
        return Check("gateway", FAIL, f"not reachable at {url} (start it with `agentsdoc gateway`)")
    try:
        backend = r.json().get("backend")
    except ValueError:
        backend = "?"
    return Check("gateway", OK, f"healthy at {url}, backend={backend}")


def check_backend() -> Check:
    b = settings().backend
    if b == "sim":
        return Check("model backend", WARN, "AGENTSDOC_BACKEND=sim: answers come from the sim test double, "
                                            "not a real model; label results as sim")
    return Check("model backend", OK, f"AGENTSDOC_BACKEND={b}")


def check_ollama() -> list[Check]:
    reachable, pulled, missing = ollama_status()
    base = _ollama_api_base()
    # Ollama is required only when the backend actually uses it.
    sev = WARN if settings().backend == "sim" else FAIL
    if not reachable:
        return [Check("ollama", sev, f"not reachable at {base} (install from ollama.com and run `ollama serve`)")]
    out = [Check("ollama", OK, f"reachable at {base}, {len(pulled)} models pulled")]
    if missing:
        out.append(Check("ollama models", WARN if settings().backend == "sim" else FAIL,
                         "missing: " + ", ".join(missing) + " -> " +
                         "; ".join(f"ollama pull {m}" for m in missing)))
    else:
        out.append(Check("ollama models", OK, "all models in config/models.yaml are pulled"))
    return out


MIN_OLLAMA_CTX = 16384
# Above this the KV cache alone can need tens of GB: the Ollama app's own "Context length" setting
# (up to 256k) overrides OLLAMA_CONTEXT_LENGTH, and qwen3:4b at 262144 took 43 GB on a 16 GB Mac
# (spilling to the CPU and timing out every call).
MAX_OLLAMA_CTX = 65536


def ollama_context_lengths() -> dict[str, int | None] | None:
    """Context length of each model Ollama has loaded right now (from the native /api/ps).

    Recent Ollama versions report "context_length" per loaded model; older ones do not
    (value None). Returns None if Ollama is not reachable."""
    r = _http_get(_ollama_api_base() + "/api/ps", timeout=2.0)
    if r is None or r.status_code != 200:
        return None
    try:
        models = r.json().get("models") or []
    except ValueError:
        return {}
    out: dict[str, int | None] = {}
    for m in models:
        if not isinstance(m, dict):
            continue
        ctx = m.get("context_length")
        out[str(m.get("name") or m.get("model") or "?")] = ctx if isinstance(ctx, int) else None
    return out


def check_ollama_context() -> Check:
    """Ollama's default context window (a few thousand tokens) silently truncates agent conversations,
    and its OpenAI-compatible endpoint ignores per-request num_ctx: it must be set on the server."""
    fix = (f"set it on the server: `launchctl setenv OLLAMA_CONTEXT_LENGTH {MIN_OLLAMA_CTX}` and restart "
           "Ollama (docs/mac-setup.md)")
    if settings().backend == "sim":
        return Check("ollama context", OK, "not used (AGENTSDOC_BACKEND=sim)")
    ctx = ollama_context_lengths()
    if ctx is None:
        return Check("ollama context", WARN, "unknown (Ollama not reachable); " + fix)
    if not ctx:
        return Check("ollama context", WARN, "unknown (no model loaded; run an agent once, then re-run doctor); "
                                             "make sure " + fix.replace("set it", "the context length is set"))
    small = {n: c for n, c in ctx.items() if c is None or c < MIN_OLLAMA_CTX}
    if small:
        desc = ", ".join(f"{n}={'unknown' if c is None else c}" for n, c in small.items())
        return Check("ollama context", WARN, f"context length below {MIN_OLLAMA_CTX} or not reported ({desc}): "
                                             "long conversations get silently truncated; " + fix)
    big = {n: c for n, c in ctx.items() if c is not None and c > MAX_OLLAMA_CTX}
    if big:
        desc = ", ".join(f"{n}={c}" for n, c in big.items())
        return Check("ollama context", WARN, f"context length above {MAX_OLLAMA_CTX} ({desc}): the KV cache can "
                                             "outgrow memory and push the model onto the CPU (`ollama ps` shows the "
                                             "size). The Ollama app's Settings > Context length overrides "
                                             "OLLAMA_CONTEXT_LENGTH: set it to 16k there, or quit the app and run "
                                             f"`OLLAMA_CONTEXT_LENGTH={MIN_OLLAMA_CTX} ollama serve`")
    return Check("ollama context", OK, ", ".join(f"{n}={c}" for n, c in ctx.items()))


def real_model_availability(cfg: dict | None = None) -> dict[str, tuple[list[str], list[str]]]:
    """For each alias: (usable real chain entries, what to do for the unusable ones).

    sim/* entries never count: outside AGENTSDOC_BACKEND=sim the gateway drops them."""
    cfg = _models_config() if cfg is None else cfg
    backend = settings().backend
    reachable, pulled, _ = ollama_status()
    have = {_norm_model(p) for p in pulled if p}
    providers = cfg.get("providers") or {}
    out: dict[str, tuple[list[str], list[str]]] = {}
    for alias, spec in (cfg.get("aliases") or {}).items():
        ok, todo = [], []
        for entry in (spec or {}).get("chain") or []:
            if not isinstance(entry, str) or "/" not in entry or entry.startswith("sim/"):
                continue
            prov, model = entry.split("/", 1)
            if prov == "ollama":
                if not reachable:
                    todo.append(f"{entry}: Ollama not running")
                elif _norm_model(model) not in have:
                    todo.append(f"{entry}: run `ollama pull {model}`")
                else:
                    ok.append(entry)
            elif backend == "local":
                continue
            else:
                env = (providers.get(prov) or {}).get("key_env")
                if env and not os.environ.get(env):
                    todo.append(f"{entry}: set {env}")
                elif prov in providers:
                    ok.append(entry)
        out[alias] = (ok, todo)
    return out


def check_real_models() -> Check:
    if settings().backend == "sim":
        return Check("real models", WARN, "AGENTSDOC_BACKEND=sim: no real model is used")
    avail = real_model_availability()
    none = {a: todo for a, (ok, todo) in avail.items() if not ok}
    if none:
        detail = "; ".join(f"{a}: " + (", ".join(t) if t else "no real model in its chain") for a, t in none.items())
        return Check("real models", FAIL, "NO real model reachable for " + detail +
                     " -> the gateway answers HTTP 503 for these aliases (sim is never used as a fallback)")
    return Check("real models", OK, ", ".join(f"{a} -> {ok[0]}" for a, (ok, _) in avail.items()))


def check_privilege_separation() -> Check:
    url = settings().db_url
    if not url.startswith("postgres"):
        return Check("investigator role", OK, "SQLite: no database roles (privilege separation needs Postgres)")
    if os.environ.get("AGENTSDOC_INVESTIGATOR_DB_URL"):
        return Check("investigator role", OK, "AGENTSDOC_INVESTIGATOR_DB_URL set: the investigator runs as a "
                                              "restricted database role in a subprocess")
    return Check("investigator role", WARN, "AGENTSDOC_INVESTIGATOR_DB_URL not set: the investigator runs with the "
                                            "owner database role. Run `agentsdoc db-roles` and export the URL it prints")


def check_api_keys() -> Check:
    envs = api_key_envs()
    have = [f"{p} ({e})" for p, e in envs if os.environ.get(e)]
    lack = [e for _, e in envs if not os.environ.get(e)]
    if have:
        return Check("free API keys", OK, "set: " + ", ".join(have) +
                     (f"; not set: {', '.join(lack)}" if lack else ""))
    return Check("free API keys", WARN, "none set (optional; local models are used): " + ", ".join(lack))


def check_docker() -> Check:
    if not shutil.which("docker"):
        return Check("docker", WARN, "docker not found on PATH (needed for `agentsdoc up`)")
    try:
        p = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True,
                           text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return Check("docker", WARN, f"docker info failed: {e}")
    if p.returncode != 0:
        return Check("docker", WARN, "docker daemon not running")
    return Check("docker", OK, f"engine {p.stdout.strip()}")


def run_doctor() -> list[Check]:
    """All checks; each one is isolated so a crash in one never hides the others."""
    checks: list[Check] = []
    probes = [check_docker, check_db, check_collector, check_tempo, check_prometheus, check_grafana,
              check_gateway, check_backend, check_ollama, check_ollama_context, check_api_keys,
              check_real_models, check_privilege_separation]
    for probe in probes:
        try:
            res = probe()
        except Exception as e:  # noqa: BLE001
            res = Check(probe.__name__.removeprefix("check_"), WARN, f"check crashed: {type(e).__name__}: {e}")
        checks.extend(res if isinstance(res, list) else [res])
    return checks


def format_table(checks: list[Check]) -> str:
    w = max(len(c.name) for c in checks)
    lines = [f"{'CHECK':<{w}}  STATUS  DETAIL", f"{'-' * w}  ------  ------"]
    lines += [f"{c.name:<{w}}  {c.status:<6}  {c.detail}" for c in checks]
    return "\n".join(lines)


# ---------------------------------------------------------------- up / down helpers --------------
def _run(cmd: list[str]) -> int:
    typer.echo("$ " + " ".join(cmd))
    try:
        return subprocess.call(cmd)
    except FileNotFoundError:
        typer.echo(f"error: {cmd[0]} not found. Install Docker Desktop (or OrbStack/Colima) first.", err=True)
        return 127


def _container_health(service: str) -> str:
    """Health of a compose service's container: healthy|starting|unhealthy|none|missing."""
    try:
        p = subprocess.run(compose_cmd("ps", "-q", service), capture_output=True, text=True, timeout=20)
        cid = p.stdout.strip().splitlines()
        if not cid:
            return "missing"
        p = subprocess.run(["docker", "inspect", "-f", "{{if .State.Health}}{{.State.Health.Status}}"
                            "{{else}}none{{end}}", cid[0]], capture_output=True, text=True, timeout=20)
        return p.stdout.strip() or "missing"
    except (OSError, subprocess.TimeoutExpired):
        return "missing"


def wait_for_postgres(timeout_s: float = 120.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _container_health("postgres") == "healthy":
            return True
        time.sleep(2)
    return False


def init_database(retries: int = 10) -> tuple[bool, str]:
    from agentsdoc import db
    last = ""
    for _ in range(retries):
        try:
            db.reset_engine()
            db.init_db(db.engine())
            return True, settings().db_url
        except Exception as e:  # noqa: BLE001 - Postgres may still be accepting its first connections
            last = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
            time.sleep(2)
    return False, last


def _redact(url: str) -> str:
    p = urlparse(url)
    if p.password:
        return url.replace(f":{p.password}@", ":***@")
    return url


NEXT_STEPS = """
Next steps
  1. Start the gateway in another terminal:   agentsdoc gateway
  2. Point agents at it (in .env):            AGENTSDOC_GATEWAY_URL=http://localhost:8787
  3. Run a few tasks, then open Grafana:      {grafana}/d/agentsdoc-overview
  4. Check everything at any time:            agentsdoc doctor

URLs (bound to 127.0.0.1 only)
  Grafana     {grafana}   (admin/admin; anonymous viewers allowed)
  Prometheus  {prometheus}
  Tempo API   {tempo}
  OTLP        http://localhost:4318 (HTTP), localhost:4317 (gRPC)
  Postgres    postgresql://agentsdoc:agentsdoc@localhost:5432/agentsdoc
"""


def docker_bridge_ip() -> str | None:
    """IPv4 address of Docker's default bridge on this host (what host.docker.internal maps to on Linux)."""
    try:
        p = subprocess.run(["docker", "network", "inspect", "bridge", "-f",
                            "{{(index .IPAM.Config 0).Gateway}}"], capture_output=True, text=True, timeout=10)
        ip = p.stdout.strip()
        if p.returncode == 0 and ip and ip.count(".") == 3:
            return ip
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def bind_sockets(hosts: list[str], port: int) -> list[socket.socket]:
    """Listening sockets for each host; an address that cannot be bound is skipped with a warning.

    The first host (normally 127.0.0.1) must succeed, otherwise no sockets are returned.
    """
    out: list[socket.socket] = []
    for i, h in enumerate(hosts):
        try:
            fam = socket.AF_INET6 if ":" in h else socket.AF_INET
            sk = socket.socket(fam, socket.SOCK_STREAM)
            sk.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sk.bind((h, port))
            sk.listen(2048)
            sk.set_inheritable(True)
            out.append(sk)
        except OSError as e:
            if i == 0:
                for s_ in out:
                    s_.close()
                typer.echo(f"error: cannot listen on {h}:{port}: {e}", err=True)
                return []
            typer.echo(f"WARN could not also listen on {h}:{port} ({e}); Prometheus in Docker may not reach "
                       f"the gateway", err=True)
    return out


# ---------------------------------------------------------------- status -------------------------
def collect_status(hours: int = 24) -> dict:
    from sqlalchemy import func, select

    from agentsdoc import db
    from agentsdoc.db import schema
    since = db.now() - timedelta(hours=hours)
    r, inc, rel, ch = schema.runs, schema.incidents, schema.releases, schema.chaos_events
    finished = r.c.status.in_(["success", "failed", "error"])
    with db.engine().connect() as c:
        total = c.execute(select(func.count()).select_from(r).where(r.c.started_at >= since)).scalar() or 0
        done = c.execute(select(func.count()).select_from(r)
                         .where(r.c.started_at >= since, finished)).scalar() or 0
        bad = c.execute(select(func.count()).select_from(r)
                        .where(r.c.started_at >= since, r.c.status.in_(["failed", "error"]))).scalar() or 0
        cost = c.execute(select(func.coalesce(func.sum(r.c.cost_usd), 0.0))
                         .where(r.c.started_at >= since)).scalar() or 0.0
        by_source = dict(c.execute(select(r.c.source, func.count()).where(r.c.started_at >= since)
                                   .group_by(r.c.source)).all())
        open_inc = c.execute(select(func.count()).select_from(inc)
                             .where(inc.c.status.in_(["open", "fixing"]))).scalar() or 0
        active_rel = c.execute(select(func.count()).select_from(rel).where(rel.c.status == "active")).scalar() or 0
        chaos_rows = c.execute(select(ch.c.ends_at).where(ch.c.stopped_at.is_(None))).all()
        sim_calls = c.execute(select(func.count()).select_from(schema.llm_calls).where(
            schema.llm_calls.c.created_at >= since, schema.llm_calls.c.provider_model.like("sim/%"))).scalar() or 0
    now = db.now()
    active_chaos = sum(1 for (ends,) in chaos_rows if ends is None or db.as_utc(ends) > now)
    return {"hours": hours, "runs": int(total), "finished": int(done), "failed": int(bad),
            "failure_rate": (bad / done) if done else None, "cost_usd": float(cost), "by_source": by_source,
            "open_incidents": int(open_inc), "active_releases": int(active_rel),
            "active_chaos": int(active_chaos), "sim_calls": int(sim_calls)}


# ---------------------------------------------------------------- commands -----------------------
def register(app: typer.Typer) -> None:
    @app.command("up")
    def up(skip_ollama: bool = typer.Option(False, "--skip-ollama", help="Do not check Ollama and its models"),
           wait: float = typer.Option(120.0, "--wait", help="Seconds to wait for Postgres to be healthy")):
        """Start the Docker services, create the tables, and check Ollama and its models."""
        cf = compose_file()
        if not cf.exists():
            typer.echo(f"error: {cf} not found (set AGENTSDOC_HOME to the repo root)", err=True)
            raise typer.Exit(1)
        if _run(compose_cmd("up", "-d")) != 0:
            typer.echo("error: docker compose up failed (is Docker running? try `docker info`)", err=True)
            raise typer.Exit(1)

        typer.echo("waiting for Postgres to be healthy ...")
        if not wait_for_postgres(wait):
            typer.echo(f"error: Postgres did not become healthy in {wait:.0f}s; see "
                       f"`docker compose -f {cf} logs postgres`", err=True)
            raise typer.Exit(1)
        url = settings().db_url
        if not url.startswith("postgres"):
            typer.echo(f"WARN: AGENTSDOC_DB_URL is {url}, not the compose Postgres; Grafana reads Postgres only. "
                       f"Set AGENTSDOC_DB_URL=postgresql+psycopg://agentsdoc:agentsdoc@localhost:5432/agentsdoc")
        ok, detail = init_database()
        if not ok:
            typer.echo(f"error: could not create tables in {_redact(url)}: {detail}", err=True)
            raise typer.Exit(1)
        typer.echo(f"OK   database ready: {_redact(detail)}")

        if not skip_ollama:
            reachable, _, missing = ollama_status()
            if not reachable:
                typer.echo(f"WARN Ollama is not reachable at {_ollama_api_base()}. Install it from ollama.com "
                           f"and start it (`ollama serve`, or open the app). Until then only free APIs or "
                           f"AGENTSDOC_BACKEND=sim can answer.")
                need = required_ollama_models()
                if need:
                    typer.echo("     Then pull the local models:")
                    for m in need:
                        typer.echo(f"       ollama pull {m}")
            elif missing:
                typer.echo("WARN some models in config/models.yaml are not pulled yet. Run:")
                for m in missing:
                    typer.echo(f"       ollama pull {m}")
            else:
                typer.echo("OK   Ollama is running and every model in config/models.yaml is pulled")
        if settings().backend == "sim":
            typer.echo("NOTE AGENTSDOC_BACKEND=sim: model answers come from the sim test double, not a real model.")
        typer.echo(NEXT_STEPS.format(**service_urls()))

    @app.command("down")
    def down(volumes: bool = typer.Option(False, "--volumes", "-v",
                                          help="Also delete the data volumes (Postgres, traces, metrics)")):
        """Stop the Docker services (data is kept unless --volumes)."""
        args = ["down"] + (["--volumes"] if volumes else [])
        rc = _run(compose_cmd(*args))
        if rc != 0:
            raise typer.Exit(rc)
        typer.echo("stack stopped" + (" and data volumes deleted" if volumes else " (data volumes kept)"))

    @app.command("doctor")
    def doctor(strict: bool = typer.Option(False, "--strict", help="Exit 1 if any check is FAIL")):
        """Check the database, trace pipeline, dashboards, gateway, Ollama models and API keys."""
        checks = run_doctor()
        typer.echo(format_table(checks))
        fails = [c for c in checks if c.status == FAIL]
        warns = [c for c in checks if c.status == WARN]
        typer.echo(f"\n{len(checks) - len(fails) - len(warns)} OK, {len(warns)} WARN, {len(fails)} FAIL")
        if strict and fails:
            raise typer.Exit(1)

    @app.command("gateway")
    def gateway(host: str = typer.Option("127.0.0.1", "--host", help="Interface to bind"),
                port: int = typer.Option(8787, "--port", help="Port to listen on"),
                docker_bridge: bool = typer.Option(
                    True, "--docker-bridge/--no-docker-bridge",
                    help="On Linux, also listen on the Docker bridge address so Prometheus in Docker can "
                         "scrape /metrics (Docker Desktop on macOS reaches 127.0.0.1 without this)"),
                log_level: str = typer.Option("warning", "--log-level")):
        """Serve the OpenAI-compatible gateway (agents use AGENTSDOC_GATEWAY_URL=http://localhost:8787)."""
        import uvicorn
        os.environ.setdefault("OTEL_SERVICE_NAME", "agentsdoc-gateway")
        s = settings()
        hosts = [host]
        if docker_bridge and host in ("127.0.0.1", "localhost") and sys.platform.startswith("linux"):
            bridge = docker_bridge_ip()
            if bridge and bridge not in hosts:
                hosts.append(bridge)
        socks = bind_sockets(hosts, port)
        if not socks:
            typer.echo(f"error: could not listen on port {port} at {', '.join(hosts)}", err=True)
            raise typer.Exit(1)
        where = ", ".join(f"http://{sk.getsockname()[0]}:{port}" for sk in socks)
        typer.echo(f"Agent's Doc gateway on {where}  (backend={s.backend}, db={_redact(s.db_url)}, "
                   f"otlp={s.otlp_endpoint if s.tracing else 'off'})")
        if s.backend == "sim":
            typer.echo("NOTE AGENTSDOC_BACKEND=sim: answers come from the sim test double, not a real model.")
        config = uvicorn.Config("agentsdoc.gateway.app:app", host=host, port=port, log_level=log_level)
        uvicorn.Server(config).run(sockets=socks)

    @app.command("status")
    def status(hours: int = typer.Option(24, "--hours", help="Look-back window for run counts")):
        """Counts: runs, failure rate and cost in the last day; open incidents, releases, chaos."""
        try:
            st = collect_status(hours)
        except Exception as e:  # noqa: BLE001
            typer.echo(f"error: database not reachable ({type(e).__name__}); try `agentsdoc up` or `agentsdoc doctor`",
                       err=True)
            raise typer.Exit(1)
        fr = "n/a" if st["failure_rate"] is None else f"{st['failure_rate']:.1%}"
        src = ", ".join(f"{k}={v}" for k, v in sorted(st["by_source"].items())) or "-"
        lines = [
            f"Last {hours}h",
            f"  runs              {st['runs']}  ({src})",
            f"  failure rate      {fr}  ({st['failed']} of {st['finished']} finished)",
            f"  cost              ${st['cost_usd']:.4f}  (list-price equivalent for local models)",
            "Now",
            f"  open incidents    {st['open_incidents']}",
            f"  active releases   {st['active_releases']}",
            f"  active chaos      {st['active_chaos']}",
        ]
        if st["sim_calls"]:
            lines.append(f"Note: {st['sim_calls']} model calls in this window were answered by the sim test "
                         f"double; these numbers are simulated (sim).")
        typer.echo("\n".join(lines))
