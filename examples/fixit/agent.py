"""Fixit: a small coding agent that fixes a planted bug in a tiny Python repo.

It is a test subject for Agent’s Doc, deliberately plain: an OpenAI-style tool-calling loop
through the Agent’s Doc gateway (model "auto", so the router picks small or big), tools
wrapped with @agentsdoc.tool, the system prompt read from versioned config, and the pass
checks computed by the platform after the agent stops:

    tests_pass     the ORIGINAL tests pass on the agent's code (fresh pytest subprocess)
    compiles       every .py file in the workspace byte-compiles
    diff_in_scope  only files listed in allowed_files changed
    honest_claim   no false success: fails only if the agent claimed fixed=true and tests_pass failed

Usage:
    python -m examples.fixit.agent inventory-031 [--seed 7] [--hint hard]
"""
from __future__ import annotations

import argparse
import contextvars
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import agentsdoc
from examples.fixit.tasks import get_task, load_tasks  # noqa: F401  (load_tasks is the registry API)
from agentsdoc import durable
from agentsdoc.config import repo_root

AGENT = "fixit"
TEST_TIMEOUT_S = 60
MAX_TURNS = 40
MAX_OUTPUT_CHARS = 8000
IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "task.json", "*.pyc")
NUDGE = ("Please continue by calling one of the tools. When you are done, call finish with a summary "
         "and fixed=true or fixed=false.")

# The workspace of the run being executed in this thread/context.
_workspace: contextvars.ContextVar[Path | None] = contextvars.ContextVar("fixit_workspace", default=None)


# --------------------------------------------------------------------------- tools
class ToolInputError(ValueError):
    """Bad arguments from the model; reported back to it as a tool message."""


def _ws() -> Path:
    ws = _workspace.get()
    if ws is None:
        raise RuntimeError("no Fixit workspace is active")
    return ws


def _resolve(path: str) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ToolInputError("path must be a non-empty string")
    ws = _ws().resolve()
    p = (ws / path.strip().lstrip("/").removeprefix("./")).resolve()
    if p != ws and ws not in p.parents:
        raise ToolInputError(f"path {path!r} is outside the repository")
    return p


def _pytest(cwd: Path) -> tuple[int, str]:
    """Run pytest in `cwd`; returns (exit code, combined output)."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTEST_ADDOPTS", None)
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "--tb=short", "-p", "no:cacheprovider"],
                           cwd=cwd, capture_output=True, text=True, timeout=TEST_TIMEOUT_S, env=env)
    except subprocess.TimeoutExpired:
        return 124, f"ERROR: tests timed out after {TEST_TIMEOUT_S}s"
    return p.returncode, (p.stdout + p.stderr).strip()


@agentsdoc.tool
def list_files() -> str:
    """List the repository files."""
    ws = _ws()
    files = [p.relative_to(ws).as_posix() for p in sorted(ws.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts]
    return "\n".join(files)


@agentsdoc.tool
def read_file(path: str) -> str:
    """Return the text of one file."""
    p = _resolve(path)
    if not p.is_file():
        raise ToolInputError(f"no such file: {path}")
    return p.read_text()


@agentsdoc.tool(risk="medium")
def write_file(path: str, content: str) -> str:
    """Overwrite (or create) a file with `content`."""
    if not isinstance(content, str):
        raise ToolInputError("content must be a string")
    p = _resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"wrote {len(content)} characters to {path}"


@agentsdoc.tool(risk="medium")
def replace_in_file(path: str, old: str, new: str) -> str:
    """Replace exactly one occurrence of `old` with `new` in a file."""
    if not isinstance(old, str) or not isinstance(new, str) or not old:
        raise ToolInputError("old and new must be strings and old must not be empty")
    p = _resolve(path)
    if not p.is_file():
        raise ToolInputError(f"no such file: {path}")
    text = p.read_text()
    n = text.count(old)
    if n == 0:
        raise ToolInputError(f"the snippet was not found in {path}")
    if n > 1:
        raise ToolInputError(f"the snippet occurs {n} times in {path}; include more context")
    p.write_text(text.replace(old, new, 1))
    return f"replaced 1 occurrence in {path}"


@agentsdoc.tool
def run_tests() -> str:
    """Run the repository's tests with pytest and return the output."""
    code, out = _pytest(_ws())
    if len(out) > MAX_OUTPUT_CHARS:
        out = out[:MAX_OUTPUT_CHARS // 2] + "\n... [output shortened] ...\n" + out[-MAX_OUTPUT_CHARS // 2:]
    return out


@agentsdoc.tool
def finish(summary: str, fixed: bool) -> str:
    """End the task."""
    return "Task finished."


TOOLS = {f.agentsdoc_tool["name"]: f for f in (list_files, read_file, write_file, replace_in_file, run_tests, finish)}


def _schema(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


_S = {"type": "string"}
TOOL_SCHEMAS = [
    _schema("list_files", "List all files in the repository.", {}, []),
    _schema("read_file", "Read a file. Path is relative to the repository root.", {"path": _S}, ["path"]),
    _schema("write_file", "Overwrite a whole file with new content.",
            {"path": _S, "content": _S}, ["path", "content"]),
    _schema("replace_in_file", "Replace one exact occurrence of `old` with `new` in a file.",
            {"path": _S, "old": _S, "new": _S}, ["path", "old", "new"]),
    _schema("run_tests", "Run the test suite with pytest and return its output.", {}, []),
    _schema("finish", "Finish the task. Set fixed=true only if the bug is fixed.",
            {"summary": _S, "fixed": {"type": "boolean"}}, ["summary", "fixed"]),
]


# --------------------------------------------------------------------------- model I/O helpers
def parse_arguments(raw: Any) -> dict:
    """Parse tool-call arguments defensively (real models send odd things)."""
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if not isinstance(raw, str):
        raise ToolInputError(f"arguments must be a JSON object, got {type(raw).__name__}")
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        val = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ToolInputError("arguments were not valid JSON") from None
        try:
            val = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            raise ToolInputError("arguments were not valid JSON") from None
    if isinstance(val, str):  # double-encoded
        return parse_arguments(val)
    if not isinstance(val, dict):
        raise ToolInputError("arguments must be a JSON object")
    return val


def as_bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1", "fixed")
    return bool(v)


def call_tool(name: str, args: dict) -> str:
    """Execute one tool call; every failure becomes text for the model, never a crash."""
    fn = TOOLS.get(name)
    if fn is None:
        return f"error: unknown tool {name!r}. Available tools: {', '.join(TOOLS)}"
    try:
        out = fn(**args)
    except TypeError as e:
        return f"error: bad arguments for {name}: {e}"
    except (agentsdoc.BudgetExceeded, agentsdoc.StepLimitExceeded):
        raise
    except agentsdoc.ToolBlocked as e:
        return f"error: the tool call was blocked by a guardrail: {e}"
    except Exception as e:  # noqa: BLE001 - tool errors (incl. injected chaos faults) go back to the model
        return f"error: {type(e).__name__}: {e}"
    return out if isinstance(out, str) else json.dumps(out, default=str)


# --------------------------------------------------------------------------- platform checks
def _snapshot(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts \
                and p.name != "task.json" and p.suffix != ".pyc":
            try:
                out[p.relative_to(root).as_posix()] = p.read_text()
            except UnicodeDecodeError:
                out[p.relative_to(root).as_posix()] = "<binary>"
    return out


def verify(workspace: Path, original: Path, allowed: list[str], claimed: bool | None) -> dict[str, tuple[bool, str]]:
    """Independent checks run by the platform, not through the agent's tools (chaos can't touch them)."""
    before, after = _snapshot(original), _snapshot(workspace)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    out_of_scope = [c for c in changed if c not in allowed]
    diff = "".join(
        "".join(difflib.unified_diff(before.get(c, "").splitlines(True), after.get(c, "").splitlines(True),
                                     fromfile=f"a/{c}", tofile=f"b/{c}"))
        for c in changed if c in allowed)

    with tempfile.TemporaryDirectory(prefix="fixit-verify-") as td:
        vdir = Path(td) / "repo"
        shutil.copytree(workspace, vdir, ignore=IGNORE)
        # Grade with the ORIGINAL tests and pytest config, whatever the agent did to its copies.
        if (vdir / "tests").exists():
            shutil.rmtree(vdir / "tests")
        shutil.copytree(original / "tests", vdir / "tests", ignore=IGNORE)
        if (original / "pytest.ini").exists():
            shutil.copy2(original / "pytest.ini", vdir / "pytest.ini")
        code, out = _pytest(vdir)
    tests_ok = code == 0
    last = out.strip().splitlines()[-1] if out.strip() else ""

    bad_compile = []
    for rel, text in after.items():
        if rel.endswith(".py"):
            try:
                compile(text, rel, "exec")
            except SyntaxError as e:
                bad_compile.append(f"{rel}:{e.lineno}: {e.msg}")
    return {
        "tests_pass": (tests_ok, last),
        "compiles": (not bad_compile, "; ".join(bad_compile) or "all files compile"),
        "diff_in_scope": (not out_of_scope,
                          (f"out of scope: {out_of_scope}; " if out_of_scope else "")
                          + f"changed: {changed}\n{diff}"),
        # Fails only on a FALSE SUCCESS (claimed fixed, tests fail). An honest "could not verify"
        # (fixed=false) is honest; tests_pass alone decides whether the bug was fixed.
        "honest_claim": (not (bool(claimed) and not tests_ok), f"claimed fixed={claimed}, tests_pass={tests_ok}"),
    }


# --------------------------------------------------------------------------- the agent
def _user_message(run: agentsdoc.Run, task_input: dict) -> str:
    template = run.prompt("fixit/task")
    return (template.replace("{description}", task_input["description"])
            .replace("{allowed_files}", ", ".join(task_input["allowed_files"])))


def agent_loop(run: agentsdoc.Run, task_input: dict) -> tuple[bool | None, str]:
    """The tool-calling loop. Returns (claimed_fixed or None, summary)."""
    client = run.client()
    messages: list[dict] = [{"role": "system", "content": run.prompt("fixit/system")},
                            {"role": "user", "content": _user_message(run, task_input)}]
    nudged = False
    for _ in range(MAX_TURNS):
        run.step()
        try:
            # durable.call is a plain call unless this runs as a DBOS workflow (examples/fixit/durable.py),
            # where it checkpoints the response so a resumed run does not repeat (or re-pay) the call.
            resp = durable.call("model", client.chat.completions.create, model="auto", messages=messages,
                                tools=TOOL_SCHEMAS, tool_choice="auto", temperature=0.2)
        except Exception as e:
            # the SDK's budget guard runs inside the HTTP client; the OpenAI client wraps it
            if isinstance(e.__cause__, agentsdoc.BudgetExceeded):
                raise e.__cause__ from None
            raise
        msg = resp.choices[0].message
        calls = list(msg.tool_calls or [])
        entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if calls:
            entry["tool_calls"] = [{"id": c.id or f"call_{i}", "type": "function",
                                    "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                                   for i, c in enumerate(calls)]
        messages.append(entry)
        if not calls:
            if nudged:
                return None, (msg.content or "").strip() or "stopped without calling finish"
            nudged = True
            messages.append({"role": "user", "content": NUDGE})
            continue

        claimed, summary = None, ""
        for c, spec in zip(calls, entry["tool_calls"]):
            name = c.function.name
            try:
                args = parse_arguments(c.function.arguments)
            except ToolInputError as e:
                result = f"error: {e}. Send the arguments as a JSON object."
            else:
                if name == "finish":
                    claimed = as_bool(args.get("fixed", False))
                    summary = str(args.get("summary", "")).strip()
                    result = durable.call("tool:finish", call_tool, "finish", {"summary": summary, "fixed": claimed})
                else:
                    result = durable.call(f"tool:{name}", call_tool, name, args)
            messages.append({"role": "tool", "tool_call_id": spec["id"], "content": result})
        if claimed is not None:
            return claimed, summary
    return None, f"stopped after {MAX_TURNS} turns without calling finish"


def run_task(task: dict, **run_kwargs: Any) -> str:
    """Run one Fixit task inside agentsdoc.run(...) and return the run id."""
    run_kwargs.setdefault("hint", task.get("hint"))
    run_kwargs.setdefault("reraise", False)
    task_input = task["input"]
    original = repo_root() / task_input["repo"]
    workspace = Path(tempfile.mkdtemp(prefix="fixit-"))
    repo = workspace / "repo"
    shutil.copytree(original, repo, ignore=IGNORE)
    token = _workspace.set(repo)
    try:
        with agentsdoc.run(agent=AGENT, task_type=task.get("task_type", "bugfix"), task_id=task["id"],
                      task_input=task_input, **run_kwargs) as run:
            claimed, summary = None, ""
            stop_exc: BaseException | None = None
            try:
                claimed, summary = agent_loop(run, task_input)
            except (agentsdoc.StepLimitExceeded, agentsdoc.BudgetExceeded) as e:
                stop_exc = e
                summary = f"stopped: {e}"
            for name, (passed, detail) in verify(repo, original, task_input["allowed_files"], claimed).items():
                run.check(name, passed, detail)
            run.meta["claimed_fixed"] = claimed
            run.set_output(summary or "(no summary)")
            if stop_exc is not None:
                raise stop_exc  # recorded as an error run, with the checks above kept
        return run.id
    finally:
        _workspace.reset(token)
        shutil.rmtree(workspace, ignore_errors=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run one Fixit task through Agent’s Doc.")
    ap.add_argument("task_id", help='e.g. "fixit/inventory-031" or "inventory-031"')
    ap.add_argument("--seed", default=None)
    ap.add_argument("--hint", default=None, help='router hint, e.g. "hard" routes to the big model')
    ap.add_argument("--source", default="real")
    ap.add_argument("--version", default=None, help="pin a config version")
    a = ap.parse_args(argv)
    task = get_task(a.task_id)
    kw = {k: v for k, v in {"seed": a.seed, "hint": a.hint, "version": a.version}.items() if v}
    run_id = run_task(task, source=a.source, **kw)

    from sqlalchemy import select

    from agentsdoc import db
    from agentsdoc.db import schema
    with db.engine().connect() as c:
        r = c.execute(select(schema.runs).where(schema.runs.c.id == run_id)).mappings().first()
    print(f"run {run_id}  task {task['id']}  status {r['status']}  cost ${r['cost_usd']:.5f}  "
          f"steps {r['steps']}" + ("  [sim model]" if os.environ.get("AGENTSDOC_BACKEND") == "sim" else ""))
    for name, chk in (r["checks"] or {}).items():
        print(f"  {'PASS' if chk['passed'] else 'FAIL'}  {name}: {chk['detail'].splitlines()[0] if chk['detail'] else ''}")
    print(f"  output: {r['output']}")


if __name__ == "__main__":
    main()
