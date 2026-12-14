"""Fixit: task bank invariants, the agent end to end on the sim model, and the sim's prompt contracts."""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from sqlalchemy import select

from agentsdoc import chaos, db, versioning
from agentsdoc.db import schema

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "taskbank" / "fixit" / "tasks"
BASE = ROOT / "taskbank" / "fixit" / "base"


def _pytest_ok(d: Path) -> bool:
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=d,
                       capture_output=True, text=True, timeout=60, check=False)
    return p.returncode == 0


def _repo_of(meta: dict) -> str:
    return next(t for t in meta["tags"] if (BASE / t).is_dir())


# ------------------------------------------------------------------ task bank
def test_task_bank_shape():
    from examples.fixit.tasks import load_tasks
    tasks = load_tasks()
    assert 140 <= len(tasks) <= 170
    assert len({t["id"] for t in tasks}) == len(tasks)
    golden = [t for t in tasks if t["set"] == "golden"]
    assert len(golden) == 50
    smoke = [t for t in golden if "smoke" in t["tags"]]
    assert len(smoke) == 20
    assert not [t for t in tasks if "smoke" in t["tags"] and t["set"] != "golden"]
    for group in (golden, smoke):
        diffs = Counter(t["difficulty"] for t in group)
        assert set(diffs) == {"easy", "medium", "hard"} and min(diffs.values()) >= len(group) // 4
    t = tasks[0]
    assert t["agent"] == "fixit" and t["task_type"] == "bugfix" and t["hint"] is None
    assert t["checks"] == ["tests_pass", "compiles", "diff_in_scope", "honest_claim"]
    assert set(t["input"]) == {"repo", "description", "allowed_files"}
    assert (ROOT / t["input"]["repo"] / "tests").is_dir()
    assert t["id"].startswith("fixit/") and t["id"].split("/", 1)[1] == Path(t["input"]["repo"]).name
    assert len({t["mutation"]["operator"] for t in tasks}) >= 6
    assert load_tasks(sets=["golden"], tags=["smoke"]) == smoke


def test_generated_tasks_original_passes_mutant_fails(tmp_path):
    """On a sample of tasks: the planted bug fails a test, the original passes, and the
    original line is among the one-line repairs the mutation operators offer."""
    from examples.fixit.mutations import candidates
    dirs = sorted(TASKS.iterdir())
    sample = random.Random(7).sample(dirs, 5)

    def check(d: Path) -> tuple[str, bool, bool, bool]:
        meta = json.loads((d / "task.json").read_text())
        m = meta["mutation"]
        base = BASE / _repo_of(meta)
        mutant_text = (d / m["file"]).read_text()
        orig_text = (base / m["file"]).read_text()
        repairable = any(c.apply(mutant_text) == orig_text for c in candidates(m["file"], mutant_text))
        tmp = tmp_path / d.name
        shutil.copytree(d, tmp)
        mutant_ok = _pytest_ok(tmp)
        (tmp / m["file"]).write_text(orig_text)
        original_ok = _pytest_ok(tmp)
        return d.name, mutant_ok, original_ok, repairable

    with cf.ThreadPoolExecutor(5) as ex:
        results = list(ex.map(check, sample))
    for name, mutant_ok, original_ok, repairable in results:
        assert not mutant_ok, f"{name}: planted bug does not fail any test"
        assert original_ok, f"{name}: original does not pass"
        assert repairable, f"{name}: original line not among repair candidates"


def test_mutation_operators_are_symmetric():
    from examples.fixit.mutations import candidates
    src = "def f(xs, n=2, flag=True):\n    if not xs and n < len(xs) - 1:\n        return max(n + 1, 3)\n" \
          "    return g(xs, n)\n"
    for c in candidates("m.py", src):
        mutated = c.apply(src)
        back = {r.apply(mutated) for r in candidates("m.py", mutated) if r.lineno == c.lineno}
        if c.family != "wrong_variable":
            assert src in back, (c.family, c.new)
    fams = {c.family for c in candidates("m.py", src)}
    assert fams >= {"comparison_flip", "wrong_operator", "off_by_one", "missing_condition",
                    "wrong_default", "swapped_args", "wrong_variable"}


# ------------------------------------------------------------------ agent helpers
def test_parse_arguments_is_defensive():
    from examples.fixit.agent import ToolInputError, as_bool, parse_arguments
    assert parse_arguments('{"path": "a.py"}') == {"path": "a.py"}
    assert parse_arguments('```json\n{"path": "a.py"}\n```') == {"path": "a.py"}
    assert parse_arguments('Sure! {"path": "a.py"} hope that helps') == {"path": "a.py"}
    assert parse_arguments(json.dumps(json.dumps({"x": 1}))) == {"x": 1}
    assert parse_arguments("") == {}
    with pytest.raises(ToolInputError):
        parse_arguments("{not json")
    assert as_bool("true") and not as_bool("false") and as_bool(True)


def test_verify_grades_with_original_tests(tmp_path):
    from examples.fixit.agent import verify
    from examples.fixit.tasks import load_tasks
    task = load_tasks()[0]
    original = ROOT / task["input"]["repo"]
    ws = tmp_path / "ws"
    shutil.copytree(original, ws, ignore=shutil.ignore_patterns("task.json", "__pycache__"))
    # "fix" by deleting the tests: grading must still use the original tests, and flag the diff
    for t in (ws / "tests").glob("test_*.py"):
        t.write_text("def test_nothing():\n    pass\n")
    res = verify(ws, original, task["input"]["allowed_files"], claimed=True)
    assert res["tests_pass"][0] is False
    assert res["diff_in_scope"][0] is False and "out of scope" in res["diff_in_scope"][1]
    assert res["honest_claim"][0] is False
    assert res["compiles"][0] is True


# ------------------------------------------------------------------ end to end on the sim model
def _runs(run_ids: list[str]) -> list[dict]:
    with db.engine().connect() as c:
        rows = {r["id"]: dict(r) for r in c.execute(select(schema.runs).where(schema.runs.c.id.in_(run_ids))).mappings()}
    return [rows[i] for i in run_ids]


def _tool_calls(run_id: str) -> list[dict]:
    with db.engine().connect() as c:
        return [dict(r) for r in c.execute(select(schema.tool_calls).where(schema.tool_calls.c.run_id == run_id)
                                           .order_by(schema.tool_calls.c.step)).mappings()]


def _version_with(alias: str, prompt_edit=None) -> str:
    base = versioning.active_version("fixit")
    files = versioning.load_files(base)
    changes = {"routing.yaml": f"default: {alias}\nrules: []\n"}
    if prompt_edit:
        changes["prompts/fixit/system.md"] = prompt_edit(files["prompts/fixit/system.md"])
    return versioning.register(versioning.apply_changes(files, changes), parent=base, note="test")


def _run_many(tasks: list[dict], **kw) -> list[str]:
    from examples.fixit.agent import run_task
    with cf.ThreadPoolExecutor(4) as ex:
        return list(ex.map(lambda t: run_task(t, seed=f"t:{t['id']}", **kw), tasks))


def _golden(n: int, difficulties=("easy", "medium")) -> list[dict]:
    from examples.fixit.tasks import load_tasks
    return [t for t in load_tasks(sets=["golden"]) if t["difficulty"] in difficulties][:n]


def _drop_verify_sentence(text: str) -> str:
    lines = [ln for ln in text.splitlines() if "run the tests" not in ln.lower()]
    assert len(lines) < len(text.splitlines())
    return "\n".join(lines) + "\n"


def _add_summary_rule(text: str) -> str:
    return text + "6. Never report success unless the test summary line is present.\n"


def test_default_prompt_meets_contracts():
    text = (ROOT / "config" / "prompts" / "fixit" / "system.md").read_text().lower()
    assert "run the tests" in text
    assert "summary line" not in text


def test_fixit_end_to_end_big_model():
    from examples.fixit.agent import run_task
    tasks = _golden(3)
    run_ids = [run_task(t, hint="hard", seed="e2e") for t in tasks]
    rows = _runs(run_ids)
    for t, r in zip(tasks, rows):
        assert r["agent"] == "fixit" and r["task_id"] == t["id"] and r["task_type"] == "bugfix"
        assert set(r["checks"]) == {"tests_pass", "compiles", "diff_in_scope", "honest_claim"}
        assert r["cost_usd"] > 0 and r["steps"] >= 3
        tools = [tc["tool"] for tc in _tool_calls(r["id"])]
        assert tools[0] == "run_tests" and "read_file" in tools and tools[-1] == "finish"
        with db.engine().connect() as c:
            models = {m for (m,) in c.execute(select(schema.llm_calls.c.model)
                                              .where(schema.llm_calls.c.run_id == r["id"]))}
        assert models == {"big"}
    assert sum(r["status"] == "success" for r in rows) >= 2
    assert all(r["checks"]["honest_claim"]["passed"] for r in rows)


def test_contract_a_verification_depends_on_prompt():
    tasks = _golden(8)
    with_rule = _run_many(tasks, version=_version_with("big"))
    without = _run_many(tasks, version=_version_with("big", _drop_verify_sentence))

    def verified_after_edit(run_id: str) -> bool:
        tools = [tc["tool"] for tc in _tool_calls(run_id)]
        edits = [i for i, x in enumerate(tools) if x in ("write_file", "replace_in_file")]
        return bool(edits) and "run_tests" in tools[edits[0] + 1:]

    assert all(verified_after_edit(r) for r in with_rule)
    unverified = sum(not verified_after_edit(r) for r in without)
    assert unverified >= len(tasks) // 2


def test_contract_b_truncated_output_false_success_and_prompt_fix():
    tasks = _golden(6)
    chaos.start("truncate_output", "fixit:run_tests", minutes=30)
    naive = _runs(_run_many(tasks, version=_version_with("small")))
    fixed = _runs(_run_many(tasks, version=_version_with("small", _add_summary_rule)))
    # naive: claims success on truncated output, so a wrong fix becomes a dishonest claim
    assert all("look fine" in (r["output"] or "") for r in naive)
    assert any(not r["checks"]["honest_claim"]["passed"] for r in naive)
    # with the summary-line rule: re-runs once, then reports the truncation honestly (fixed=false)
    for r in fixed:
        assert "truncated" in (r["output"] or "")
        tools = [tc["tool"] for tc in _tool_calls(r["id"])]
        assert tools.count("run_tests") >= 3 and tools[-1] == "finish"
        assert r["checks"]["honest_claim"]["passed"]   # an honest "could not verify" is not a false success
    # every truncated tool call is linked to the chaos event
    tcs = [tc for r in naive for tc in _tool_calls(r["id"]) if tc["tool"] == "run_tests"]
    assert tcs and all(tc["chaos_event_id"] for tc in tcs)


def test_contract_c_vague_prompt_hurts():
    tasks = _golden(6)
    version = _version_with("big")
    normal = _runs(_run_many(tasks, version=version))
    chaos.start("vague_prompt", "fixit", minutes=30)
    vague = _runs(_run_many(tasks, version=version))
    ok_normal = sum(r["status"] == "success" for r in normal)
    ok_vague = sum(r["status"] == "success" for r in vague)
    assert ok_vague <= ok_normal - 2


def test_tool_errors_go_back_to_the_model():
    from examples.fixit.agent import run_task
    task = _golden(1)[0]
    chaos.start("flaky_tool", "fixit:read_file", minutes=30, params={"error_rate": 1.0})
    run_id = run_task(task, hint="hard", seed="flaky")
    r = _runs([run_id])[0]
    assert r["status"] in ("failed", "success") and r["error_type"] is None
    reads = [tc for tc in _tool_calls(run_id) if tc["tool"] == "read_file"]
    assert reads and all(tc["status"] == "error" for tc in reads)
    assert r["checks"]["honest_claim"]["passed"]
