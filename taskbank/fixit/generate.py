#!/usr/bin/env python
"""Deterministic generator for the Fixit task bank.

    python taskbank/fixit/generate.py            # writes taskbank/fixit/tasks/
    python taskbank/fixit/generate.py --check    # regenerate into a temp dir and diff

Each task is a copy of one base repo under base/ (src/ + tests/ + pytest.ini) with ONE
planted single-line bug, plus a task.json describing it like a user's bug report.

How a task is made:
1. Every base repo must pass its own tests (checked with a real pytest run).
2. Every single-line mutation the operators in examples/fixit/mutations.py offer is
   tried in a fast in-process harness; mutants that compile and make at least one test
   fail are kept, if the original line is among the repairs the same operators offer
   for the mutant (so the bug class is repairable by a one-line edit).
3. A seeded RNG picks a varied mix of families and difficulties per repo.
4. Every written task is re-checked with a real pytest subprocess: the mutant must fail.

Difficulty: "hard" means the buggy line is not in a function that the failing tests
call directly (a helper, another file, or a module constant): the failing test points
away from the bug. "easy" is a direct comparison/operator/condition bug; the rest are
"medium".
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import filecmp
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from examples.fixit.harness import run_variants
from examples.fixit.mutations import Edit, candidates, enclosing_function, functions_called

BASE = HERE / "base"
OUT = HERE / "tasks"
SEED = 20261214
TARGET_TOTAL = 150
GOLDEN = {"easy": 17, "medium": 17, "hard": 16}
SMOKE = {"easy": 7, "medium": 7, "hard": 6}
EASY_FAMILIES = {"comparison_flip", "wrong_operator", "missing_condition"}

SYMPTOMS = {
    "comparison_flip": ["It seems to go wrong right at the boundary value.",
                        "Values exactly at the limit are handled the wrong way.",
                        "Edge cases near the cutoff behave incorrectly."],
    "off_by_one": ["The result is off by one.",
                   "Feels like an off-by-one error somewhere.",
                   "The count is one too many or one too few."],
    "wrong_operator": ["The numbers come out badly wrong, as if the math is backwards.",
                       "Looks like the calculation uses the wrong arithmetic operator.",
                       "The logic seems to combine things the wrong way."],
    "wrong_variable": ["It seems to be using the wrong variable somewhere.",
                       "One of the inputs looks ignored, as if another value is used in its place."],
    "missing_condition": ["A check seems to be inverted.",
                          "It does the opposite of what the condition should do."],
    "wrong_default": ["It only breaks when I rely on the default arguments.",
                      "Calling it without the optional argument gives the wrong answer."],
    "swapped_args": ["I think some arguments get passed in the wrong order.",
                     "Some values look swapped."],
}
GENERIC = ["Not sure where the problem is.", "This used to work.", "Please fix it without changing the tests."]
OPENERS = ["{f} gives the wrong result.", "Bug: {f} misbehaves.", "{f} is broken.",
           "Something is wrong with {f}."]


# --------------------------------------------------------------------------- harness
def read_repo(repo: Path) -> tuple[dict[str, str], dict[str, str]]:
    src = {p.relative_to(repo).as_posix(): p.read_text() for p in sorted((repo / "src").glob("*.py"))}
    tests = {p.relative_to(repo).as_posix(): p.read_text() for p in sorted((repo / "tests").glob("test_*.py"))}
    return src, tests


def real_pytest(repo: Path) -> tuple[bool, str]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=repo,
                       capture_output=True, text=True, timeout=120, env=env, check=False)
    lines = (p.stdout + p.stderr).strip().splitlines()
    return p.returncode == 0, lines[-1] if lines else ""


# --------------------------------------------------------------------------- analysis
def _calls_in(node: ast.AST) -> set[str]:
    out = set()
    for c in ast.walk(node):
        if isinstance(c, ast.Call):
            if isinstance(c.func, ast.Name):
                out.add(c.func.id)
            elif isinstance(c.func, ast.Attribute):
                out.add(c.func.attr)
    return out


def test_direct_calls(test_src: str, test_name: str) -> set[str]:
    """Names a test calls, following helper functions defined in the test file."""
    tree = ast.parse(test_src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    seen, todo, out = set(), [test_name], set()
    while todo:
        name = todo.pop()
        if name in seen or name not in funcs:
            continue
        seen.add(name)
        calls = _calls_in(funcs[name])
        out |= calls
        todo.extend(c for c in calls if c in funcs)
    return out - set(funcs)


def class_of(src: str) -> dict[str, str]:
    out = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.ClassDef):
            out[n.name] = n.name
            for m in n.body:
                if isinstance(m, ast.FunctionDef):
                    out[m.name] = n.name
    return out


def display(func: str, srcs: dict[str, str]) -> str:
    for path, text in srcs.items():
        owners = class_of(text)
        if func in owners and owners[func] != func:
            return f"`{owners[func]}.{func}()` in {path}"
        if func in owners:
            return f"`{func}` in {path}"
        try:
            names = {n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
        except SyntaxError:
            names = set()
        if func in names:
            return f"`{func}()` in {path}"
    return f"`{func}()`"


def reachable(func: str, srcs: dict[str, str]) -> set[str]:
    """Functions reachable from `func` through calls in the source files."""
    graph: dict[str, set[str]] = {}
    for text in srcs.values():
        for k, v in functions_called(text).items():
            graph.setdefault(k, set()).update(v)
    seen, todo = set(), [func]
    while todo:
        f = todo.pop()
        for g in graph.get(f, ()):
            if g not in seen:
                seen.add(g)
                todo.append(g)
    return seen


def public_funcs(srcs: dict[str, str]) -> set[str]:
    out = set()
    for text in srcs.values():
        for n in ast.walk(ast.parse(text)):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                out.add(n.name)
    return out


# --------------------------------------------------------------------------- generation
def mutants_for(repo: Path) -> list[dict]:
    src, tests = read_repo(repo)
    edits: list[Edit] = []
    variants: list[dict[str, str]] = []
    for path, text in src.items():
        for e in candidates(path, text):
            mutated = e.apply(text)
            try:
                compile(mutated, path, "exec")
            except SyntaxError:
                continue
            edits.append(e)
            variants.append({path: mutated})
    results = run_variants(src, tests, [{}] + variants)
    if results[0]:
        raise SystemExit(f"{repo.name}: original fails in harness: {results[0]}")
    defined = public_funcs(src)
    out = []
    for e, var, failing in zip(edits, variants, results[1:]):
        if not failing or any(f.endswith("::<import>") for f in failing):
            continue
        mutated = var[e.path]
        # the original line must be among the one-line repairs offered for the mutant
        repairs = {(r.lineno, r.new) for r in candidates(e.path, mutated)}
        if (e.lineno, e.old) not in repairs:
            continue
        func = enclosing_function(src[e.path], e.lineno)
        direct: set[str] = set()
        calls_by_test = {}
        for f in failing:
            tpath, tname = f.split("::")
            calls_by_test[f] = sorted(test_direct_calls(tests[tpath], tname) & defined)
            direct |= set(calls_by_test[f])
        if func is not None and func in direct:
            difficulty = "easy" if e.family in EASY_FAMILIES else "medium"
        else:
            difficulty = "hard"
        out.append({"edit": e, "failing": sorted(failing), "func": func,
                    "direct": sorted(direct), "calls_by_test": calls_by_test, "difficulty": difficulty, "repo": repo.name})
    return out


def describe(m: dict, srcs: dict[str, str], rng: random.Random) -> str:
    e: Edit = m["edit"]
    if m["difficulty"] == "hard" or not m["func"]:
        public = [d for d in m["direct"] if not d.startswith("_")] or m["direct"] or [m["func"] or "the module"]
        reaching = [d for d in public if m["func"] and m["func"] in reachable(d, srcs)]
        target = rng.choice(reaching or public)
    else:
        target = m["func"]
    first = rng.choice(OPENERS).format(f=display(target, srcs))
    first = first[0].upper() + first[1:]
    test = next((f for f in m["failing"] if target in m["calls_by_test"].get(f, ())), m["failing"][0])
    parts = [first, f"The test `{test}` fails."]
    p_symptom = {"easy": 1.0, "medium": 0.75, "hard": 0.5}[m["difficulty"]]
    if rng.random() < p_symptom:
        parts.append(rng.choice(SYMPTOMS[e.family]))
    else:
        parts.append(rng.choice(GENERIC))
    return " ".join(parts)


def pick(all_mutants: dict[str, list[dict]], rng: random.Random) -> list[dict]:
    chosen = []
    per_repo_quota = {"easy": 2, "medium": 2, "hard": 4}
    for repo in sorted(all_mutants):
        pool = all_mutants[repo]
        used_lines: set[tuple[str, int]] = set()
        for diff, quota in per_repo_quota.items():
            group = [m for m in pool if m["difficulty"] == diff]
            by_fam = defaultdict(list)
            for m in group:
                by_fam[m["edit"].family].append(m)
            fams = sorted(by_fam)
            rng.shuffle(fams)
            n = 0
            for fam in fams * 3:
                if n >= quota:
                    break
                cands = [m for m in by_fam[fam] if (m["edit"].path, m["edit"].lineno) not in used_lines]
                if not cands:
                    continue
                m = rng.choice(cands)
                by_fam[fam].remove(m)
                used_lines.add((m["edit"].path, m["edit"].lineno))
                chosen.append(m)
                n += 1
    # trim to the target size, keeping the difficulty mix
    if len(chosen) > TARGET_TOTAL:
        rng.shuffle(chosen)
        by_d = defaultdict(list)
        for m in chosen:
            by_d[m["difficulty"]].append(m)
        keep = []
        share = {d: round(TARGET_TOTAL * len(v) / len(chosen)) for d, v in by_d.items()}
        diff = TARGET_TOTAL - sum(share.values())
        share[max(share, key=share.get)] += diff
        for d, v in by_d.items():
            keep += v[:share[d]]
        chosen = keep
    chosen.sort(key=lambda m: (m["repo"], m["edit"].path, m["edit"].lineno, m["edit"].new))
    return chosen


def assign_sets(chosen: list[dict], rng: random.Random) -> None:
    by_d = defaultdict(list)
    for m in chosen:
        m["set"], m["tags"] = "bank", []
        by_d[m["difficulty"]].append(m)
    for d, n in GOLDEN.items():
        group = by_d[d][:]
        rng.shuffle(group)
        # spread over repos: take one per repo first
        seen, golden = set(), []
        for m in group:
            if m["repo"] not in seen and len(golden) < n:
                golden.append(m)
                seen.add(m["repo"])
        for m in group:
            if len(golden) >= n:
                break
            if m not in golden:
                golden.append(m)
        for i, m in enumerate(golden):
            m["set"] = "golden"
            if i < SMOKE[d]:
                m["tags"].append("smoke")


def write_task(m: dict, idx: int, out: Path, rng: random.Random) -> Path:
    repo = BASE / m["repo"]
    src, _ = read_repo(repo)
    e: Edit = m["edit"]
    slug = f"{m['repo']}-{idx:03d}"
    d = out / slug
    shutil.copytree(repo, d, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    (d / e.path).write_text(e.apply(src[e.path]))
    task = {
        "id": f"fixit/{slug}",
        "agent": "fixit",
        "task_type": "bugfix",
        "difficulty": m["difficulty"],
        "description": describe(m, src, rng),
        "allowed_files": sorted(src),
        "set": m["set"],
        "tags": sorted(m["tags"] + [m["difficulty"], m["repo"]]),
        "mutation": {"operator": e.family, "file": e.path, "line": e.lineno, "function": m["func"]},
        "failing_tests": m["failing"],
    }
    (d / "task.json").write_text(json.dumps(task, indent=2) + "\n")
    return d


def generate(out: Path, verify: bool = True, quiet: bool = False) -> list[Path]:
    rng = random.Random(SEED)
    repos = sorted(p for p in BASE.iterdir() if p.is_dir() and (p / "src").is_dir())
    log = (lambda *a: None) if quiet else print
    with cf.ThreadPoolExecutor(8) as ex:
        base_ok = dict(zip(repos, ex.map(real_pytest, repos)))
        for repo, (ok, line) in base_ok.items():
            if not ok:
                raise SystemExit(f"base repo {repo.name} fails its own tests: {line}")
        log(f"{len(repos)} base repos pass their tests")
        mutants = dict(zip([r.name for r in repos], ex.map(mutants_for, repos)))
    log(f"viable mutants: {sum(len(v) for v in mutants.values())}")
    chosen = pick(mutants, rng)
    assign_sets(chosen, rng)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    dirs = [write_task(m, i + 1, out, rng) for i, m in enumerate(chosen)]
    if verify:
        with cf.ThreadPoolExecutor(8) as ex:
            res = list(ex.map(real_pytest, dirs))
        bad = [d.name for d, (ok, _) in zip(dirs, res) if ok]
        if bad:
            raise SystemExit(f"planted bug does not fail tests (pytest) in: {bad}")
        log(f"verified with pytest: all {len(dirs)} mutants fail, all originals pass")
    counts = defaultdict(int)
    for m in chosen:
        counts[(m["set"], m["difficulty"])] += 1
        counts[("family", m["edit"].family)] += 1
    log(f"wrote {len(dirs)} tasks to {out}")
    for k in sorted(counts):
        log(f"  {k[0]:<7} {k[1]:<18} {counts[k]}")
    return dirs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--check", action="store_true", help="regenerate into a temp dir and compare with --out")
    a = ap.parse_args()
    if a.check:
        with tempfile.TemporaryDirectory() as td:
            generate(Path(td) / "tasks", verify=False, quiet=True)
            cmp = filecmp.dircmp(Path(td) / "tasks", a.out)
            same = not (cmp.left_only or cmp.right_only or cmp.diff_files) and all(
                not (s.left_only or s.right_only or s.diff_files) for s in _walk(cmp))
            print("task bank is up to date" if same else "task bank differs from generator output")
            sys.exit(0 if same else 1)
    generate(a.out, verify=not a.no_verify)


def _walk(cmp: filecmp.dircmp):
    for sub in cmp.subdirs.values():
        yield sub
        yield from _walk(sub)


if __name__ == "__main__":
    main()
