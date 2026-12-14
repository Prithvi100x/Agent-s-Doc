"""Sim policy for Fixit: plays the model, deterministically, from the conversation alone.

This is a TEST DOUBLE, not a language model. It only sees what a real model would see
(the messages and tool schemas); it never opens task.json or the original source. Its
"reasoning" is mutation reversal: it enumerates candidate one-line repairs of the code
it has read (examples/fixit/mutations.py), ranks them with model-like heuristics (where
the failing test and traceback point, what the bug report says), edits, verifies, and
retries. Capability depends on the tier (ctx.skill): "big" follows calls into helpers
and other modules, ranks with less noise and retries more; "small" mostly looks only
where the test points, ranks noisily, retries less and sometimes gives up.

Prompt contracts other parts of Agent's Doc rely on (the eval gate and the self-healing demo):
  a. If the system prompt says to "run the tests" (any case), the sim always verifies with
     run_tests after an edit. Without that phrase it usually calls finish(fixed=true)
     right after editing, unverified.
  b. If the latest run_tests output after an edit has no pytest summary line ("N passed",
     "N failed", "error"), the sim takes it as "looks fine" and claims fixed=true, unless
     the system prompt contains "summary line": then it re-runs the tests once and, if the
     summary is still missing, finishes with fixed=false saying the output was truncated.
     Tool output that itself says it was truncated is treated the same honest way.
  c. If the system prompt mentions neither tools nor tests (chaos "vague_prompt"), the sim
     behaves much worse: it often answers without tools and then claims success unedited.
Random choices that must stay stable across turns (ranking noise, give-up decisions) are
seeded from the run's seed or run id; per-turn choices use ctx.rng.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field

from examples.fixit.harness import run_variants
from examples.fixit.mutations import Edit, candidates, functions_called
from agentsdoc.llm import sim
from agentsdoc.llm.sim import SimContext, tool_call

SUMMARY_RE = re.compile(r"\b\d+ (passed|failed|errors?)\b|^ERROR\b|no tests ran", re.MULTILINE | re.IGNORECASE)
FAILED_RE = re.compile(r"\b\d+ (failed|errors?)\b|^ERROR\b", re.MULTILINE | re.IGNORECASE)
FAILED_TEST_RE = re.compile(r"(tests/[\w/]+\.py)::(\w+)")
HEADER_TEST_RE = re.compile(r"^_{3,} (test_\w+) _{3,}$", re.MULTILINE)
FRAME_RE = re.compile(r"^([\w./-]+\.py):(\d+): in (\w+)", re.MULTILINE)
PY_PATH_RE = re.compile(r"\b((?:src|lib|app|tests)/[\w/]+\.py|[\w]+\.py)\b")
NAMED_RE = re.compile(r"`(?:(\w+)\.)?(\w+)(?:\(\))?`")

KEYWORDS = {
    "comparison_flip": ("boundary", "limit", "cutoff", "edge", "exactly"),
    "off_by_one": ("off by one", "off-by-one", "one too many", "one too few"),
    "wrong_operator": ("arithmetic", "math", "operator", "combine"),
    "wrong_variable": ("wrong variable", "ignored", "in its place"),
    "missing_condition": ("inverted", "opposite"),
    "wrong_default": ("default", "optional"),
    "swapped_args": ("wrong order", "swapped"),
}
FAMILY_PRIOR = {"comparison_flip": 1.0, "wrong_operator": 0.9, "off_by_one": 0.9, "missing_condition": 0.8,
                "swapped_args": 0.6, "wrong_default": 0.5, "wrong_variable": 0.35}


@dataclass
class Tier:
    hop_depth: int        # how many call hops away from the test the sim looks
    hop_chance: float     # chance per run that it looks beyond the functions the test calls at all
    see_constants: bool   # considers module constants used by suspect code
    noise: float          # sd of log-score noise in ranking
    insight: float        # score boost for a repair the sim "understands" works (see mental_check)
    attempts: int         # edits tried before giving up
    give_up: float        # chance to give up after each failed attempt
    read_all: bool        # reads every allowed file (vs only those the test imports)


TIERS = {
    "big": Tier(hop_depth=2, hop_chance=1.0, see_constants=True, noise=0.5, insight=3.5, attempts=3,
                give_up=0.25, read_all=True),
    "small": Tier(hop_depth=1, hop_chance=0.5, see_constants=False, noise=1.0, insight=1.5, attempts=2,
                  give_up=0.3, read_all=False),
}
NO_VERIFY_INSIGHT = 0.3  # insight multiplier when the prompt does not ask to run the tests
IN_SCOPE = 1.4          # locality at or above which the sim actually thinks about a line
MAX_CHECKED = 80        # candidates it "thinks through" per decision


def tier_params(ctx: SimContext) -> Tier:
    if ctx.tier in TIERS:
        return TIERS[ctx.tier]
    return TIERS["big"] if ctx.skill >= 0.8 else TIERS["small"]


def stable_rng(ctx: SimContext, salt: str) -> random.Random:
    base = ctx.headers.get("x-agentsdoc-seed") or ctx.headers.get("x-agentsdoc-run-id") or ""
    h = hashlib.sha256(f"{base}|{ctx.tier}|{salt}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def has_summary(out: str) -> bool:
    return bool(SUMMARY_RE.search(out or ""))


def tests_passed(out: str) -> bool:
    return has_summary(out) and not FAILED_RE.search(out)


# --------------------------------------------------------------------------- conversation state
@dataclass
class Event:
    name: str
    args: dict
    result: str | None

    @property
    def ok(self) -> bool:
        return self.result is not None and not self.result.startswith("error")


@dataclass
class State:
    report: str = ""
    allowed: list[str] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)      # current content as far as we know
    original: dict[str, str] = field(default_factory=dict)   # content when first read
    listed: list[str] | None = None
    nudged: bool = False

    def runs(self) -> list[tuple[int, str]]:
        return [(i, e.result or "") for i, e in enumerate(self.events) if e.name == "run_tests" and e.result is not None]

    def edits(self) -> list[int]:
        return [i for i, e in enumerate(self.events) if e.name in ("write_file", "replace_in_file") and e.ok]


def parse_state(ctx: SimContext) -> State:
    st = State()
    users = [m.get("content") or "" for m in ctx.messages if m.get("role") == "user"]
    st.report = users[0] if users else ""
    st.nudged = len(users) > 1
    for line in st.report.splitlines():
        if "may change" in line.lower() or "allowed" in line.lower():
            st.allowed = PY_PATH_RE.findall(line.split(":", 1)[-1])
    results = {m.get("tool_call_id"): m.get("content") or "" for m in ctx.messages if m.get("role") == "tool"}
    for m in ctx.messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (json.JSONDecodeError, TypeError):
                args = {}
            st.events.append(Event(fn.get("name", ""), args if isinstance(args, dict) else {},
                                   results.get(tc.get("id"))))
    for e in st.events:
        if not e.ok:
            continue
        path = str(e.args.get("path", "")).strip().removeprefix("./")
        if e.name == "read_file":
            st.files[path] = e.result or ""
            st.original.setdefault(path, e.result or "")
        elif e.name == "write_file":
            st.files[path] = str(e.args.get("content", ""))
        elif e.name == "replace_in_file" and path in st.files:
            st.files[path] = st.files[path].replace(str(e.args.get("old", "")), str(e.args.get("new", "")), 1)
        elif e.name == "list_files":
            st.listed = [x.strip() for x in (e.result or "").splitlines() if x.strip()]
    return st


# --------------------------------------------------------------------------- ranking
def failing_tests(outputs: list[str]) -> list[tuple[str | None, str]]:
    seen: list[tuple[str | None, str]] = []
    for out in outputs:
        for path, name in FAILED_TEST_RE.findall(out):
            if (path, name) not in seen:
                seen.append((path, name))
        for name in HEADER_TEST_RE.findall(out):
            if not any(n == name for _, n in seen):
                seen.append((None, name))
    return seen


def _test_calls(test_src: str, names: set[str]) -> set[str]:
    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        return set()
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    out, todo, seen = set(), [n for n in names if n in funcs], set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for c in ast.walk(funcs[f]):
            if isinstance(c, ast.Call):
                nm = c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", None)
                if nm:
                    out.add(nm)
                    if nm in funcs:
                        todo.append(nm)
    return out - set(funcs)


def _module_constants(src: str) -> dict[str, int]:
    """Module-level assigned names -> line numbers they span."""
    out: dict[str, int] = {}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = n.lineno
    return out


def _names_used(src: str, funcs: set[str]) -> set[str]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in funcs:
            out |= {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}
    return out


_check_cache: dict[str, frozenset] = {}


def mental_check(sources: dict[str, str], tests: dict[str, str], edits: list[Edit]) -> frozenset:
    """Keys (path, line, new) of the edits that make the tests the sim has read pass.

    This is the sim's stand-in for a model understanding the code: it runs the code and
    tests it has READ (message content only) in a sandboxed child process. If it has not
    read every module the tests import, nothing can be learned and the set is empty.
    """
    if not edits or not tests:
        return frozenset()
    key = hashlib.sha256(json.dumps([sources, tests, [(e.path, e.lineno, e.new) for e in edits]],
                                    sort_keys=True).encode()).hexdigest()
    if key in _check_cache:
        return _check_cache[key]
    try:
        res = run_variants(sources, tests, [{}] + [{e.path: e.apply(sources[e.path])} for e in edits], timeout=60)
    except Exception:  # noqa: BLE001 - a sim that cannot "think" just ranks without insight
        res = []
    ok = frozenset()
    if res and not any(r.endswith("::<import>") for r in res[0]):
        ok = frozenset((e.path, e.lineno, e.new) for e, r in zip(edits, res[1:]) if not r)
    if len(_check_cache) > 512:
        _check_cache.clear()
    _check_cache[key] = ok
    return ok


def _function_spans(src: str) -> list[tuple[int, int, str]]:
    """(first line, last line, name) of every function, innermost first."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    spans = [(n.lineno, n.end_lineno or n.lineno, n.name) for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return sorted(spans, key=lambda t: t[1] - t[0])


def rank_candidates(report: str, outputs: list[str], tests: dict[str, str], sources: dict[str, str],
                    tier: Tier, rng: random.Random, check=mental_check) -> list[Edit]:
    """Order candidate repairs by how likely this 'model' thinks each one is right."""
    report_l = report.lower()
    fails = failing_tests(outputs)
    fail_names = {n for _, n in fails}
    direct: set[str] = set()
    for src in tests.values():
        direct |= _test_calls(src, fail_names)
    named = {m[1] for m in NAMED_RE.findall(report)} | {m[0] for m in NAMED_RE.findall(report) if m[0]}
    frames = [(p, int(ln), fn) for p, ln, fn in FRAME_RE.findall("\n".join(outputs)) if not p.startswith("tests/")]
    frame_funcs = {fn for _, _, fn in frames}

    # map class names to their methods so "Inventory" in a test reaches Inventory.__init__ etc.
    graph: dict[str, set[str]] = {}
    for src in sources.values():
        for k, v in functions_called(src).items():
            graph.setdefault(k, set()).update(v)
        try:
            for n in ast.parse(src).body:
                if isinstance(n, ast.ClassDef):
                    graph.setdefault(n.name, set()).update(
                        m.name for m in n.body if isinstance(m, ast.FunctionDef))
        except SyntaxError:
            pass

    level: dict[str, float] = {}
    for f in direct | named | frame_funcs:
        level[f] = 3.0
    frontier = set(level)
    for depth in range(tier.hop_depth):
        nxt = set()
        for f in frontier:
            for g in graph.get(f, ()):
                if g not in level:
                    level[g] = 2.0 - 0.6 * depth
                    nxt.add(g)
        frontier = nxt
    suspect = {f for f, v in level.items() if v >= 1.4}
    const_lines: dict[tuple[str, int], float] = {}
    if tier.see_constants:
        for path, src in sources.items():
            used = _names_used(src, suspect) | set().union(*[_names_used(s, suspect) for s in sources.values()])
            for name, ln in _module_constants(src).items():
                if name in used:
                    const_lines[(path, ln)] = 1.6

    fam_mult = {f: (3.0 if any(k in report_l for k in kws) else 1.0) for f, kws in KEYWORDS.items()}
    frame_lines = {(p.removeprefix("./"), ln) for p, ln, _ in frames}

    scored: list[tuple[float, int, Edit, float]] = []
    for path, src in sorted(sources.items()):
        cands = candidates(path, src)
        spans = _function_spans(src)
        per_line_family: dict[tuple[int, str], int] = {}
        for c in cands:
            per_line_family[(c.lineno, c.family)] = per_line_family.get((c.lineno, c.family), 0) + 1
        for i, c in enumerate(cands):
            fn = next((name for a, b, name in spans if a <= c.lineno <= b), None)
            loc = level.get(fn, 0.0) if fn else const_lines.get((path, c.lineno), 0.0)
            # methods are often reached through their class
            if fn and loc == 0.0 and fn == "__init__":
                loc = 1.0 if any(level.get(cls, 0) >= 3 for cls in level) else 0.0
            loc = max(loc, 0.25)
            if (path, c.lineno) in frame_lines:
                loc += 1.5
            score = math.log(loc) + math.log(FAMILY_PRIOR[c.family] * fam_mult[c.family])
            score -= 0.5 * math.log(per_line_family[(c.lineno, c.family)])
            score += rng.gauss(0.0, tier.noise)
            scored.append((score, -i, c, loc))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    if check is not None and tier.insight > 0:
        considered = [c for _, _, c, loc in scored if loc >= IN_SCOPE][:MAX_CHECKED]
        works = check(sources, tests, considered)
        if works:
            scored = [(s + (tier.insight if (c.path, c.lineno, c.new) in works else 0.0), i, c, loc)
                      for s, i, c, loc in scored]
            scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [c for _, _, c, _ in scored]


# --------------------------------------------------------------------------- policy
def _finish(summary: str, fixed: bool, content: str | None = None) -> dict:
    return {"content": content, "tool_calls": [tool_call("finish", {"summary": summary, "fixed": fixed})]}


def _calls(*calls: dict, content: str | None = None) -> dict:
    return {"content": content, "tool_calls": list(calls)}


def _is_test(path: str) -> bool:
    return path.startswith("tests/") or path.rsplit("/", 1)[-1].startswith("test_")


@sim.policy("fixit")
def fixit_policy(ctx: SimContext) -> dict:
    system = ctx.system.lower()
    verify_rule = "run the tests" in system
    summary_rule = "summary line" in system
    vague = "tool" not in system and "test" not in system
    tier = tier_params(ctx)
    if tier.hop_chance < 1.0 and stable_rng(ctx, "hop").random() >= tier.hop_chance:
        tier = Tier(**{**tier.__dict__, "hop_depth": 0})
    if not verify_rule:
        # Not told to check its work, the "model" is sloppier: it reasons less about whether
        # an edit really works before committing to it.
        tier = Tier(**{**tier.__dict__, "insight": tier.insight * NO_VERIFY_INSIGHT})
    st = parse_state(ctx)
    runs = st.runs()
    edits = st.edits()

    # c. a vague system prompt: the sim flounders
    if vague:
        if not st.events and not st.nudged and stable_rng(ctx, "vague").random() < 0.6:
            return {"content": "Thanks for the report! The bug is probably a small logic slip; it should be "
                               "easy to fix by checking the condition in that function."}
        if st.nudged and not edits:
            return _finish("I looked at it and it should be fixed now.", True)
        tier = Tier(**{**tier.__dict__, "hop_depth": 0, "noise": tier.noise + 0.5, "insight": tier.insight * 0.5,
                       "attempts": 1, "give_up": 0.5, "read_all": False})

    # 1. look at the failing tests first
    if not runs:
        return _calls(tool_call("run_tests", {}), content="Let me run the tests to see what fails.")
    first_out = runs[0][1]
    if not edits and tests_passed(first_out) and len(runs) == 1:
        return _finish("All tests already pass; nothing to fix.", True)

    # 2. read the failing tests and the source files
    allowed = [p for p in st.allowed if not _is_test(p)]
    if not allowed and st.listed is None and not any(e.name == "list_files" for e in st.events):
        return _calls(tool_call("list_files", {}))
    if not allowed and st.listed:
        allowed = [p for p in st.listed if p.endswith(".py") and not _is_test(p)]
    fails = failing_tests([o for _, o in runs[:1]])
    test_files = sorted({p for p, _ in fails if p})
    if not test_files:
        # the output did not name the failing test file (e.g. it was cut short): look around
        if st.listed is None and not any(e.name == "list_files" for e in st.events):
            return _calls(tool_call("list_files", {}), content="The output does not say which test file "
                                                                 "failed; let me list the files.")
        test_files = sorted(p for p in (st.listed or []) if _is_test(p) and p.endswith(".py"))
    want = list(test_files)
    if tier.read_all or len(allowed) <= 1:
        want += allowed
    else:
        # small: only the module(s) the failing test imports
        if not any(t in st.files for t in test_files):
            want = list(test_files)
        else:
            mods = set()
            for t in test_files:
                for a, b in re.findall(r"^from (\w+) import|^import (\w+)", st.files.get(t, ""), re.MULTILINE):
                    mods.add(a or b)
            picked = [p for p in allowed if p.rsplit("/", 1)[-1][:-3] in mods] or allowed[:1]
            if stable_rng(ctx, "readmore").random() < 0.35:
                picked = allowed
            want += picked
    unread = [p for p in dict.fromkeys(want) if p not in st.original]
    failed_reads = {str(e.args.get("path")) for e in st.events if e.name == "read_file" and not e.ok}
    unread = [p for p in unread if p not in failed_reads or sum(
        1 for e in st.events if e.name == "read_file" and e.args.get("path") == p) < 2]
    if unread:
        return _calls(*[tool_call("read_file", {"path": p}) for p in unread])

    sources = {p: st.original[p] for p in st.original if not _is_test(p) and p.endswith(".py")}
    tests = {p: st.original[p] for p in st.original if _is_test(p)}
    if not sources:
        return _finish("I could not read the source files, so I could not fix the bug.", False)

    # 3. verify the last edit, or decide what to do with the last test run
    last_edit = edits[-1] if edits else None
    runs_after = [(i, o) for i, o in runs if last_edit is not None and i > last_edit]
    if last_edit is not None and not runs_after:
        if not verify_rule and len(edits) == 1 and stable_rng(ctx, "skip-verify").random() < 0.8:
            return _finish("Fixed the bug in the code.", True)
        return _calls(tool_call("run_tests", {}), content="Now let me run the tests again.")
    if last_edit is not None:
        out = runs_after[-1][1]
        flagged = "truncat" in out.lower()
        if not has_summary(out) or flagged:
            if summary_rule or flagged:
                if len(runs_after) < 2:
                    return _calls(tool_call("run_tests", {}),
                                  content="The test output has no summary line; running the tests again.")
                return _finish("I could not confirm the fix: the test output was truncated and had no "
                               "summary line.", False)
            return _finish("The tests look fine now; the bug is fixed.", True)
        if tests_passed(out):
            return _finish("Fixed the bug; all tests pass.", True)
        # failed: retry or give up
        attempts = len(_tried(st))
        if attempts >= tier.attempts or stable_rng(ctx, f"giveup{attempts}").random() < tier.give_up:
            return _finish(f"I tried {attempts} fix(es) but the tests still fail.", False)

    # 4. pick the next candidate repair and apply it
    ranked = rank_candidates(st.report, [o for _, o in runs], tests, sources, tier, stable_rng(ctx, "rank"))
    tried = _tried(st)
    nxt = next((c for c in ranked if (c.path, c.lineno, c.new) not in tried), None)
    if nxt is None:
        return _finish("I could not find a fix.", False)
    calls = []
    # revert files changed by earlier attempts
    for path, cur in st.files.items():
        if path in st.original and cur != st.original[path] and path != nxt.path:
            calls.append(tool_call("write_file", {"path": path, "content": st.original[path]}))
    current = st.files.get(nxt.path, st.original[nxt.path])
    target = nxt.apply(st.original[nxt.path])
    if current == st.original[nxt.path] and current.count(nxt.old) == 1:
        calls.append(tool_call("replace_in_file", {"path": nxt.path, "old": nxt.old, "new": nxt.new}))
    else:
        calls.append(tool_call("write_file", {"path": nxt.path, "content": target}))
    return _calls(*calls, content=f"I think the bug is on line {nxt.lineno} of {nxt.path}; changing it.")


def _tried(st: State) -> set[tuple[str, int, str]]:
    """(path, line, new line) of every repair attempted so far, recovered from the edit calls."""
    tried = set()
    for e in st.events:
        if not e.ok or e.name not in ("write_file", "replace_in_file"):
            continue
        path = str(e.args.get("path", "")).removeprefix("./")
        orig = st.original.get(path)
        if orig is None:
            continue
        if e.name == "write_file":
            new_text = str(e.args.get("content", ""))
            if new_text == orig:
                continue  # a revert
        else:
            new_text = orig.replace(str(e.args.get("old", "")), str(e.args.get("new", "")), 1)
        a, b = orig.split("\n"), new_text.split("\n")
        if len(a) == len(b):
            for ln, (x, y) in enumerate(zip(a, b), 1):
                if x != y:
                    tried.add((path, ln, y))
                    break
        else:
            tried.add((path, -1, new_text[:200]))
    return tried
