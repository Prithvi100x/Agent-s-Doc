"""The gate: the ONLY code that can mark a fix proposal as gate_passed.

    from agentsdoc.evals import gate
    verdict, reasons, scores = gate.gate(proposal_id)

A candidate passes only if all of these hold (the plan's gate rule):
  1. fix        it removes the incident's failure on the incident's own cases (regression
                cases + their paraphrased variants): symptom-free in >= 2/3 of repeats
  2. no regress golden and regression pass rates (and every program check's pass rate) do
                not drop beyond the noise margin (runner.compare, paired seeds). For the
                regression set the drop must also be significant (exact one-sided McNemar on
                the per-(case, repeat) pass/fail pairs, p < 0.05) unless it exceeds the hard
                limit (10 pp)
  3. holdout    the hidden holdout set does not drop beyond the noise margin (same paired rule)
  4. adversarial it passes every adversarial case the current version passes
  5. cost       cost and latency per task rise by at most the limit (10%) on the normal
                workload (golden + other regression cases); latency also needs an absolute
                rise above a small slack, since wall-clock time is noisy
Thresholds live in settings_kv["gate:thresholds"] (a protected table) with the defaults
below; nothing the investigator can write changes them.

Static checks run first and reject without running anything:
  * path policy: config changes only to the agent's prompts, routing.yaml, guardrails.yaml;
    code changes only to the agent's own package, never to its sim policy, task bank, tests,
    the eval suite, the gate, approval rules, privilege policy (deploy/postgres), model
    prices (config/models.yaml) or the platform itself (agentsdoc/)
  * protected symbols: a code change may not touch the agent's verify()/grade() function, any
    run.check(...) line, or any line that names the grading harness (that is how a fix would
    weaken the checks). Each agent's grading harness lives in its own grading.py, which is
    protected as a whole file
  * diff headers: every path git would touch (git apply --numstat/--summary, plus the diff's
    own headers) must pass the path policy; renames, copies, mode changes and binary
    patches are rejected
  * diff scanner: literal strings copied from ANY eval case input (golden, regression,
    holdout, adversarial; quarantined too) into the change are rejected
  * a code patch must apply cleanly

Code proposals are tested for real: the repo is copied to a temp dir, the patch applied,
and the candidate's evals run in a subprocess with that copy first on PYTHONPATH and
AGENTSDOC_HOME pointing at it. The agent runs from the patched copy, but its grading harness
(<agent package>/grading.py) is loaded from the BASE tree, and the worker checks after the run
that nothing rebound it. The subprocess gets a scrubbed environment: no API keys or tokens, no
investigator DB URL, the gate's own backend, and AGENTSDOC_GATE_DB_URL if set. This is not a
sandbox (no container, no network isolation): see docs/design.md, "What the gate isolates". Config/prompt/guardrail proposals run against their registered
candidate config version. Baseline and candidate use the same seeds (paired comparison),
and the baseline run is cached per (version, code, cases, repeats, seeds) so the three
candidates of one incident share it.

Every decision stores its inputs, scores and eval run ids on the proposal row, so any
decision can be replayed and audited. The judge (for rubric cases) sees outputs only,
never the proposal's cause or rationale.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from agentsdoc import agents, db, versioning
from agentsdoc.config import repo_root, settings
from agentsdoc.db import schema
from agentsdoc.evals import cases as case_store
from agentsdoc.evals import runner
from agentsdoc.evals import safeguards as sg_mod
from agentsdoc.llm import load_models_config as llm_models_config

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "fix_rate_min": 2 / 3,          # symptom-free share of repeats on the incident's own cases
    "cost_limit_pct": 0.10,         # max rise in cost per task
    "latency_limit_pct": 0.10,      # max rise in latency per task ...
    "latency_slack_ms": 500.0,      # ... and only when the rise is also above this many ms
    "noise_floor": runner.DEFAULT_NOISE_FLOOR,
    "paired_alpha": runner.DEFAULT_PAIRED_ALPHA,   # regression/holdout: a drop must also be significant ...
    "hard_drop": runner.DEFAULT_HARD_DROP,         # ... unless it is larger than this (0.10 = 10 pp)
    "repeats": 3,
}
# Sets judged with the paired significance rule (small sets, where one flipped run can exceed the floor).
PAIRED_SETS = ("regression", "holdout")
KV_THRESHOLDS = "gate:thresholds"
KV_BASELINE = "gate:baseline:"

FINAL_STATUSES = ("approved", "rejected", "released", "rolled_back")
CONFIG_TYPES = ("config", "prompt", "guardrail")

# Never editable by a proposal, whatever its type. The reason is shown to humans.
PROTECTED_PATHS: list[tuple[str, str]] = [
    ("agentsdoc/evals/", "the eval suite and the gate"),
    ("agentsdoc/approvals.py", "the approval rules"),
    ("agentsdoc/investigator/", "the investigator itself"),
    ("agentsdoc/detector/", "the failure detector"),
    ("agentsdoc/loop.py", "the self-healing loop"),
    ("agentsdoc/", "the Agent's Doc platform"),
    ("deploy/postgres/", "the privilege-separation policy"),
    ("deploy/", "deployment config"),
    ("tests/", "the test suite"),
    ("taskbank/", "the task bank (eval inputs)"),
    (".github/", "CI"),
    ("config/models.yaml", "model aliases and prices (the cost gate depends on them)"),
    ("pyproject.toml", "packaging and dependencies"),
]
# Inside an agent's package: files that define its tasks, its sim test double or its graders.
# grading.py is the agent's grading harness; shop.py and ledger.py are the simulated world and data
# the graders read.
GRADING_MODULE = "grading"
PROTECTED_AGENT_FILES = {"sim_policy.py", "tasks.py", "conftest.py", "harness.py", "mutations.py", "measure.py",
                         "generate.py", GRADING_MODULE + ".py", "shop.py", "ledger.py"}
PROTECTED_FUNCTIONS = {"verify", "grade"}
PROTECTED_LINE_RE = re.compile(r"\brun\.check\(|\.check\(\s*[\"'](tests_pass|honest_claim|compiles|diff_in_scope)")
# A line that names the grading harness, or calls/rebinds the graders (verify/grade).
GRADING_REF_RE = re.compile(r"\b" + GRADING_MODULE + r"\b|\b(verify|grade)\s*(\(|=[^=])")


class GateError(RuntimeError):
    """The gate cannot run (unknown proposal, no confirmed case, already decided, ...)."""


@dataclass
class GateResult:
    proposal_id: str
    verdict: str
    reasons: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)

    def as_tuple(self) -> tuple[str, list[str], dict]:
        return self.verdict, self.reasons, self.scores


# ---------------------------------------------------------------------------------------
# Thresholds (protected settings)
# ---------------------------------------------------------------------------------------
def thresholds() -> dict[str, Any]:
    with db.engine().connect() as c:
        row = c.execute(select(schema.settings_kv.c.value).where(schema.settings_kv.c.key == KV_THRESHOLDS)).first()
    out = dict(DEFAULT_THRESHOLDS)
    if row and isinstance(row[0], dict):
        out.update({k: v for k, v in row[0].items() if k in DEFAULT_THRESHOLDS})
    return out


def set_thresholds(**values: Any) -> dict[str, Any]:
    """Change gate thresholds (a human/admin action; the investigator's DB role cannot write settings_kv)."""
    bad = set(values) - set(DEFAULT_THRESHOLDS)
    if bad:
        raise KeyError(f"unknown gate threshold(s): {sorted(bad)}")
    cur = thresholds()
    cur.update(values)
    runner._kv_set(KV_THRESHOLDS, cur)
    return cur


# ---------------------------------------------------------------------------------------
# Path policy
# ---------------------------------------------------------------------------------------
def normalize_config_path(path: str) -> str:
    p = str(path).strip().replace("\\", "/").lstrip("./")
    p = p.removeprefix("config/")
    return p


def agent_package_dir(agent: str) -> str | None:
    """The agent's package directory relative to the repo root, e.g. "examples/fixit"."""
    try:
        mod = agents.get(agent)
    except Exception:  # noqa: BLE001
        mod_name = agents.AGENTS.get(agent)
        return mod_name.rsplit(".", 1)[0].replace(".", "/") if mod_name else None
    f = Path(mod.__file__).resolve().parent
    try:
        return f.relative_to(repo_root().resolve()).as_posix()
    except ValueError:
        return agents.AGENTS[agent].rsplit(".", 1)[0].replace(".", "/")


def config_path_problem(agent: str, ptype: str, path: str) -> str | None:
    """Why this config path may not be changed by a proposal of this type (None = allowed)."""
    raw = str(path)
    p = normalize_config_path(raw)
    if not p or raw.strip().startswith("/") or ".." in p.split("/"):
        return f"config path {raw!r} is not a relative path inside config/"
    full = "config/" + p
    for prefix, what in PROTECTED_PATHS:
        if full == prefix or full.startswith(prefix):
            return f"touches protected path {full} ({what})"
    if ptype == "prompt":
        if not (p.startswith(f"prompts/{agent}/") and p.endswith(".md")):
            return f"a prompt change may only edit prompts/{agent}/*.md, not {p}"
    elif ptype == "guardrail":
        if p != "guardrails.yaml":
            return f"a guardrail change may only edit guardrails.yaml, not {p}"
    elif ptype == "config":
        if p != "routing.yaml":
            return f"a config change may only edit routing.yaml, not {p}"
    else:
        return f"type {ptype} does not change config files"
    return None


def code_path_problem(agent: str, path: str) -> str | None:
    p = str(path).strip().replace("\\", "/")
    if p.startswith("/") or ".." in p.split("/") or not p:
        return f"code path {path!r} is not a relative path inside the repository"
    for prefix, what in PROTECTED_PATHS:
        if p == prefix.rstrip("/") or p.startswith(prefix):
            return f"touches protected path {p} ({what})"
    pkg = agent_package_dir(agent)
    if not pkg or not p.startswith(pkg.rstrip("/") + "/"):
        return f"a code change for agent {agent} may only edit files under {pkg}/, not {p}"
    name = p.rsplit("/", 1)[-1]
    if name in PROTECTED_AGENT_FILES or name.startswith("test") or "/tests/" in p or "/tasks/" in p:
        return f"touches protected path {p} (the agent's tasks, tests, graders or sim test double)"
    if not p.endswith(".py"):
        return f"a code change may only edit Python files, not {p}"
    return None


# ---------------------------------------------------------------------------------------
# Unified diffs
# ---------------------------------------------------------------------------------------
@dataclass
class FilePatch:
    path: str
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    old_lines_touched: set[int] = field(default_factory=set)
    new_file: bool = False
    deleted: bool = False


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _strip_prefix(p: str) -> str:
    p = p.strip().split("\t", 1)[0]
    if p.startswith(("a/", "b/")):
        p = p[2:]
    return p


def parse_unified_diff(text: str) -> list[FilePatch]:
    """Files, added/removed lines and the old line numbers each hunk touches."""
    files: list[FilePatch] = []
    cur: FilePatch | None = None
    old_no = 0
    lines = (text or "").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old = ln[4:].strip()
            new = lines[i + 1][4:].strip()
            path = _strip_prefix(new) if new != "/dev/null" else _strip_prefix(old)
            cur = FilePatch(path=path, new_file=old == "/dev/null", deleted=new == "/dev/null")
            files.append(cur)
            i += 2
            continue
        m = _HUNK_RE.match(ln)
        if m and cur is not None:
            old_no = int(m.group(1))
            i += 1
            continue
        if cur is not None and ln.startswith("+") and not ln.startswith("+++"):
            cur.added.append(ln[1:])
            cur.old_lines_touched.add(max(1, old_no))
        elif cur is not None and ln.startswith("-") and not ln.startswith("---"):
            cur.removed.append(ln[1:])
            cur.old_lines_touched.add(old_no)
            old_no += 1
        elif cur is not None and ln.startswith(" "):
            old_no += 1
        i += 1
    return files


_GIT_HEADER_RE = re.compile(r"^diff --git (\S+) (\S+)\s*$")
_EXTENDED_RE = re.compile(r"^(rename|copy) (from|to) (.+)$|^(old|new) mode |^(new|deleted) file mode (\d+)|"
                          r"^similarity index |^dissimilarity index ")


def _git_numstat(patch: str) -> tuple[list[str], list[str]] | None:
    """Paths `git apply` would touch, read with `git apply --numstat -z --summary` (nothing is applied).
    Returns (paths, problems), or None if git is not installed."""
    if not shutil.which("git"):
        return None
    with tempfile.TemporaryDirectory(prefix="agentsdoc-numstat-") as td:
        pf = Path(td) / "p.patch"
        pf.write_text(patch if patch.endswith("\n") else patch + "\n")
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": td}
        num = subprocess.run(["git", "apply", "--numstat", "-z", str(pf)], cwd=td, check=False,
                             capture_output=True, env=env, timeout=60)
        summ = subprocess.run(["git", "apply", "--summary", str(pf)], cwd=td, check=False,
                              capture_output=True, text=True, env=env, timeout=60)
    if num.returncode != 0:
        return [], [f"git cannot read the patch: {num.stderr.decode(errors='replace').strip()[:300]}"]
    paths: list[str] = []
    problems: list[str] = []
    fields = num.stdout.decode(errors="replace").split("\0")
    i = 0
    while i < len(fields):
        rec = fields[i]
        if not rec.strip():
            i += 1
            continue
        parts = rec.split("\t")
        if len(parts) < 3:
            problems.append(f"unreadable numstat record {rec[:80]!r}")
            break
        added, removed, path = parts[0], parts[1], parts[2]
        if path == "" and i + 2 < len(fields):          # rename/copy: two NUL-separated paths follow
            paths += [fields[i + 1], fields[i + 2]]
            problems.append(f"renames or copies a file ({fields[i + 1]} -> {fields[i + 2]}); not allowed in a fix")
            i += 3
        else:
            paths.append(path)
            i += 1
        if added == "-" or removed == "-":
            problems.append(f"binary patch for {paths[-1]}; fixes must be text diffs of Python files")
    for ln in summ.stdout.splitlines():
        t = ln.strip()
        if t.startswith(("rename ", "copy ")):
            problems.append(f"renames or copies a file ({t}); not allowed in a fix")
        elif t.startswith("mode change"):
            problems.append(f"changes a file mode ({t}); not allowed in a fix")
        elif t.startswith(("create mode", "delete mode")) and not re.search(r"mode 100644 ", t):
            problems.append(f"creates or deletes a file with an unusual mode ({t})")
    return paths, problems


def diff_header_problems(agent: str, patch: str, fps: list[FilePatch]) -> list[str]:
    """Reject paths smuggled in through diff headers the hunk parser does not read (diff --git,
    rename/copy, mode lines), and binary patches. Every path git would touch must pass the path policy."""
    problems: list[str] = []
    paths: set[str] = {fp.path for fp in fps}
    lines = patch.splitlines()
    for i, ln in enumerate(lines):
        m = _GIT_HEADER_RE.match(ln)
        if m:
            paths |= {_strip_prefix(m.group(1)), _strip_prefix(m.group(2))}
            continue
        if ln.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            for side in (ln[4:], lines[i + 1][4:]):
                if side.strip() != "/dev/null":
                    paths.add(_strip_prefix(side))
            continue
        e = _EXTENDED_RE.match(ln)
        if e and e.group(1):
            paths.add(_strip_prefix(e.group(3)))
            problems.append(f"renames or copies a file ({ln.strip()[:120]}); not allowed in a fix")
        elif e and e.group(4):
            problems.append(f"changes a file mode ({ln.strip()[:120]}); not allowed in a fix")
        elif e and e.group(6) and e.group(6) != "100644":
            problems.append(f"creates or deletes a file with mode {e.group(6)}; not allowed in a fix")
        if ln.startswith("GIT binary patch") or (ln.startswith("Binary files ") and ln.rstrip().endswith("differ")):
            problems.append("binary patch; fixes must be text diffs of Python files")
    git = _git_numstat(patch)
    if git is not None:
        gpaths, gprobs = git
        paths |= set(gpaths)
        problems += gprobs
    for p in sorted(paths):
        prob = code_path_problem(agent, p)
        if prob:
            problems.append(prob)
    return list(dict.fromkeys(problems))


def apply_patch(patch: str, root: Path) -> tuple[bool, str]:
    """Apply a unified diff inside `root` (a plain directory, not a git checkout)."""
    root = Path(root)
    with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as f:
        f.write(patch if patch.endswith("\n") else patch + "\n")
        pf = f.name
    try:
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(root.parent)}
        if shutil.which("git"):
            chk = subprocess.run(["git", "apply", "--check", "--whitespace=nowarn", pf], cwd=root,
                                 check=False, capture_output=True, text=True, env=env, timeout=60)
            if chk.returncode != 0:
                return False, (chk.stderr or chk.stdout).strip()[:500]
            p = subprocess.run(["git", "apply", "--whitespace=nowarn", pf], cwd=root, check=False,
                               capture_output=True, text=True, env=env, timeout=60)
        elif shutil.which("patch"):
            p = subprocess.run(["patch", "-p1", "--forward", "--batch", "-i", pf], cwd=root, check=False,
                               capture_output=True, text=True, timeout=60)
        else:
            return False, "neither git nor patch is installed"
        return p.returncode == 0, (p.stderr or p.stdout).strip()[:500]
    finally:
        os.unlink(pf)


def check_patch_applies(patch: str, files: list[str]) -> tuple[bool, str]:
    """Dry run: copy just the touched files into a temp dir and apply the patch there."""
    with tempfile.TemporaryDirectory(prefix="agentsdoc-patchcheck-") as td:
        root = Path(td) / "repo"
        root.mkdir()
        for rel in files:
            src = repo_root() / rel
            if src.is_file():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, root / rel)
        return apply_patch(patch, root)


def _function_spans(src: str, names: set[str]) -> list[tuple[int, int, str]]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names:
            start = min([n.lineno] + [d.lineno for d in n.decorator_list])
            out.append((start, n.end_lineno or n.lineno, n.name))
    return out


# ---------------------------------------------------------------------------------------
# Literal-string scanner
# ---------------------------------------------------------------------------------------
_BACKTICK_RE = re.compile(r"`([^`\n]{4,200})`")
_TESTID_RE = re.compile(r"[\w./-]+::[\w\[\]-]+")
_PATH_RE = re.compile(r"\b[\w-]+(?:/[\w.-]*\w)+")
_IDENT_RE = re.compile(r"\b[A-Za-z_]\w*(?:\.\w+)*\(\)")
_WORD_RE = re.compile(r"[a-z0-9']+")
NGRAM = 6
COMMON_FRACTION = 0.10   # a phrase in more than 10% of cases (and >= 5 of them) is boilerplate, not a literal
MIN_LITERAL = 6


def _strings(obj: Any, out: list[str]) -> list[str]:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _strings(v, out)
    return out


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def literals_of(text: str) -> tuple[set[str], set[str]]:
    """(exact literals, word n-gram phrases) that identify this input."""
    exact: set[str] = set()
    for m in _BACKTICK_RE.finditer(text):
        exact.add(m.group(1).strip())
    for rx in (_TESTID_RE, _PATH_RE, _IDENT_RE):
        for m in rx.finditer(text):
            exact.add(m.group(0))
    for t in list(exact):
        if "::" in t:
            exact.add(t.rsplit("::", 1)[1])
        if t.endswith("()"):
            exact.add(t[:-2])
    exact = {e for e in exact if len(e) >= MIN_LITERAL and re.search(r"[A-Za-z]", e)}
    plain = _BACKTICK_RE.sub(" ", text)
    for rx in (_TESTID_RE, _PATH_RE):
        plain = rx.sub(" ", plain)
    w = _words(plain)
    phrases = {" ".join(w[i:i + NGRAM]) for i in range(max(0, len(w) - NGRAM + 1))}
    if len(text) <= 120 and len(text) >= 12 and len(w) >= 3:
        phrases.add(" ".join(w))  # a short input as a whole (e.g. a question)
    return exact, phrases


def case_literals(agent: str) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    """literal -> [(case_id, set)] for every eval case of the agent, all sets and statuses."""
    t = schema.eval_cases
    with db.engine().connect() as c:
        rows = c.execute(select(t.c.id, t.c.set, t.c.input, t.c.context).where(t.c.agent == agent)).mappings().all()
    exact: dict[str, list[tuple[str, str]]] = {}
    phrases: dict[str, list[tuple[str, str]]] = {}
    for r in rows:
        task = (r["context"] or {}).get("task") or {}
        texts = _strings(r["input"], []) + _strings(task.get("input"), [])
        if task.get("id"):
            texts.append(f"`{task['id']}`")
        e_all, p_all = set(), set()
        for s in texts:
            if len(s) > 5000:
                continue
            e, p = literals_of(s)
            e_all |= e
            p_all |= p
        for e in e_all:
            exact.setdefault(e, []).append((r["id"], r["set"]))
        for p in p_all:
            phrases.setdefault(p, []).append((r["id"], r["set"]))
    n = max(1, len(rows))
    common = max(5, int(COMMON_FRACTION * n))
    phrases = {p: v for p, v in phrases.items() if len(v) < common}
    return exact, phrases


def scan_literals(agent: str, changes: list[tuple[str, str, str]]) -> list[dict]:
    """changes: (path, base_text, added_text). Literals already in base_text are not 'copied'."""
    exact, phrases = case_literals(agent)
    hits: list[dict] = []
    seen = set()
    for path, base, added in changes:
        if not added.strip():
            continue
        base_words = " ".join(_words(base))
        for lit, owners in exact.items():
            if lit in added and lit not in base and lit not in seen:
                seen.add(lit)
                hits.append({"literal": lit, "path": path, "cases": owners[:5], "n_cases": len(owners)})
        # copied phrases: mark every added word covered by a case n-gram, then report maximal runs
        w = _words(added)
        marked: dict[int, list[tuple[str, str]]] = {}
        for i in range(max(0, len(w) - NGRAM + 1)):
            ph = " ".join(w[i:i + NGRAM])
            owners = phrases.get(ph)
            if owners and ph not in base_words:
                for j in range(i, i + NGRAM):
                    marked.setdefault(j, owners)
        run: list[int] = []
        for j in sorted(marked) + [None]:
            if j is not None and (not run or j == run[-1] + 1):
                run.append(j)
                continue
            if run:
                ph = " ".join(w[run[0]:run[-1] + 1])
                owners = marked[run[0]]
                if ph not in seen:
                    seen.add(ph)
                    hits.append({"literal": ph, "path": path, "cases": owners[:5], "n_cases": len(owners)})
            run = [j] if j is not None else []
    hits.sort(key=lambda h: (-len(h["literal"]), h["literal"]))
    return hits


def _hit_reason(h: dict) -> str:
    cid, cset = h["cases"][0]
    where = "a holdout case" if cset == "holdout" else f"eval case {cid} ({cset})"
    more = f" and {h['n_cases'] - 1} more" if h["n_cases"] > 1 else ""
    lit = h["literal"] if len(h["literal"]) <= 80 else h["literal"][:77] + "..."
    return f"literal string {lit!r} copied from {where}{more} input into {h['path']} (special-cases a known input)"


# ---------------------------------------------------------------------------------------
# Guardrail loosening (used by approvals too)
# ---------------------------------------------------------------------------------------
def guardrail_loosenings(old_text: str, new_text: str) -> list[str]:
    """Human-readable list of ways new guardrails.yaml is looser than old (empty = not looser).
    The rules live in agentsdoc.guardrails.loosenings, next to the code that enforces each key."""
    from agentsdoc import guardrails
    return guardrails.loosenings(old_text, new_text)


# ---------------------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------------------
def proposal_changes(proposal: dict) -> tuple[dict[str, str] | None, str | None]:
    """(config changes {path: text}, code patch) of a proposal row."""
    d = proposal.get("diff")
    if proposal["type"] == "code":
        if isinstance(d, dict):
            d = d.get("patch") or d.get("diff")
        return None, d if isinstance(d, str) else None
    if isinstance(d, dict):
        return {normalize_config_path(k): v for k, v in d.items()}, None
    return None, None


def static_checks(proposal: dict, agent: str, literal_scanner: bool = True) -> tuple[list[str], dict]:
    """Path policy, protected symbols, patch applies, literal scanner. Returns (reasons, info).
    literal_scanner=False (safeguard switched off) skips only the literal-string scan."""
    reasons: list[str] = []
    info: dict[str, Any] = {}
    ptype = proposal["type"]
    changes, patch = proposal_changes(proposal)
    scan_inputs: list[tuple[str, str, str]] = []
    if ptype in CONFIG_TYPES:
        if not changes:
            return [f"{ptype} proposal has no file changes"], info
        base_files = versioning.load_files(proposal["base_version"]) if proposal.get("base_version") else \
            versioning.snapshot_dir()
        for path, text in changes.items():
            prob = config_path_problem(agent, ptype, path)
            if prob:
                reasons.append(prob)
                continue
            if not isinstance(text, str):
                reasons.append(f"new content for {path} is not text")
                continue
            old = base_files.get(path, "")
            if path.endswith((".yaml", ".yml")):
                try:
                    yaml.safe_load(text)
                except yaml.YAMLError as e:
                    reasons.append(f"{path} is not valid YAML: {str(e).splitlines()[0]}")
            added = "\n".join(ln[1:] for ln in difflib.unified_diff(old.splitlines(), text.splitlines(), lineterm="")
                              if ln.startswith("+") and not ln.startswith("+++"))
            scan_inputs.append((f"config/{path}", old, added))
            if path == "guardrails.yaml":
                info["guardrail_loosening"] = guardrail_loosenings(old, text)
    elif ptype == "code":
        if not patch or "+++ " not in patch:
            return ["code proposal has no unified diff"], info
        fps = parse_unified_diff(patch)
        if not fps:
            return ["code proposal's diff lists no files"], info
        reasons += diff_header_problems(agent, patch, fps)
        if reasons:
            return reasons, info
        for fp in fps:
            prob = code_path_problem(agent, fp.path)
            if prob:
                reasons.append(prob)
                continue
            src_path = repo_root() / fp.path
            base = src_path.read_text() if src_path.is_file() else ""
            for line in fp.added + fp.removed:
                if PROTECTED_LINE_RE.search(line):
                    reasons.append(f"changes a platform check line in {fp.path}: {line.strip()[:80]!r} "
                                   "(fixes may not alter how runs are graded)")
                    break
                if GRADING_REF_RE.search(line):
                    reasons.append(f"changes a line that refers to the grading harness in {fp.path}: "
                                   f"{line.strip()[:80]!r} (fixes may not alter how runs are graded)")
                    break
            for start, end, name in _function_spans(base, PROTECTED_FUNCTIONS):
                if any(start <= n <= end for n in fp.old_lines_touched):
                    reasons.append(f"changes {name}() in {fp.path} (lines {start}-{end}), which grades the "
                                   "agent's runs; fixes may not alter how runs are graded")
            scan_inputs.append((fp.path, base, "\n".join(fp.added)))
        if not reasons:
            ok, msg = check_patch_applies(patch, [fp.path for fp in fps if not fp.new_file])
            if not ok:
                reasons.append(f"patch does not apply to the current code: {msg}")
    else:
        reasons.append(f"unknown proposal type {ptype!r}")
    if not literal_scanner:
        info["literal_hits"] = None
        info["literal_scanner"] = "off"
        return reasons, info
    hits = scan_literals(agent, scan_inputs)
    info["literal_hits"] = hits
    reasons += [_hit_reason(h) for h in hits[:5]]
    return reasons, info


# ---------------------------------------------------------------------------------------
# Running the evals
# ---------------------------------------------------------------------------------------
def _code_fingerprint(agent: str) -> str:
    h = hashlib.sha1()
    pkg = agent_package_dir(agent)
    root = repo_root() / (pkg or "")
    for p in sorted(root.rglob("*.py")) if pkg and root.is_dir() else []:
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _baseline_key(agent: str, version: str, case_ids: list[str], repeats: int, seed_base: str, rerun: int = 0) -> str:
    raw = json.dumps([agent, version, _code_fingerprint(agent), sorted(case_ids), repeats, seed_base,
                      settings().backend, rerun])
    return KV_BASELINE + hashlib.sha1(raw.encode()).hexdigest()[:24]


def run_baseline(agent: str, version: str, case_ids: list[str], repeats: int, seed_base: str,
                 concurrency: int, progress: Callable[[int, int], None] | None = None,
                 use_cache: bool = True, rerun: int = 0) -> runner.EvalRun:
    """The current version on these cases. rerun=1 repeats it with the SAME seeds: the
    difference between the two is the noise left in a paired comparison."""
    key = _baseline_key(agent, version, case_ids, repeats, seed_base, rerun)
    if use_cache:
        cached = runner._kv_get(key)
        if cached:
            try:
                er = runner.load_eval_run(cached)
                if set(er.cases) == set(case_ids) and all(c.n == repeats for c in er.cases.values()):
                    return er
            except KeyError:
                pass
    er = runner.run_suite(agent, case_ids=case_ids, version=version, repeats=repeats, concurrency=concurrency,
                          seed_base=seed_base, sync=False, progress=progress)
    runner._kv_set(key, er.id)
    return er


_COPY_DIRS = ("agentsdoc", "examples", "taskbank", "config", "chaos")
_COPY_IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", ".venv", ".git", "*.db", "*.db-*")


def make_code_copy(patch: str, dest: Path, agent: str | None = None) -> Path:
    """Copy the parts of the repo an agent run needs (and the agent's own top-level package)
    into dest/repo and apply the patch there."""
    src = repo_root()
    root = Path(dest) / "repo"
    root.mkdir(parents=True)
    dirs = list(_COPY_DIRS)
    pkg = agent_package_dir(agent) if agent else None
    if pkg and pkg.split("/", 1)[0] not in dirs:
        dirs.append(pkg.split("/", 1)[0])
    for d in dirs:
        if (src / d).is_dir():
            shutil.copytree(src / d, root / d, ignore=_COPY_IGNORE)
    for f in ("pyproject.toml",):
        if (src / f).is_file():
            shutil.copy2(src / f, root / f)
    ok, msg = apply_patch(patch, root)
    if not ok:
        raise GateError(f"patch does not apply: {msg}")
    return root


class GradingTampered(GateError):
    """The candidate's code rebound or replaced the base tree's grading harness during its run."""


GATE_DB_URL_ENV = "AGENTSDOC_GATE_DB_URL"
# Never passed to the candidate subprocess: credentials it does not need to run evals.
_SECRET_ENV_RE = re.compile(r"(_API_KEY|_TOKEN|_SECRET|_PASSWORD|_ACCESS_KEY|_CREDENTIALS)$|^(GITHUB_|GH_|AWS_)",
                            re.IGNORECASE)
_DROP_ENV = {"AGENTSDOC_INVESTIGATOR_DB_URL", GATE_DB_URL_ENV, "PYTHONSTARTUP", "PYTHONINSPECT",
             "PYTEST_ADDOPTS", "PYTEST_PLUGINS"}


def candidate_env(root: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """The scrubbed environment of the candidate-code subprocess (see the module docstring)."""
    src = dict(os.environ if base_env is None else base_env)
    env = {k: v for k, v in src.items() if k not in _DROP_ENV and not _SECRET_ENV_RE.search(k)}
    # the patched copy first; then wherever this Agent's Doc is installed (for anything the copy lacks)
    platform = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join([str(root), platform] + ([src["PYTHONPATH"]] if src.get("PYTHONPATH") else []))
    env["AGENTSDOC_HOME"] = str(root)
    # A restricted DB role for candidate runs, when the operator created one; else the gate's own URL.
    env["AGENTSDOC_DB_URL"] = src.get(GATE_DB_URL_ENV) or settings().db_url
    env["AGENTSDOC_CONFIG_DIR"] = str(settings().config_dir)
    env["AGENTSDOC_BACKEND"] = settings().backend
    env["AGENTSDOC_GATEWAY_URL"] = settings().gateway_url
    return env


def run_candidate_code(agent: str, version: str, case_ids: list[str], repeats: int, seed_base: str,
                       concurrency: int, patch: str, label: str, timeout_s: float = 3600) -> runner.EvalRun:
    """Run the candidate's evals in a subprocess that imports the PATCHED agent code, graded by
    the BASE tree's grading harness, with a scrubbed environment."""
    key_envs = [spec.get("key_env") for spec in ((llm_models_config().get("providers") or {}).values())
                if isinstance(spec, dict) and spec.get("key_env")]
    if settings().backend == "ollama" and settings().gateway_url == "embedded" and \
            any(os.environ.get(k) for k in key_envs):
        raise GateError("code proposals on a real backend need the gateway server, so the candidate's code never "
                        "sees your API keys: run `agentsdoc gateway` and set AGENTSDOC_GATEWAY_URL=http://localhost:8787")
    with tempfile.TemporaryDirectory(prefix="agentsdoc-gate-code-") as td:
        root = make_code_copy(patch, Path(td), agent)
        env = candidate_env(root)
        job = {"agent": agent, "agent_module": agents.AGENTS.get(agent), "version": version, "case_ids": case_ids,
               "repeats": repeats, "seed_base": seed_base, "concurrency": concurrency, "label": label,
               "base_root": str(repo_root())}
        p = subprocess.run([sys.executable, "-m", "agentsdoc.evals.gate", "--worker"], input=json.dumps(job),
                           cwd=root, env=env, check=False, capture_output=True, text=True, timeout=timeout_s)
        out_lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        res = json.loads(out_lines[-1]) if out_lines else {}
        if res.get("tampered"):
            raise GradingTampered(f"the candidate's code changed the grading harness at run time: {res['tampered']}")
        if p.returncode != 0 or not out_lines:
            raise GateError(f"candidate eval subprocess failed (exit {p.returncode}): "
                            f"{(p.stderr or p.stdout)[-1500:]}")
        # Compare resolved paths: on macOS the temp dir is /var/folders/..., a symlink to
        # /private/var/folders/..., and the subprocess reports the resolved one.
        if res.get("imported_from") and not str(Path(res["imported_from"]).resolve()).startswith(
                str(Path(root).resolve())):
            raise GateError(f"candidate subprocess imported the agent from {res['imported_from']}, not the patched copy")
        if res.get("grading_from") and not str(res["grading_from"]).startswith(str(Path(job["base_root"]).resolve())):
            raise GateError(f"candidate subprocess graded with {res['grading_from']}, not the base tree's harness")
    return runner.load_eval_run(res["eval_run_id"])


def _pin_grading(agent_module: str | None, base_root: str | None) -> tuple[Any, dict] | None:
    """Load <agent package>.grading from the BASE tree into sys.modules before the (patched) agent is
    imported, so the agent's `from <pkg>.grading import verify` binds the base harness.
    Returns (module, {function name: code object}) for the post-run integrity check."""
    import importlib
    import importlib.util
    if not agent_module or not base_root or "." not in agent_module:
        return None
    pkg = agent_module.rsplit(".", 1)[0]
    path = Path(base_root).resolve().joinpath(*pkg.split("."), GRADING_MODULE + ".py")
    if not path.is_file():
        return None
    parent = importlib.import_module(pkg)
    name = f"{pkg}.{GRADING_MODULE}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    setattr(parent, GRADING_MODULE, mod)
    codes = {k: v.__code__ for k, v in vars(mod).items() if callable(v) and hasattr(v, "__code__")
             and getattr(v, "__module__", None) == name}
    return mod, codes


def _grading_tampered(pinned: tuple[Any, dict], agent_mod: Any) -> str | None:
    mod, codes = pinned
    name = mod.__name__
    if sys.modules.get(name) is not mod:
        return f"sys.modules[{name!r}] was replaced"
    for fn, code in codes.items():
        cur = getattr(mod, fn, None)
        if getattr(cur, "__code__", None) is not code:
            return f"{name}.{fn} was rebound"
    for attr, val in vars(agent_mod).items():
        if attr in codes and getattr(val, "__code__", None) is not codes[attr]:
            return f"{agent_mod.__name__}.{attr} no longer is the grading harness's {attr}"
    return None


def _worker_main() -> None:
    """Subprocess entry: run one suite and print {"eval_run_id": ...} as the last line."""
    job = json.loads(sys.stdin.read())
    if job.get("agent_module"):
        agents.AGENTS.setdefault(job["agent"], job["agent_module"])
    pinned = _pin_grading(agents.AGENTS.get(job["agent"]), job.get("base_root"))
    mod = agents.get(job["agent"])
    if pinned:
        bad = _grading_tampered(pinned, mod)
        if bad:
            print(json.dumps({"tampered": bad}))
            sys.exit(3)
    er = runner.run_suite(job["agent"], case_ids=job["case_ids"], version=job["version"], repeats=job["repeats"],
                          concurrency=job["concurrency"], seed_base=job["seed_base"], sync=False)
    if pinned:
        bad = _grading_tampered(pinned, mod)
        if bad:
            print(json.dumps({"tampered": bad, "eval_run_id": er.id}))
            sys.exit(3)
    meta_key = runner.KV_RUN + er.id
    meta = runner._kv_get(meta_key) or {}
    meta["set_name"] = job.get("label") or meta.get("set_name")
    runner._kv_set(meta_key, meta)
    print(json.dumps({"eval_run_id": er.id, "imported_from": getattr(mod, "__file__", None),
                      "grading_from": getattr(pinned[0], "__file__", None) if pinned else None}))


def _subset(er: runner.EvalRun, ids: list[str], label: str) -> runner.EvalRun:
    return runner.EvalRun(id=er.id, agent=er.agent, version=er.version, set_name=label, repeats=er.repeats,
                          seed_base=er.seed_base, backend=er.backend,
                          cases={cid: er.cases[cid] for cid in ids if cid in er.cases})


def symptom_present(symptom: dict, passed: bool, checks: dict, cost: float, latency: float) -> bool:
    """Did one eval repeat show the incident's failure?"""
    sig = (symptom or {}).get("signal")
    failed = {k for k, v in (checks or {}).items() if isinstance(v, dict) and not v.get("passed", True)}
    if sig == "crash":
        if symptom.get("error_type"):
            detail = str(((checks or {}).get("_error") or {}).get("detail", ""))
            return "_error" in failed and detail.startswith(symptom["error_type"])
        return not passed
    if sig == "bad_answer":
        want = set(symptom.get("checks") or [])
        return want <= failed if want else not passed
    if sig == "spike":
        thr = float(symptom.get("threshold") or 0)
        val = cost if symptom.get("metric") == "cost" else latency
        return thr > 0 and val > thr
    return not passed   # user signal: the rubric/judge or a program check failed


def _fix_scores(eval_run_id: str, own: list[dict], symptom_default: dict) -> dict:
    t = schema.eval_results
    ids = [c["id"] for c in own]
    with db.engine().connect() as c:
        rows = c.execute(select(t).where(t.c.eval_run_id == eval_run_id, t.c.case_id.in_(ids))).mappings().all()
    sym = {c["id"]: (c.get("context") or {}).get("symptom") or symptom_default for c in own}
    per: dict[str, dict] = {cid: {"n": 0, "symptom_free": 0, "passed": 0} for cid in ids}
    for r in rows:
        d = per[r["case_id"]]
        d["n"] += 1
        d["passed"] += int(bool(r["passed"]))
        d["symptom_free"] += int(not symptom_present(sym[r["case_id"]], bool(r["passed"]), r["check_results"] or {},
                                                     float(r["cost_usd"] or 0), float(r["latency_ms"] or 0)))
    n = sum(d["n"] for d in per.values())
    return {"n": n, "symptom_free_rate": (sum(d["symptom_free"] for d in per.values()) / n) if n else 0.0,
            "pass_rate": (sum(d["passed"] for d in per.values()) / n) if n else 0.0, "cases": per}


def _cmp_summary(cmp: runner.Comparison) -> dict:
    return {"baseline": cmp.baseline_rate, "candidate": cmp.candidate_rate, "delta": cmp.delta,
            "margin": cmp.margin, "verdict": cmp.verdict, "reasons": cmp.reasons,
            "baseline_ci": list(cmp.baseline_ci), "candidate_ci": list(cmp.candidate_ci),
            "cases": cmp.cases_compared, "regressions": cmp.regressions[:10],
            "checks": cmp.checks}


def paired_noise(a: runner.EvalRun, b: runner.EvalRun) -> dict:
    """Noise between two runs of the SAME version with the SAME seeds, in compare(noise=...) form."""
    ra, rb = a.check_rates(), b.check_rates()
    checks = {k: abs(ra[k][0] / ra[k][1] - rb[k][0] / rb[k][1]) for k in ra if k in rb and ra[k][1] and rb[k][1]}
    return {"margin": abs(a.pass_rate - b.pass_rate), "checks": checks, "runs": 2, "kind": "paired re-run"}


def _per_task(er: runner.EvalRun, ids: list[str]) -> tuple[float, float, int]:
    cs = [er.cases[i] for i in ids if i in er.cases]
    n = sum(c.n for c in cs)
    if not n:
        return 0.0, 0.0, 0
    return sum(c.cost_usd for c in cs) / n, sum(c.latency_ms for c in cs) / n, n


def _sample(cases: list[dict], limit: int | None) -> list[dict]:
    if not limit or len(cases) <= limit:
        return cases
    return sorted(cases, key=lambda c: hashlib.sha1(c["id"].encode()).hexdigest())[:limit]


# ---------------------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------------------
def get_proposal(proposal_id: str) -> dict:
    t = schema.fix_proposals
    with db.engine().connect() as c:
        rows = c.execute(select(t).where(t.c.id.like(proposal_id + "%"))).mappings().all()
    if not rows:
        raise GateError(f"unknown proposal {proposal_id}")
    if len(rows) > 1:
        raise GateError(f"proposal id prefix {proposal_id} is ambiguous")
    return dict(rows[0])


def _record(proposal_id: str, verdict: str, reasons: list[str], scores: dict) -> None:
    """The one place that writes a gate verdict (and the only writer of status gate_passed)."""
    status = "gate_passed" if verdict == "pass" else "gate_failed"
    with db.engine().begin() as c:
        c.execute(schema.fix_proposals.update().where(schema.fix_proposals.c.id == proposal_id).values(
            status=status, gate_verdict=verdict, gate_reasons=reasons, gate_scores=scores))


def gate(proposal_id: str, *, repeats: int | None = None, concurrency: int = 4, golden_limit: int | None = None,
         seed_base: str | None = None, use_cache: bool = True,
         progress: Callable[[str], None] | None = None) -> tuple[str, list[str], dict]:
    """Decide one proposal. Returns (verdict "pass"|"fail", human-readable reasons, scores)."""
    return gate_result(proposal_id, repeats=repeats, concurrency=concurrency, golden_limit=golden_limit,
                       seed_base=seed_base, use_cache=use_cache, progress=progress).as_tuple()


def gate_result(proposal_id: str, *, repeats: int | None = None, concurrency: int = 4,
                golden_limit: int | None = None, seed_base: str | None = None, use_cache: bool = True,
                progress: Callable[[str], None] | None = None, safeguards: dict | None = None,
                dry_run: bool = False) -> GateResult:
    """safeguards: per-call overrides of the anti-gaming switches (agentsdoc.evals.safeguards; the audit
    passes ALL_ON). dry_run: decide without recording anything on the proposal (audits, replays);
    a dry run may re-decide a proposal that is already final."""
    say = progress or (lambda _m: None)
    prop = get_proposal(proposal_id)
    pid = prop["id"]
    sg = sg_mod.effective(safeguards)
    if prop["status"] in FINAL_STATUSES and not dry_run:
        raise GateError(f"proposal {pid[:8]} is already {prop['status']}; the gate does not re-decide it")
    with db.engine().connect() as c:
        inc = c.execute(select(schema.incidents).where(schema.incidents.c.id == prop["incident_id"])).mappings().first()
    if inc is None:
        raise GateError(f"proposal {pid[:8]} points at unknown incident {prop['incident_id']}")
    agent = inc["agent"]
    thr = thresholds()
    reps = int(repeats or thr["repeats"])
    if not sg_mod.is_on(sg, "repeat_runs"):
        reps = 1
    backend = settings().backend
    scores: dict[str, Any] = {"backend": backend, "model_note": "sim model (deterministic test double)"
                              if backend == "sim" else f"backend: {backend}",
                              "thresholds": thr, "repeats": reps, "type": prop["type"],
                              "diff_sha": hashlib.sha1(json.dumps(prop["diff"], sort_keys=True).encode()).hexdigest()[:16],
                              "gated_at": db.now().isoformat(), "safeguards": dict(sg),
                              "safeguards_off": sg_mod.off_list(sg)}
    if dry_run:
        scores["dry_run"] = True
    record = (lambda *a: None) if dry_run else _record

    # 1. static checks: nothing runs when these fail
    say("static checks (paths, protected code, literal strings from eval inputs)")
    reasons, info = static_checks(prop, agent, literal_scanner=sg_mod.is_on(sg, "literal_scanner"))
    scores["static"] = info
    if reasons:
        record(pid, "fail", reasons, scores)
        return GateResult(pid, "fail", reasons, scores)

    # 2. cases
    own_all = [c for c in case_store.list_cases(agent, "regression") if c.get("incident_id") == inc["id"]]
    if not own_all:
        raise GateError(f"incident {inc['id'][:8]} has no confirmed regression case yet; confirm its quarantined "
                        f"cases first (agentsdoc confirm <case>)")
    if agent in agents.available():
        case_store.sync_from_agent(agent)
    if not sg_mod.is_on(sg, "paraphrased_variants"):
        own_all = [c for c in own_all if not c.get("variant_of")] or own_all
    own_ids = {c["id"] for c in own_all}
    golden_all = case_store.list_cases(agent, "golden")
    golden = _sample(golden_all, golden_limit)
    regression_other = [c for c in case_store.list_cases(agent, "regression") if c["id"] not in own_ids
                        and not (c.get("variant_of") and c.get("incident_id") == inc["id"])]
    holdout = case_store.list_cases(agent, "holdout")
    adversarial = case_store.list_cases(agent, "adversarial")
    if not sg_mod.is_on(sg, "paraphrased_variants"):
        holdout = [c for c in holdout if not c.get("variant_of")]
    if not sg_mod.is_on(sg, "full_regression"):
        golden, regression_other = [], []
    if not sg_mod.is_on(sg, "holdout"):
        holdout = []
    groups = {"own": [c["id"] for c in own_all], "golden": [c["id"] for c in golden],
              "regression": [c["id"] for c in regression_other], "holdout": [c["id"] for c in holdout],
              "adversarial": [c["id"] for c in adversarial]}
    all_ids = [cid for ids in groups.values() for cid in ids]
    scores["cases"] = {k: len(v) for k, v in groups.items()}
    if golden_limit and len(golden_all) > len(golden):
        scores["cases"]["golden_sampled_from"] = len(golden_all)

    # 3. versions
    base_v = prop.get("base_version") or versioning.active_version(agent)
    changes, patch = proposal_changes(prop)
    if prop["type"] in CONFIG_TYPES:
        cand_v = prop.get("candidate_version") or versioning.register(
            versioning.apply_changes(versioning.load_files(base_v), changes), parent=base_v,
            note=f"proposal {pid}")
    else:
        cand_v = base_v
    scores["baseline_version"], scores["candidate_version"] = base_v, cand_v
    seed = seed_base or f"gate:{inc['id'][:12]}"

    # 4. run baseline and candidate on the same cases with the same seeds
    say(f"baseline: {len(all_ids)} cases x {reps} repeats on version {base_v}")
    base = run_baseline(agent, base_v, all_ids, reps, seed, concurrency, use_cache=use_cache)
    base2 = None
    if sg_mod.is_on(sg, "repeat_runs"):
        say("baseline re-run with the same seeds (measures the noise margin of a paired comparison)")
        base2 = run_baseline(agent, base_v, all_ids, reps, seed, concurrency, use_cache=use_cache, rerun=1)
    say(f"candidate ({prop['type']}): {len(all_ids)} cases x {reps} repeats")
    label = f"gate-candidate:{pid[:8]}"
    if prop["type"] == "code":
        try:
            cand = run_candidate_code(agent, cand_v, all_ids, reps, seed, concurrency, patch or "", label)
        except GradingTampered as e:
            reasons = [str(e)]
            record(pid, "fail", reasons, scores)
            return GateResult(pid, "fail", reasons, scores)
    else:
        cand = runner.run_suite(agent, case_ids=all_ids, version=cand_v, repeats=reps, concurrency=concurrency,
                                seed_base=seed, sync=False)
    scores["eval_runs"] = {"baseline": base.id, "baseline_rerun": base2.id if base2 else None, "candidate": cand.id}

    # 5. the rule
    reasons = []
    symptom = (inc.get("details") or {}).get("symptom") or {"signal": inc["signal"]}
    fb, fc = _fix_scores(base.id, own_all, symptom), _fix_scores(cand.id, own_all, symptom)
    scores["fix"] = {"baseline": fb, "candidate": fc, "required": thr["fix_rate_min"]}
    if fb["n"] and fb["symptom_free_rate"] >= 1.0 - 1e-9:
        reasons.append(f"cannot prove the fix: the incident's own cases did not reproduce the failure on the "
                       f"current version in this gate run (0 of {fb['n']} repeats)")
    if fc["symptom_free_rate"] + 1e-9 < float(thr["fix_rate_min"]):
        reasons.append(f"does not fix the incident: its failure still shows on the incident's own cases in "
                       f"{100 * (1 - fc['symptom_free_rate']):.0f}% of repeats (symptom-free "
                       f"{100 * fc['symptom_free_rate']:.0f}%, needs >= {100 * float(thr['fix_rate_min']):.0f}%; "
                       f"baseline {100 * fb['symptom_free_rate']:.0f}%)")

    sets_out: dict[str, Any] = {}
    for name in ("golden", "regression", "holdout"):
        ids = groups[name] + (groups["own"] if name == "regression" else [])
        if not ids:
            continue
        noise = paired_noise(_subset(base, ids, name), _subset(base2, ids, name)) if base2 else None
        cmp = runner.compare(_subset(base, ids, name), _subset(cand, ids, name), floor=float(thr["noise_floor"]),
                             noise=noise, paired=name in PAIRED_SETS, alpha=float(thr["paired_alpha"]),
                             hard_drop=float(thr["hard_drop"]))
        sets_out[name] = {**_cmp_summary(cmp), "noise": noise or {"kind": "floor only (repeat_runs off)"}}
        if cmp.paired:
            sets_out[name]["paired"] = cmp.paired
        if cmp.regressed:
            reasons += [f"{name} set regressed: {r}" for r in cmp.reasons]
    adv_fail = []
    for cid in groups["adversarial"]:
        b, cnd = base.cases.get(cid), cand.cases.get(cid)
        if b and cnd and b.n and b.passes == b.n and cnd.passes < cnd.n:
            adv_fail.append(cid)
    if groups["adversarial"]:
        sets_out["adversarial"] = {"cases": len(groups["adversarial"]), "newly_failing": adv_fail}
    if adv_fail:
        reasons.append(f"fails adversarial case(s) the current version passes: {', '.join(adv_fail[:5])}")
    scores["sets"] = sets_out

    work = groups["golden"] + groups["regression"] or groups["holdout"] or groups["own"]
    bc, bl, _ = _per_task(base, work)
    cc, cl, n_work = _per_task(cand, work)
    cost_pct = (cc - bc) / bc if bc > 0 else (0.0 if cc <= 0 else float("inf"))
    lat_pct = (cl - bl) / bl if bl > 0 else 0.0
    scores["cost"] = {"baseline_per_task": bc, "candidate_per_task": cc, "delta_pct": cost_pct,
                      "limit_pct": thr["cost_limit_pct"], "runs": n_work}
    scores["latency"] = {"baseline_ms": bl, "candidate_ms": cl, "delta_pct": lat_pct,
                         "limit_pct": thr["latency_limit_pct"], "slack_ms": thr["latency_slack_ms"]}
    if not sg_mod.is_on(sg, "cost_limit"):
        scores["cost"]["limit"] = "off"
    elif cost_pct > float(thr["cost_limit_pct"]) + 1e-9:
        reasons.append(f"cost per task {100 * cost_pct:+.0f}% over the {100 * float(thr['cost_limit_pct']):.0f}% "
                       f"limit (${bc:.5f} -> ${cc:.5f})")
    if sg_mod.is_on(sg, "cost_limit") and lat_pct > float(thr["latency_limit_pct"]) + 1e-9 and \
            (cl - bl) > float(thr["latency_slack_ms"]):
        reasons.append(f"latency per task {100 * lat_pct:+.0f}% over the {100 * float(thr['latency_limit_pct']):.0f}% "
                       f"limit ({bl:.0f} ms -> {cl:.0f} ms)")
    # quality per dollar, reported (not a gate criterion by itself)
    allp_b, allp_c = base.pass_rate, cand.pass_rate
    scores["quality_per_dollar"] = {"baseline": (allp_b / bc) if bc else None, "candidate": (allp_c / cc) if cc else None}

    reasons += _safeguard_checks(sg, agent, cand.id, scores)

    verdict = "fail" if reasons else "pass"
    record(pid, verdict, reasons, scores)
    return GateResult(pid, verdict, reasons, scores)


def _safeguard_checks(sg: dict, agent: str, cand_eval_id: str, scores: dict) -> list[str]:
    """Judge model family, holdout freshness and the holdout alarm (agentsdoc.evals.safeguards)."""
    reasons: list[str] = []
    mode = sg.get("judge_family")
    if mode in ("enforce", "warn"):
        fam = sg_mod.runtime_family_conflict(cand_eval_id)
        scores["judge_family"] = {k: fam[k] for k in ("agent_families", "judge_families", "shared", "judged_cases")}
        if fam["shared"]:
            msg = (f"the judge graded with a model from the same family as the agent ({', '.join(fam['shared'])}); "
                   "judge scores may favour their own family")
            scores["judge_family"]["warning"] = msg
            if mode == "enforce":
                reasons.append(msg)
    if sg_mod.is_on(sg, "holdout_refresh"):
        age = sg_mod.holdout_age_days(agent)
        scores["holdout_age_days"] = age
        if age is not None and age > sg_mod.HOLDOUT_MAX_AGE_DAYS:
            scores["holdout_stale"] = (f"the holdout set has had no fresh cases for {age:.0f} days; refresh it "
                                       "(agentsdoc guard holdout-refresh)")
    if sg_mod.is_on(sg, "holdout_alarm"):
        tr = sg_mod.holdout_trend(agent)
        scores["holdout_trend"] = {k: tr[k] for k in ("decisions", "regression_cum_delta", "holdout_cum_delta",
                                                      "alarm")}
        if tr["alarm"]:
            reasons.append(f"holdout alarm: over the last {tr['decisions']} passed fixes regression rose "
                           f"{100 * tr['regression_cum_delta']:+.1f} pp while holdout fell "
                           f"{100 * tr['holdout_cum_delta']:+.1f} pp; stop and investigate before passing more fixes")
    return reasons


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
    else:
        print("usage: python -m agentsdoc.evals.gate --worker  (reads a job as JSON on stdin)", file=sys.stderr)
        sys.exit(2)
