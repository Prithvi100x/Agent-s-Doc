"""Single-line code mutation operators, shared by the task-bank generator and the sim policy.

Every family is *symmetric*: if an operator turns line A into line B, the same family
also offers B -> A. The task-bank generator uses the operators forward (to plant a bug)
and checks that the original line is among the candidates offered for the mutant. The
sim policy uses the very same operators to enumerate candidate one-line repairs of code
it has read through the agent's tools; it never sees which operator was used.

Families:
    comparison_flip   <  <=  >  >=  ==  !=
    wrong_operator    + - * / // += -= and/or min/max
    off_by_one        integer literal +-1, and ``len(x) +- 1`` added or removed
    wrong_variable    a local name read in place of another local of the same function
    missing_condition a ``not`` dropped from (or added to) an if/elif/while/return condition
    wrong_default     a default argument changed (bool flipped or int +-1)
    swapped_args      two adjacent positional arguments of a call swapped
"""
from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass

FAMILIES = ("comparison_flip", "wrong_operator", "off_by_one", "wrong_variable",
            "missing_condition", "wrong_default", "swapped_args")

_CMP = {"<": ["<=", ">"], "<=": ["<", ">="], ">": [">=", "<"], ">=": [">", "<="],
        "==": ["!="], "!=": ["=="]}
_ARITH = {"+": ["-"], "-": ["+"], "*": ["/"], "/": ["*", "//"], "//": ["/"],
          "+=": ["-="], "-=": ["+="]}
_NAME_SWAPS = {"and": ["or"], "or": ["and"], "min": ["max"], "max": ["min"]}


@dataclass(frozen=True)
class Edit:
    """Replace line `lineno` (1-based) of `path`, currently `old`, with `new`."""
    path: str
    lineno: int
    old: str
    new: str
    family: str

    def apply(self, source: str) -> str:
        lines = source.split("\n")
        if lines[self.lineno - 1] != self.old:
            raise ValueError("source does not match edit")
        lines[self.lineno - 1] = self.new
        return "\n".join(lines)


def _tokens(source: str) -> list[tokenize.TokenInfo]:
    try:
        return [t for t in tokenize.generate_tokens(io.StringIO(source).readline)
                if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                                  tokenize.COMMENT, tokenize.ENDMARKER)]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []


def _replace_span(lines: list[str], row: int, c0: int, c1: int, text: str) -> tuple[str, str]:
    old = lines[row - 1]
    return old, old[:c0] + text + old[c1:]


def _def_lines(tree: ast.AST | None) -> set[int]:
    if tree is None:
        return set()
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = n.body[0].lineno if n.body else n.lineno
            out.update(range(n.lineno, end))
    return out


def candidates(path: str, source: str, families: tuple[str, ...] | None = None) -> list[Edit]:
    """All single-line edits the families offer for `source` (deduplicated, stable order)."""
    fams = set(families or FAMILIES)
    lines = source.split("\n")
    toks = _tokens(source)
    try:
        tree: ast.AST | None = ast.parse(source)
    except SyntaxError:
        tree = None
    def_lines = _def_lines(tree)
    out: list[Edit] = []
    seen: set[tuple[int, str]] = set()

    def add(row: int, c0: int, c1: int, text: str, fam: str) -> None:
        if fam not in fams:
            return
        old, new = _replace_span(lines, row, c0, c1, text)
        if new == old or (row, new) in seen:
            return
        seen.add((row, new))
        out.append(Edit(path, row, old, new, fam))

    for i, t in enumerate(toks):
        (r0, c0), (r1, c1) = t.start, t.end
        if r0 != r1:
            continue
        prev = toks[i - 1] if i else None
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if t.type == tokenize.OP and t.string in _CMP:
            for alt in _CMP[t.string]:
                add(r0, c0, c1, alt, "comparison_flip")
        elif t.type == tokenize.OP and t.string in _ARITH:
            # skip "**", default "=" etc.; unary minus on literals is fine to flip
            for alt in _ARITH[t.string]:
                add(r0, c0, c1, alt, "wrong_operator")
        elif t.type == tokenize.NAME and t.string in _NAME_SWAPS:
            if t.string in ("min", "max") and not (nxt and nxt.string == "("):
                continue
            if prev is not None and prev.string == ".":
                continue
            for alt in _NAME_SWAPS[t.string]:
                add(r0, c0, c1, alt, "wrong_operator")
        elif t.type == tokenize.NUMBER and t.string.isdigit() and r0 not in def_lines:
            n = int(t.string)
            if n > 20:
                continue
            add(r0, c0, c1, str(n + 1), "off_by_one")
            if n > 0:
                add(r0, c0, c1, str(n - 1), "off_by_one")
        # "len(x)" <-> "len(x) + 1" / "len(x) - 1"
        if t.type == tokenize.NAME and t.string == "len" and nxt is not None and nxt.string == "(":
            depth, j = 0, i + 1
            while j < len(toks):
                s = toks[j].string
                if s in "([{" and toks[j].type == tokenize.OP:
                    depth += 1
                elif s in ")]}" and toks[j].type == tokenize.OP:
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if j >= len(toks) or toks[j].start[0] != r0:
                continue
            close = toks[j]
            a = toks[j + 1] if j + 1 < len(toks) else None
            b = toks[j + 2] if j + 2 < len(toks) else None
            if (a is not None and b is not None and a.string in ("+", "-") and b.string == "1"
                    and b.start[0] == r0):
                add(r0, close.end[1], b.end[1], "", "off_by_one")
            else:
                add(r0, close.end[1], close.end[1], " + 1", "off_by_one")
                add(r0, close.end[1], close.end[1], " - 1", "off_by_one")
        # "not" toggling right after if/elif/while/return/and/or
        if t.type == tokenize.NAME and t.string in ("if", "elif", "while", "return", "and", "or") and nxt:
            starts_expr = nxt.type in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING) or nxt.string in ("(", "[")
            if nxt.start[0] != r0 or not starts_expr or nxt.string in ("else", "lambda"):
                continue
            line_head = lines[r0 - 1].lstrip().split(" ", 1)[0]
            if t.string in ("and", "or") and line_head not in ("if", "elif", "while", "return"):
                continue
            if t.string == "return" and not _looks_boolean(lines[r0 - 1]):
                continue
            if nxt.string == "not":
                after = toks[i + 2] if i + 2 < len(toks) else None
                if after is not None and after.start[0] == r0:
                    add(r0, nxt.start[1], after.start[1], "", "missing_condition")
            else:
                add(r0, nxt.start[1], nxt.start[1], "not ", "missing_condition")

    if tree is not None:
        _ast_candidates(tree, lines, add)
    return out


def _looks_boolean(line: str) -> bool:
    body = line.strip()[len("return"):]
    return any(op in body for op in (" and ", " or ", "not ", "==", "!=", "<", ">", " in ", " is "))


def _segment(lines: list[str], node: ast.AST) -> tuple[int, int, int] | None:
    if node.lineno != getattr(node, "end_lineno", None):
        return None
    return node.lineno, node.col_offset, node.end_col_offset  # type: ignore[return-value]


def _ast_candidates(tree: ast.AST, lines: list[str], add) -> None:
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # wrong_default: bool flip or int +-1 in a default value
        args = fn.args
        for d in list(args.defaults) + [d for d in args.kw_defaults if d is not None]:
            if isinstance(d, ast.Constant) and _segment(lines, d):
                r, c0, c1 = _segment(lines, d)
                if isinstance(d.value, bool):
                    add(r, c0, c1, str(not d.value), "wrong_default")
                elif isinstance(d.value, int) and 0 <= d.value <= 100:
                    add(r, c0, c1, str(d.value + 1), "wrong_default")
                    if d.value > 0:
                        add(r, c0, c1, str(d.value - 1), "wrong_default")
        # wrong_variable: a local read replaced by another local of the same function
        params = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs if a.arg != "self"]
        stored = []
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id not in stored:
                stored.append(n.id)
        local = [x for x in params + stored if not x.startswith("_")]
        local = list(dict.fromkeys(local))
        if len(local) >= 2:
            for n in ast.walk(fn):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in local:
                    seg = _segment(lines, n)
                    if not seg:
                        continue
                    r, c0, c1 = seg
                    for alt in local:
                        if alt != n.id:
                            add(r, c0, c1, alt, "wrong_variable")
    # swapped_args: adjacent positional arguments of a call
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or len(call.args) < 2:
            continue
        if any(isinstance(a, ast.Starred) for a in call.args):
            continue
        for a, b in zip(call.args, call.args[1:]):
            sa, sb = _segment(lines, a), _segment(lines, b)
            if not sa or not sb or sa[0] != sb[0]:
                continue
            r = sa[0]
            line = lines[r - 1]
            ta, tb = line[sa[1]:sa[2]], line[sb[1]:sb[2]]
            if ta == tb:
                continue
            new = line[:sa[1]] + tb + line[sa[2]:sb[1]] + ta + line[sb[2]:]
            add(r, 0, len(line), new, "swapped_args")


def enclosing_function(source: str, lineno: int) -> str | None:
    """Name of the innermost function containing `lineno`, or None."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    best = None
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if n.lineno <= lineno <= (n.end_lineno or n.lineno):
                if best is None or n.lineno >= best.lineno:
                    best = n
    return best.name if best else None


def functions_called(source: str, func_names: set[str] | None = None) -> dict[str, set[str]]:
    """Map each function (or only `func_names`) to the names it calls (plain or attribute)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    out: dict[str, set[str]] = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if func_names is not None and n.name not in func_names:
                continue
            called = out.setdefault(n.name, set())
            for c in ast.walk(n):
                if isinstance(c, ast.Call):
                    f = c.func
                    if isinstance(f, ast.Name):
                        called.add(f.id)
                    elif isinstance(f, ast.Attribute):
                        called.add(f.attr)
                elif isinstance(c, ast.Attribute) and isinstance(c.ctx, ast.Load):
                    # properties / class attributes used like functions
                    called.add(c.attr)
    return out
