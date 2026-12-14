"""A fast, sandboxed test harness for many variants of one tiny repo.

Used by the task-bank generator (to find mutants that make tests fail) and by the sim
policy (as its stand-in for "understanding" code: it checks a candidate repair against
the test code it has read). Each call runs ONE child process (`python -I`, in a temp
dir, with a time limit) that imports the variant modules fresh for every variant and
calls each test_* function directly. Tests may use pytest.raises / pytest.approx.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

WORKER = r'''
import importlib, json, os, signal, sys
sys.dont_write_bytecode = True
job = json.loads(sys.stdin.read())
src_dir = job["src_dir"]
sys.path.insert(0, src_dir)
try:
    import pytest  # noqa: F401
except ImportError:
    pass

class Timeout(Exception):
    pass

def _alarm(*_):
    raise Timeout()

signal.signal(signal.SIGALRM, _alarm)
modnames = [os.path.splitext(os.path.basename(p))[0] for p in job["src"]]
results = []
for variant in job["variants"]:
    for rel, text in {**job["src"], **variant}.items():
        with open(os.path.join(src_dir, os.path.basename(rel)), "w") as fh:
            fh.write(text)
    for m in modnames:
        sys.modules.pop(m, None)
    importlib.invalidate_caches()
    failing = []
    for tpath, tsrc in job["tests"].items():
        ns = {"__name__": "t_" + os.path.basename(tpath)[:-3]}
        signal.alarm(3)
        try:
            exec(compile(tsrc, tpath, "exec"), ns)
        except BaseException:
            signal.alarm(0)
            failing.append(tpath + "::<import>")
            continue
        signal.alarm(0)
        for name, fn in list(ns.items()):
            if name.startswith("test_") and callable(fn):
                signal.alarm(3)
                try:
                    fn()
                except BaseException:
                    failing.append(tpath + "::" + name)
                finally:
                    signal.alarm(0)
    results.append(failing)
print(json.dumps(results))
'''


def run_variants(src: dict[str, str], tests: dict[str, str], variants: list[dict[str, str]],
                 timeout: float = 600) -> list[list[str]]:
    """For each variant ({path: text} overrides of `src`), the list of failing test ids.

    A test id is "<test path>::<test name>", or "<test path>::<import>" when the test
    module itself fails to import.
    """
    if not variants:
        return []
    with tempfile.TemporaryDirectory(prefix="fixit-harness-") as td:
        src_dir = os.path.join(td, "src")
        os.mkdir(src_dir)
        job = {"src_dir": src_dir, "src": src, "tests": tests, "variants": variants}
        p = subprocess.run([sys.executable, "-I", "-c", WORKER], input=json.dumps(job), capture_output=True,
                           text=True, timeout=timeout, cwd=td,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-2000:])
        return json.loads(p.stdout)
