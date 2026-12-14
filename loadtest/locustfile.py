"""Locust version of the gateway load test (optional; the numbers in docs/results/loadtest.md come
from loadtest/loadgen.py, which needs no extra packages).

    pip install locust
    python -m loadtest.loadgen corpus --n 1000          # record the request corpus once
    locust -f loadtest/locustfile.py --host http://127.0.0.1:8787 --headless -u 32 -r 4 -t 2m

Each simulated user replays requests from the same corpus (real agent conversations recorded
with the sim model) as one agent run: same X-Agentsdoc-Run-Id for a few calls, model "auto".
"""
from __future__ import annotations

import itertools
import json
import os
import uuid
from pathlib import Path

from locust import HttpUser, between, task

CORPUS = Path(os.environ.get("AGENTSDOC_LOADTEST_CORPUS", Path(__file__).parent / "out" / "corpus.jsonl"))
_records = [json.loads(x) for x in CORPUS.read_text().splitlines() if x.strip()] if CORPUS.exists() else []
_cursor = itertools.count()


class AgentUser(HttpUser):
    wait_time = between(0, 0.05)

    def on_start(self) -> None:
        if not _records:
            raise RuntimeError(f"no corpus at {CORPUS}; run: python -m loadtest.loadgen corpus --n 1000")
        self.run_id = uuid.uuid4().hex
        self.calls = 0

    @task
    def chat(self) -> None:
        rec = _records[next(_cursor) % len(_records)]
        if self.calls >= 8:                       # a new "run" every 8 calls
            self.run_id, self.calls = uuid.uuid4().hex, 0
        self.calls += 1
        headers = {"X-Agentsdoc-Agent": "loadtest", "X-Agentsdoc-Run-Id": self.run_id, **rec.get("headers", {})}
        version = os.environ.get("AGENTSDOC_LOADTEST_VERSION")
        if version:
            headers["X-Agentsdoc-Version"] = version
        with self.client.post("/v1/chat/completions", json={**rec["body"], "model": "auto"}, headers=headers,
                              name="/v1/chat/completions", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
