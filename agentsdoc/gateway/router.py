"""Model router. route(task_type, features) -> (alias, reason).

v1 is the rules in config/routing.yaml. v2 (a small classifier trained on eval
results) plugs in through the optional `classifier` key in routing.yaml.
"""
from __future__ import annotations

import logging
import threading
from typing import Any

log = logging.getLogger(__name__)
_warned: set[str] = set()
_warned_lock = threading.Lock()


def _warn_once(key: str, msg: str) -> None:
    """Log a warning the first time `key` is seen in this process (the router runs on every call)."""
    with _warned_lock:
        if key in _warned:
            return
        _warned.add(key)
    log.warning(msg)


def _match(when: dict, task_type: str | None, f: dict) -> bool:
    for key, want in (when or {}).items():
        if key == "task_type":
            wants = want if isinstance(want, list) else [want]
            if task_type not in wants:
                return False
        elif key.startswith("min_"):
            if float(f.get(key[4:], 0) or 0) < float(want):
                return False
        elif key.startswith("max_"):
            if float(f.get(key[4:], 0) or 0) > float(want):
                return False
        else:
            wants = want if isinstance(want, list) else [want]
            if f.get(key) not in wants:
                return False
    return True


def route(task_type: str | None, features: dict[str, Any], cfg: dict[str, Any]) -> tuple[str, str]:
    for rule in cfg.get("rules") or []:
        if _match(rule.get("when") or {}, task_type, features):
            return rule["use"], f"rule:{rule.get('name', '?')}"
    clf = cfg.get("classifier")
    if clf:
        try:
            from agentsdoc.gateway import router_v2
            alias = router_v2.predict(clf, task_type, features)
            if alias:
                return alias, "classifier"
        except Exception as e:  # noqa: BLE001 - a broken classifier must not break routing; fall back to v1
            _warn_once(f"{type(e).__name__}:{e}",
                       f"router v2 classifier failed ({type(e).__name__}: {e}); falling back to the v1 rules "
                       "(task_types/default in routing.yaml). Logged once per distinct error.")
    by_type = (cfg.get("task_types") or {}).get(task_type or "")
    if by_type:
        return by_type, f"task_type:{task_type}"
    return cfg.get("default", "small"), "default"
