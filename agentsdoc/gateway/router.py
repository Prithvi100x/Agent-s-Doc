"""Model router. route(task_type, features) -> (alias, reason).

v1 is the rules in config/routing.yaml. v2 (a small classifier trained on eval
results) plugs in through the optional `classifier` key in routing.yaml.
"""
from __future__ import annotations

from typing import Any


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
        except Exception:
            pass
    by_type = (cfg.get("task_types") or {}).get(task_type or "")
    if by_type:
        return by_type, f"task_type:{task_type}"
    return cfg.get("default", "small"), "default"
