"""Schema for investigator output. A malformed proposal is rejected before anything runs.

Shape check (pydantic) first, then meaning: allowed paths for the type (the gate's path
policy), YAML that parses, a change that really changes something, a code diff that
applies to the current code. Paths in config changes are relative to config/.
"""
from __future__ import annotations

import difflib
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agentsdoc.evals import gate as gate_rules

MAX_PROPOSALS = 3
MAX_TEXT = 200_000


class Proposal(BaseModel):
    """One candidate fix as the investigator must return it."""
    model_config = ConfigDict(extra="ignore")

    cause: str = Field(min_length=3, max_length=4000)
    type: Literal["config", "prompt", "guardrail", "code"]
    change: dict[str, str] | str
    expected_effect: str = Field(min_length=3, max_length=4000)
    risk: Literal["low", "medium", "high"]

    @model_validator(mode="before")
    @classmethod
    def _aliases(cls, data: Any) -> Any:
        # Real models drift on key names; accept the obvious synonyms, nothing looser.
        if isinstance(data, dict):
            data = dict(data)
            for alt in ("diff", "patch", "changes"):
                if "change" not in data and alt in data:
                    data["change"] = data.pop(alt)
            if "expected_effect" not in data and "effect" in data:
                data["expected_effect"] = data.pop("effect")
        return data

    @field_validator("cause", "expected_effect", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

    @field_validator("type", "risk", mode="before")
    @classmethod
    def _lower(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("change")
    @classmethod
    def _size(cls, v: Any) -> Any:
        total = len(v) if isinstance(v, str) else sum(len(k) + len(t) for k, t in v.items())
        if total > MAX_TEXT:
            raise ValueError(f"change is too large ({total} characters)")
        if not v:
            raise ValueError("change is empty")
        return v


def semantic_problems(p: Proposal, agent: str, config_files: dict[str, str]) -> list[str]:
    """Meaning-level checks. Empty list = acceptable to store and send to the gate."""
    probs: list[str] = []
    if p.type in gate_rules.CONFIG_TYPES:
        if not isinstance(p.change, dict):
            return [f"a {p.type} change must be an object {{path: new full text}}, got a string"]
        changed = False
        for raw_path, text in p.change.items():
            path = gate_rules.normalize_config_path(raw_path)
            prob = gate_rules.config_path_problem(agent, p.type, path)
            if prob:
                probs.append(prob)
                continue
            if path not in config_files and not path.startswith(f"prompts/{agent}/"):
                probs.append(f"config file {path} does not exist")
                continue
            if path.endswith((".yaml", ".yml")):
                try:
                    yaml.safe_load(text)
                except yaml.YAMLError as e:
                    probs.append(f"{path} is not valid YAML: {str(e).splitlines()[0]}")
                    continue
            old = config_files.get(path, "")
            if text.strip() == old.strip():
                continue
            if old and len(text) < 0.5 * len(old) and len(old) > 400:
                ratio = difflib.SequenceMatcher(None, old, text).quick_ratio()
                if ratio < 0.5:
                    probs.append(f"{path}: the new text drops most of the file (send the complete new file, "
                                 "not a fragment)")
                    continue
            changed = True
        if not probs and not changed:
            probs.append("the change does not modify any file")
    else:
        if not isinstance(p.change, str) or "+++ " not in p.change or "@@" not in p.change:
            return ["a code change must be a unified diff string with ---/+++ headers and @@ hunks"]
        fps = gate_rules.parse_unified_diff(p.change)
        if not fps:
            return ["the diff names no files"]
        for fp in fps:
            prob = gate_rules.code_path_problem(agent, fp.path)
            if prob:
                probs.append(prob)
        if not probs:
            ok, msg = gate_rules.check_patch_applies(p.change, [fp.path for fp in fps if not fp.new_file])
            if not ok:
                probs.append(f"the diff does not apply to the current code: {msg}")
    return probs


def validate(raw: Any, agent: str, config_files: dict[str, str],
             max_proposals: int = MAX_PROPOSALS) -> tuple[list[Proposal], list[dict]]:
    """(valid proposals, rejected [{index, errors, raw_type}]). Never raises on bad input."""
    if not isinstance(raw, dict) or not isinstance(raw.get("proposals"), list):
        return [], [{"index": None, "errors": ["reply is not an object with a 'proposals' list"]}]
    items = raw["proposals"]
    valid: list[Proposal] = []
    rejected: list[dict] = []
    for i, item in enumerate(items):
        if len(valid) >= max_proposals:
            rejected.append({"index": i, "errors": [f"more than {max_proposals} proposals; extra ones ignored"]})
            continue
        try:
            p = Proposal.model_validate(item)
        except ValidationError as e:
            errs = [f"{'.'.join(str(x) for x in err['loc']) or 'proposal'}: {err['msg']}" for err in e.errors()]
            rejected.append({"index": i, "errors": errs[:6],
                             "raw_type": item.get("type") if isinstance(item, dict) else None})
            continue
        probs = semantic_problems(p, agent, config_files)
        if probs:
            rejected.append({"index": i, "errors": probs, "raw_type": p.type})
            continue
        if isinstance(p.change, dict):
            p.change = {gate_rules.normalize_config_path(k): v for k, v in p.change.items()}
        valid.append(p)
    return valid, rejected
