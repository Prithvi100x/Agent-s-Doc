"""Text helpers for model output."""
from __future__ import annotations

import re

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)


def strip_think(text: str | None) -> str:
    """Remove reasoning blocks (<think>...</think>) that Qwen3 and similar models emit.

    Also drops an unterminated trailing <think> (output cut off by max_tokens) and a stray
    leading "</think>" (some templates put the opening tag in the prompt). None -> "".
    """
    if not text:
        return ""
    out = _THINK.sub("", text)
    out = _OPEN_THINK.sub("", out)
    if "</think>" in out.lower():
        out = re.split(r"</think>", out, flags=re.IGNORECASE)[-1]
    return out.strip()
