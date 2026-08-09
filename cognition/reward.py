"""GRPO 可验证奖励（RLVR）。"""
from __future__ import annotations

import json

from domains.registry import DOMAINS

VALID_SEVERITY = {"low", "medium", "high"}
REQUIRED = {"defect_type", "location", "severity", "cause", "suggestion"}

KNOWN_DEFECTS: set[str] = set()
for _cfg in DOMAINS.values():
    KNOWN_DEFECTS |= _cfg.known_defect_terms()


def score_one(text: str) -> float:
    reward = 0.0
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e == -1:
        return 0.0
    try:
        obj = json.loads(text[s : e + 1])
    except Exception:
        return 0.0
    reward += 0.4

    if REQUIRED.issubset(obj.keys()) and obj.get("severity") in VALID_SEVERITY:
        reward += 0.4

    if str(obj.get("defect_type", "")) in KNOWN_DEFECTS:
        reward += 0.2

    return round(reward, 3)


def qc_json_reward(completions, **kwargs):
    return [score_one(c) for c in completions]
