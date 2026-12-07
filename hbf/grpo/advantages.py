"""Group-relative advantages (Dr.GRPO: group-mean baseline, no std division).

`compute_group_advantages`: a degenerate group (all rewards
exactly equal) returns None so the caller skips it.
"""
from __future__ import annotations

from typing import Sequence


def compute_group_advantages(rewards: Sequence[float], method: str = "grpo") -> list[float] | None:
    rewards = [float(r) for r in rewards]
    if method == "reinforce":
        return rewards
    if method == "grpo":
        if len(rewards) < 2:
            raise ValueError(f"GRPO needs a group of at least 2 rollouts, got {len(rewards)}")
        if all(r == rewards[0] for r in rewards):
            return None
        b = sum(rewards) / len(rewards)
        return [r - b for r in rewards]
    raise ValueError(f"Unknown advantage method: {method!r}")
