"""Curriculum helpers for Rysen APEX pen spinning."""

from __future__ import annotations


def get_curriculum_value(env, term_name: str, default: float = 0.0) -> float:
    """Safely read scalar curriculum progress in [0, 1] from mjlab's curriculum manager."""
    manager = getattr(env, "curriculum_manager", None)
    if manager is None:
        return default
    state = getattr(manager, "_term_state", None)
    if isinstance(state, dict) and term_name in state:
        val = state[term_name]
        if isinstance(val, dict) and "value" in val:
            return float(val["value"])
        if isinstance(val, (int, float)):
            return float(val)
    return default


def linear_step_curriculum(
    env,
    env_ids,
    total_env_steps: int = 200_000,
    warmup_env_steps: int = 20_000,
) -> dict[str, float]:
    """Flat 0 during warmup, then linear ramp to 1."""
    del env_ids
    if warmup_env_steps >= total_env_steps:
        raise ValueError("warmup_env_steps must be smaller than total_env_steps")
    step = env.common_step_counter
    progress = min(max((step - warmup_env_steps) / float(total_env_steps - warmup_env_steps), 0.0), 1.0)
    return {"value": progress, "progress": progress}
