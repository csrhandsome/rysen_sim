"""Skill transition helpers: smooth EMA action handoff and grasp-settlement verification."""

from __future__ import annotations

import torch


def blend_target_q16(prev_q16: torch.Tensor, next_q16: torch.Tensor, alpha: float) -> torch.Tensor:
    """Interpolate active 16-DOF joint targets across skill boundaries."""
    a = float(max(0.0, min(1.0, alpha)))
    return (1.0 - a) * prev_q16 + a * next_q16


def is_cube_settled(
    linvel: torch.Tensor,
    angvel: torch.Tensor,
    *,
    linvel_thresh: float = 0.08,
    angvel_thresh: float = 1.0,
) -> torch.Tensor:
    """Return boolean mask indicating the cube is quiescent enough for the next skill."""
    v = torch.linalg.vector_norm(linvel, dim=-1)
    w = torch.linalg.vector_norm(angvel, dim=-1)
    return (v < linvel_thresh) & (w < angvel_thresh)
