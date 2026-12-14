"""Recovery controller for slipped/unstable Rubik's Cube grasp poses."""

from __future__ import annotations

import torch


def compute_recovery_q16(
    current_q16: torch.Tensor,
    cube_pos: torch.Tensor,
    palm_origin: tuple[float, float, float] = (0.0, 0.0, 0.05),
) -> torch.Tensor:
    """Return a gentle cradling posture when the cube drifts away from the palm."""
    nominal = torch.tensor(
        [
            1.15, 0.25, 0.45, 0.40,
            0.05, 0.72, 0.68,
            0.00, 0.75, 0.68,
            0.00, 0.72, 0.68,
            -0.05, 0.65, 0.60,
        ],
        dtype=current_q16.dtype,
        device=current_q16.device,
    ).unsqueeze(0).expand_as(current_q16)
    palm_t = torch.tensor(palm_origin, dtype=cube_pos.dtype, device=cube_pos.device)
    err = torch.linalg.vector_norm(cube_pos - palm_t, dim=-1, keepdim=True)
    alpha = torch.clamp(err / 0.10, 0.15, 0.65)
    return (1.0 - alpha) * current_q16 + alpha * nominal
