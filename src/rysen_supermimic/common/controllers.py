"""Differentiable controllers for Rysen APEX 16-DoF active joints."""

from __future__ import annotations

import torch


def residual_ema_target(
    action: torch.Tensor,
    prev_residual: torch.Tensor,
    reference_ctrl: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    encoder_bias: torch.Tensor,
    *,
    residual_scale: float = 0.45,
    residual_clip: float = 0.60,
    ema_alpha: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute EMA-smoothed residual and clamped absolute joint position target.

    Returns ``(smoothed_residual, executed_target)``.
    """
    raw_residual = (action.clamp(-1.0, 1.0) * residual_scale).clamp(-residual_clip, residual_clip)
    smoothed = ema_alpha * raw_residual + (1.0 - ema_alpha) * prev_residual
    target = (reference_ctrl + smoothed - encoder_bias).clamp(lower, upper)
    return smoothed, target


def absolute_ema_target(
    action: torch.Tensor,
    prev_target: torch.Tensor,
    center: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    encoder_bias: torch.Tensor,
    *,
    action_scale: float = 0.65,
    ema_alpha: float = 0.35,
    max_step: float | None = None,
    age: torch.Tensor | None = None,
    warmup_steps: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute EMA-smoothed absolute joint target around ``center``.

    Returns ``(smoothed_cmd, executed_target)`` where ``executed_target`` accounts for encoder bias.
    """
    requested = (center + action_scale * action.clamp(-1.0, 1.0)).clamp(lower, upper)
    delta = ema_alpha * (requested - prev_target)
    if max_step is not None:
        delta = delta.clamp(-max_step, max_step)
    cmd = (prev_target + delta).clamp(lower, upper)
    if age is not None and warmup_steps > 0:
        cmd = torch.where((age < warmup_steps).unsqueeze(-1), center, cmd)
    return cmd, (cmd - encoder_bias).clamp(lower, upper)


def apex_pd_torque(
    q_active: torch.Tensor,
    qd_active: torch.Tensor,
    target_u: torch.Tensor,
    kp: torch.Tensor,
    kd_bias: torch.Tensor,
    force_lower: torch.Tensor,
    force_upper: torch.Tensor,
    *,
    gear: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable position-actuator torque matching MuJoCo XML actuators.

    Preserves asymmetric pull-only limits (``force_lower == 0`` on distal joints).
    """
    tau = kp * (target_u - q_active) + kd_bias * qd_active
    if gear is not None:
        tau = gear * tau
    return torch.clamp(tau, min=force_lower, max=force_upper)
