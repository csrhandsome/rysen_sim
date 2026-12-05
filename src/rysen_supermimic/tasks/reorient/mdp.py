"""Observation and controller shared by simulation and hardware."""

import numpy as np

from ...assets.hand import JOINTS

ACTION_SIZE = len(JOINTS)
OBS_SIZE = 3 * ACTION_SIZE + 3 + 6 + 6


def rotation_columns(quat):
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([
        1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y),
        2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x),
    ])


def yaw_goal(quat, angle_rad):
    w, x, y, z = quat
    c, s = np.cos(angle_rad / 2), np.sin(angle_rad / 2)
    return np.array([c*w - s*z, c*x - s*y, c*y + s*x, c*z + s*w])


def angle_error(quat, goal):
    return 2 * np.arccos(np.clip(abs(np.dot(quat, goal)), 0.0, 1.0))


def observation(q, dq, cube_pos, cube_quat, goal, target, limits):
    low, high = limits.T
    return np.concatenate((
        2 * (q - low) / (high - low) - 1,
        np.clip(dq / 10, -5, 5),
        2 * (target - low) / (high - low) - 1,
        cube_pos / 0.15,
        rotation_columns(cube_quat),
        rotation_columns(goal),
    )).astype(np.float32)


def position_target(action, previous, limits, center, scale, alpha, max_step):
    action = np.asarray(action, dtype=float)
    if action.shape != (ACTION_SIZE,) or not np.all(np.isfinite(action)):
        raise ValueError(f"Expected {ACTION_SIZE} finite action values")
    low, high = limits.T
    requested = np.clip(center + scale * np.clip(action, -1, 1), low, high)
    return np.clip(previous + np.clip(alpha * (requested - previous), -max_step, max_step), low, high)


def compute_reward(prev_error, error, travel, target_delta_norm, success, dropped, *, exp_fn=np.exp):
    """Shared dense + terminal reward avoiding the stall-without-rotating local optimum."""
    progress = 5.0 * (prev_error - error)
    linear_align = 1.0 - error / 1.6
    linear_align = linear_align.clamp_min(0.0) if hasattr(linear_align, "clamp_min") else max(0.0, linear_align)
    align = 0.15 * linear_align + 0.15 * exp_fn(-3.0 * error)
    return progress + align - 0.05 * travel - 0.01 * target_delta_norm + 60.0 * success - 5.0 * dropped
