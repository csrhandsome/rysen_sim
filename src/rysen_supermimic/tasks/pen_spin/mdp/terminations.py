"""Termination predicates for Rysen APEX Pen Spin."""

from __future__ import annotations

import math

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.nan_guard import NanGuard

from .observations import object_position_error, object_shaft_direction_error

_ROBOT = SceneEntityCfg("robot", body_names=("right_palm_link",))
_OBJECT = SceneEntityCfg("object")


def object_position_error_exceeded(
    env,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    command_name: str = "motion",
    threshold: float = 0.06,
) -> torch.Tensor:
    err = object_position_error(env, robot_cfg, object_cfg, command_name)
    return torch.linalg.norm(err, dim=-1) > threshold


def object_shaft_direction_error_exceeded(
    env,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    command_name: str = "motion",
    threshold_deg: float = 65.0,
) -> torch.Tensor:
    err = object_shaft_direction_error(env, robot_cfg, object_cfg, command_name)
    return err.squeeze(-1) >= math.radians(threshold_deg)


def numerical_instability(
    env,
    object_cfg: SceneEntityCfg = _OBJECT,
    max_pos: float = 2.5,
    max_vel: float = 80.0,
) -> torch.Tensor:
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    local_pos = obj.data.root_link_pos_w - env.scene.env_origins
    return (
        NanGuard.detect_nans(env.sim.data)
        | (local_pos.abs() > max_pos).any(-1)
        | (obj.data.root_link_lin_vel_w.abs() > max_vel).any(-1)
        | (robot.data.joint_vel.abs() > max_vel).any(-1)
    )


def reference_end(env, command_name: str = "motion") -> torch.Tensor:
    motion = env.command_manager.get_term(command_name)
    return motion.time_steps + 1 >= motion.trajectory_lengths
