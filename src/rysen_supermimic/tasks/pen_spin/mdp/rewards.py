"""Rewards for Rysen APEX Pen Spin (matching analytic SuperMimic rewards)."""

from __future__ import annotations

import numpy as np
import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from ....common.contacts import five_finger_contact_binary
from .observations import (
    joint_position_error,
    link_pos_palm_local,
    object_axis_point_error,
    object_pose_palm_local,
)

_ROBOT = SceneEntityCfg("robot", body_names=("right_palm_link",))
_OBJECT = SceneEntityCfg("object")


def _gaussian(err: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-torch.square(err / sigma))


def object_position_tracking_reward(
    env,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    command_name: str = "motion",
    sigma: float = 0.05,
) -> torch.Tensor:
    cur = object_pose_palm_local(env, robot_cfg, object_cfg)
    tgt = env.command_manager.get_term(command_name).object_pose
    return _gaussian(torch.linalg.norm(cur[:, :3] - tgt[:, :3], dim=-1), sigma)


def object_axis_point_tracking_reward(
    env,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    command_name: str = "motion",
    sigma: float = 0.04,
) -> torch.Tensor:
    err = object_axis_point_error(env, robot_cfg, object_cfg, command_name).reshape(env.num_envs, -1, 3)
    return _gaussian(torch.linalg.norm(err, dim=-1).mean(dim=-1), sigma)


def link_position_tracking_reward(
    env,
    link_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg = _ROBOT,
    command_name: str = "motion",
    sigma: float = 0.025,
) -> torch.Tensor:
    cur = link_pos_palm_local(env, link_cfg=link_cfg, robot_cfg=robot_cfg)
    ref = env.command_manager.get_term(command_name).link_pos
    err = torch.linalg.norm(cur.reshape(env.num_envs, -1, 3) - ref, dim=-1)
    return _gaussian(err, sigma).mean(dim=-1)


def joint_position_tracking_reward(
    env,
    joint_cfg: SceneEntityCfg,
    command_name: str = "motion",
    sigma: float = 0.12,
) -> torch.Tensor:
    err = joint_position_error(env, joint_cfg, command_name)
    limits = env.scene[joint_cfg.name].data.joint_pos_limits[:, joint_cfg.joint_ids]
    span = (limits[..., 1] - limits[..., 0]).clamp_min(1e-6)
    return _gaussian(torch.abs(err) / span, sigma).mean(dim=-1)


def spin_progress_reward(
    env,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    command_name: str = "motion",
    max_pos_err: float = 0.045,
) -> torch.Tensor:
    """Reward pen angular velocity matching the reference spin axis when held in-hand."""
    motion = env.command_manager.get_term(command_name)
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    palm_pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids][:, 0]
    palm_quat = robot.data.body_link_quat_w[:, robot_cfg.body_ids][:, 0]

    cur_pos_p = quat_apply_inverse(palm_quat, obj.data.root_link_pos_w - palm_pos)
    pos_err = torch.linalg.norm(cur_pos_p - motion.object_pose[:, :3], dim=-1)
    in_grasp = torch.sigmoid((max_pos_err - pos_err) / 0.008)

    cur_w_p = quat_apply_inverse(palm_quat, obj.data.root_link_ang_vel_w)
    ref_w_p = motion.pen_angvel_palm
    ref_speed = torch.linalg.norm(ref_w_p, dim=-1).clamp_min(1e-4)
    ref_dir = ref_w_p / ref_speed.unsqueeze(-1)
    proj_speed = (cur_w_p * ref_dir).sum(dim=-1)
    # Gate by whether reference actually spins on this tick; reward matching angular rate without flinging.
    active = (ref_speed > 0.25).float()
    match = torch.exp(-torch.square((proj_speed - ref_speed) / 4.0))
    return in_grasp * (active * match + (1.0 - active) * torch.exp(-0.2 * proj_speed.square()))


def contact_tracking_reward(
    env,
    sensor_name: str = "pad_object_contact",
    command_name: str = "motion",
) -> torch.Tensor:
    """Encourage matching reference 5-finger contact pattern while ensuring at least 2-finger support."""
    cur_c = five_finger_contact_binary(env, sensor_name=sensor_name)
    ref_c = env.command_manager.get_term(command_name).contact_mask
    agreement = 1.0 - torch.abs(cur_c - ref_c).mean(dim=-1)
    multi_contact = (cur_c.sum(dim=-1) >= 2.0).float()
    return 0.6 * agreement + 0.4 * multi_contact


def action_rate_combined(env) -> torch.Tensor:
    a = env.action_manager.action
    p = env.action_manager.prev_action
    pp = env.action_manager.prev_prev_action
    return torch.sum((a - p).square() + (a - 2.0 * p + pp).square(), dim=-1)


class normalized_joint_torques_l2:
    """Sum squared actuator torque / max(|forcerange|) supporting asymmetric pull-only joints."""

    def __init__(self, cfg, env) -> None:
        asset_cfg = cfg.params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        self._ids = asset_cfg.actuator_ids
        global_ids = self._asset.indexing.ctrl_ids[self._ids].cpu().numpy()
        ranges = env.sim.mj_model.actuator_forcerange[global_ids]
        limits = np.maximum(np.abs(ranges[:, 0]), np.abs(ranges[:, 1]))
        self._limits = torch.tensor(limits.clip(min=1e-4), dtype=torch.float32, device=env.device)

    def __call__(self, env, asset_cfg) -> torch.Tensor:
        del env, asset_cfg
        torque = self._asset.data.actuator_force[:, self._ids]
        return torch.sum(torch.square(torque / self._limits), dim=-1)


class sustained_overcurrent(normalized_joint_torques_l2):
    """Leaky-integrator penalty for joints stalled near their effort limit."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self._global_ids = self._asset.indexing.ctrl_ids[self._ids]
        self._charge = torch.zeros(env.num_envs, self._limits.numel(), device=env.device)

    def reset(self, env_ids=None) -> None:
        self._charge[env_ids if env_ids is not None else slice(None)] = 0.0

    def __call__(self, env, asset_cfg, charge_s: float = 1.0, leak_s: float = 2.0, threshold: float = 0.8) -> torch.Tensor:
        del asset_cfg
        fr = env.sim.model.actuator_forcerange[:, self._global_ids, :]
        limits = torch.maximum(fr[..., 0].abs(), fr[..., 1].abs()).clamp_min(1e-4)
        load = (self._asset.data.actuator_force[:, self._ids].abs() / limits).clamp(max=1.0)
        self._charge += env.step_dt * (load / charge_s - self._charge / leak_s)
        self._charge.clamp_(0.0, 1.0)
        return torch.sum((self._charge - threshold).clamp(min=0.0), dim=-1) / (1.0 - threshold)


class finger_self_collision_penalty(ManagerTermBase):
    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        self._sensor = env.scene[cfg.params.get("sensor_name", "finger_collision")]

    def __call__(self, env, sensor_name: str = "finger_collision") -> torch.Tensor:
        del env, sensor_name
        return (self._sensor.data.found > 0).float().sum(dim=-1)
