"""Observations and camera noise model for Rysen APEX Pen Spin."""

from __future__ import annotations

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.buffers import CircularBuffer
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_from_angle_axis,
    quat_inv,
    quat_mul,
    quat_unique,
    subtract_frame_transforms,
)

from ....common.observations import active_joint_pos_rel, active_joint_vel_scaled, object_vel_palm_local

PEN_SHAFT_AXIS = 0
_ROBOT = SceneEntityCfg("robot", body_names=("right_palm_link",))
_OBJECT = SceneEntityCfg("object")


def _reference_frame_pose(entity, entity_cfg: SceneEntityCfg):
    if entity_cfg.body_names is None:
        return entity.data.root_link_pos_w, entity.data.root_link_quat_w
    pos = entity.data.body_link_pos_w[:, entity_cfg.body_ids]
    quat = entity.data.body_link_quat_w[:, entity_cfg.body_ids]
    return pos[:, 0], quat[:, 0]


def object_pose_palm_local(env, robot_cfg: SceneEntityCfg = _ROBOT, object_cfg: SceneEntityCfg = _OBJECT) -> torch.Tensor:
    robot, obj = env.scene[robot_cfg.name], env.scene[object_cfg.name]
    palm_pos, palm_quat = _reference_frame_pose(robot, robot_cfg)
    pos, quat = subtract_frame_transforms(palm_pos, palm_quat, obj.data.root_link_pos_w, obj.data.root_link_quat_w)
    return torch.cat((pos, quat), dim=-1)


def make_axis_points(radius_m: float = 0.10, *, device=None, dtype=None) -> torch.Tensor:
    return torch.tensor([[radius_m, 0.0, 0.0], [-radius_m, 0.0, 0.0]], device=device, dtype=dtype)


def object_pose_to_points_palm_local(object_pose: torch.Tensor, object_points: torch.Tensor) -> torch.Tensor:
    pos = object_pose[..., :3]
    quat = object_pose[..., 3:7]
    batch_shape = object_pose.shape[:-1]
    num_points = object_points.shape[0]
    exp_q = quat.unsqueeze(-2).expand(*batch_shape, num_points, 4)
    exp_p = object_points.expand(*batch_shape, num_points, 3)
    rotated = quat_apply(exp_q.reshape(-1, 4), exp_p.reshape(-1, 3)).reshape(*batch_shape, num_points, 3)
    return pos.unsqueeze(-2) + rotated


def bounded_object_pose_to_points_palm_local(
    object_pose: torch.Tensor,
    object_points: torch.Tensor,
    *,
    position_tanh_scale_m: float = 0.15,
) -> torch.Tensor:
    pts = object_pose_to_points_palm_local(object_pose, object_points)
    return position_tanh_scale_m * torch.tanh(pts / position_tanh_scale_m)


def _axis_points(env, pose: torch.Tensor, command_name: str, *, bounded: bool = False) -> torch.Tensor:
    motion = env.command_manager.get_term(command_name)
    pts = motion.axis_points.to(device=pose.device, dtype=pose.dtype)
    if bounded:
        return bounded_object_pose_to_points_palm_local(
            pose, pts, position_tanh_scale_m=motion.cfg.object_position_tanh_scale_m
        ).reshape(env.num_envs, -1)
    return object_pose_to_points_palm_local(pose, pts).reshape(env.num_envs, -1)


def object_axis_points_palm_local(env, robot_cfg=_ROBOT, object_cfg=_OBJECT, command_name: str = "motion") -> torch.Tensor:
    return _axis_points(env, object_pose_palm_local(env, robot_cfg, object_cfg), command_name, bounded=False)


def object_axis_points_palm_local_bounded(env, robot_cfg=_ROBOT, object_cfg=_OBJECT, command_name: str = "motion") -> torch.Tensor:
    return _axis_points(env, object_pose_palm_local(env, robot_cfg, object_cfg), command_name, bounded=True)


def world_points_to_palm_local(points: torch.Tensor, *, palm_pos: torch.Tensor, palm_quat: torch.Tensor) -> torch.Tensor:
    inv = quat_inv(palm_quat).unsqueeze(1).expand(*points.shape[:-1], 4)
    return quat_apply(inv, points - palm_pos.unsqueeze(1))


def link_pos_palm_local(env, link_cfg: SceneEntityCfg, robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    robot, wrist = env.scene[link_cfg.name], env.scene[robot_cfg.name]
    palm_pos, palm_quat = _reference_frame_pose(wrist, robot_cfg)
    local = world_points_to_palm_local(
        robot.data.body_link_pos_w[:, link_cfg.body_ids], palm_pos=palm_pos, palm_quat=palm_quat
    )
    return local.reshape(env.num_envs, -1)


def joint_position_error(env, joint_cfg: SceneEntityCfg, command_name: str = "motion") -> torch.Tensor:
    motion = env.command_manager.get_term(command_name)
    return env.scene[joint_cfg.name].data.joint_pos[:, joint_cfg.joint_ids] - motion.joint_pos


def object_position_error(env, robot_cfg=_ROBOT, object_cfg=_OBJECT, command_name: str = "motion") -> torch.Tensor:
    ref = env.command_manager.get_term(command_name).object_pose
    return object_pose_palm_local(env, robot_cfg, object_cfg)[:, :3] - ref[:, :3]


def object_shaft_direction_error(env, robot_cfg=_ROBOT, object_cfg=_OBJECT, command_name: str = "motion") -> torch.Tensor:
    ref = env.command_manager.get_term(command_name).object_pose
    cur = object_pose_palm_local(env, robot_cfg, object_cfg)
    axis = torch.zeros_like(cur[:, :3])
    axis[:, PEN_SHAFT_AXIS] = 1.0
    cos = torch.sum(quat_apply(cur[:, 3:], axis) * quat_apply(ref[:, 3:], axis), dim=-1)
    return torch.acos(cos.clamp(-1.0, 1.0)).unsqueeze(-1)


def object_axis_point_error(env, robot_cfg=_ROBOT, object_cfg=_OBJECT, command_name: str = "motion") -> torch.Tensor:
    cur = object_axis_points_palm_local(env, robot_cfg, object_cfg, command_name)
    motion = env.command_manager.get_term(command_name)
    return cur - motion.object_axis_points


def link_position_error(env, link_cfg: SceneEntityCfg, robot_cfg: SceneEntityCfg = _ROBOT, command_name: str = "motion") -> torch.Tensor:
    cur = link_pos_palm_local(env, link_cfg, robot_cfg)
    motion = env.command_manager.get_term(command_name)
    return cur - motion.link_pos.reshape(env.num_envs, -1)


class ObjectPoseCameraModel(ManagerTermBase):
    """Bounded palm-local pen axis points with calibration bias, jitter, 1-tick lag, and dropout."""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        p = cfg.params
        self.robot_cfg = p["robot_cfg"]
        self.object_cfg = p["object_cfg"]
        self.command_name = p["command_name"]
        self.bias_position = tuple(float(v) for v in p["bias_position_m"])
        self.bias_orientation = tuple(float(v) for v in p["bias_orientation_rad"])
        self.noise_position = tuple(float(v) for v in p["noise_position_m"])
        self.noise_orientation = tuple(float(v) for v in p["noise_orientation_rad"])
        self.lag_min, self.lag_max = (int(v) for v in p["lag_ticks"])
        self.dropout_enter_prob = float(p["dropout_enter_prob"])
        self.dropout_continue_prob = float(p["dropout_continue_prob"])
        self.dropout_max_ticks = int(p["dropout_max_ticks"])

        n, device = env.num_envs, env.device
        self._history = CircularBuffer(max_len=self.lag_max + self.dropout_max_ticks + 1, batch_size=n, device=device)
        self._bias_pos = torch.zeros(n, 3, device=device)
        self._bias_quat = torch.zeros(n, 4, device=device)
        self._bias_quat[:, 0] = 1.0
        self._age = torch.zeros(n, dtype=torch.long, device=device)
        self._holding = torch.zeros(n, dtype=torch.bool, device=device)
        self._hold_ticks = torch.zeros(n, dtype=torch.long, device=device)
        self._reset_ids: torch.Tensor | None = None
        self._resample_bias(slice(None))

    def _resample_bias(self, ids) -> None:
        pos = self._bias_pos[ids]
        if self.bias_position != (0.0, 0.0):
            pos.uniform_(*self.bias_position)
        else:
            pos.zero_()
        self._bias_pos[ids] = pos
        quat = self._bias_quat[ids]
        if self.bias_orientation != (0.0, 0.0):
            ang = torch.empty(len(quat), device=quat.device).uniform_(*self.bias_orientation)
            axis = torch.randn(len(quat), 3, device=quat.device)
            axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            quat = quat_unique(quat_from_angle_axis(ang, axis))
        else:
            quat = torch.zeros_like(quat)
            quat[:, 0] = 1.0
        self._bias_quat[ids] = quat

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        batch_ids = None if isinstance(ids, slice) else ids
        self._history.reset(batch_ids=batch_ids)
        self._age[ids] = 0
        self._holding[ids] = False
        self._hold_ticks[ids] = 0
        self._resample_bias(ids)
        self._reset_ids = (
            batch_ids
            if batch_ids is not None and len(batch_ids) < self.num_envs and not self._env.cfg.auto_reset
            else None
        )
        return {}

    def __call__(self, env, **kwargs) -> torch.Tensor:
        del kwargs
        pose = object_pose_palm_local(env, self.robot_cfg, self.object_cfg).clone()
        pose[:, :3] += self._bias_pos
        pose[:, 3:] = quat_mul(self._bias_quat, pose[:, 3:])
        if self.noise_position != (0.0, 0.0):
            pose[:, :3] += torch.empty_like(pose[:, :3]).uniform_(*self.noise_position)
        if self.noise_orientation != (0.0, 0.0):
            ang = torch.empty(len(pose), device=pose.device).uniform_(*self.noise_orientation)
            axis = torch.randn_like(pose[:, :3])
            axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            pose[:, 3:] = quat_mul(quat_from_angle_axis(ang, axis), pose[:, 3:])
        pose[:, 3:] = quat_unique(pose[:, 3:])

        reset_ids = self._reset_ids
        self._reset_ids = None
        if reset_ids is not None and self._history.is_initialized:
            self._history.backfill(pose, reset_ids)
            return _axis_points(env, self._history[self._age], self.command_name, bounded=True)
        self._history.append(pose)

        if self.dropout_enter_prob > 0.0:
            roll = torch.rand(env.num_envs, device=pose.device)
            capped = self._hold_ticks >= self.dropout_max_ticks
            holding = torch.where(
                self._holding,
                (roll < self.dropout_continue_prob) & ~capped,
                roll < self.dropout_enter_prob,
            )
            self._hold_ticks = torch.where(holding, self._hold_ticks + 1, torch.zeros_like(self._hold_ticks))
            self._holding = holding
        else:
            holding = torch.zeros(env.num_envs, dtype=torch.bool, device=pose.device)

        aged = self._age + 1
        fresh = (
            torch.randint(self.lag_min, self.lag_max + 1, (env.num_envs,), dtype=torch.long, device=pose.device)
            if self.lag_max > 0
            else torch.zeros(env.num_envs, dtype=torch.long, device=pose.device)
        )
        age = torch.where(holding, aged, torch.minimum(fresh, aged))
        self._age = torch.minimum(age, self._history.current_length - 1).clamp_min(0)
        return _axis_points(env, self._history[self._age], self.command_name, bounded=True)
