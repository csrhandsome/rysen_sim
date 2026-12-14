"""Shared observation helpers for Rysen APEX in-hand manipulation tasks."""

from __future__ import annotations

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .rotations import mat_to_rot6d, mm, mv, quat_apply_inverse, quat_to_mat


def active_joint_pos_norm(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Normalized active joint positions in [-1, 1]."""
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    limits = robot.data.joint_pos_limits[:, asset_cfg.joint_ids]
    low, high = limits[..., 0], limits[..., 1]
    span = (high - low).clamp_min(1e-6)
    return 2.0 * (q - low) / span - 1.0


def active_joint_pos_rel(env, asset_cfg: SceneEntityCfg, biased: bool = False) -> torch.Tensor:
    """Active joint positions relative to default_joint_pos, optionally with encoder bias."""
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    if biased and hasattr(robot.data, "encoder_bias"):
        q = q + robot.data.encoder_bias[:, asset_cfg.joint_ids]
    return q - robot.data.default_joint_pos[:, asset_cfg.joint_ids]


def active_joint_vel_scaled(env, asset_cfg: SceneEntityCfg, scale: float = 0.25) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.joint_vel[:, asset_cfg.joint_ids] * scale


def all_joint_pos_rel(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]


def palm_frame_pose(env, robot_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene[robot_cfg.name]
    if robot_cfg.body_ids is None or isinstance(robot_cfg.body_ids, slice):
        return robot.data.root_link_pos_w, robot.data.root_link_quat_w
    pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids]
    quat = robot.data.body_link_quat_w[:, robot_cfg.body_ids]
    return pos[:, 0], quat[:, 0]


def object_pose_palm_local(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("right_palm_link",)),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (pos_palm [B,3], quat_palm [B,4]) of the manipulated object."""
    palm_pos, palm_quat = palm_frame_pose(env, robot_cfg)
    obj = env.scene[object_cfg.name]
    pos_w = obj.data.root_link_pos_w
    quat_w = obj.data.root_link_quat_w
    pos_p = quat_apply_inverse(palm_quat, pos_w - palm_pos)
    r_p = mm(quat_to_mat(palm_quat).transpose(-1, -2), quat_to_mat(quat_w))
    return pos_p, r_p


def object_pos_palm_local(env, robot_cfg: SceneEntityCfg, object_cfg: SceneEntityCfg) -> torch.Tensor:
    pos_p, _ = object_pose_palm_local(env, robot_cfg, object_cfg)
    return pos_p


def object_rot6d_palm_local(env, robot_cfg: SceneEntityCfg, object_cfg: SceneEntityCfg) -> torch.Tensor:
    _, r_p = object_pose_palm_local(env, robot_cfg, object_cfg)
    return mat_to_rot6d(r_p)


def object_vel_palm_local(env, robot_cfg: SceneEntityCfg, object_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return [linvel_palm(3), angvel_palm(3)] of the manipulated object."""
    _, palm_quat = palm_frame_pose(env, robot_cfg)
    obj = env.scene[object_cfg.name]
    lin_p = quat_apply_inverse(palm_quat, obj.data.root_link_lin_vel_w)
    ang_p = quat_apply_inverse(palm_quat, obj.data.root_link_ang_vel_w)
    return torch.cat((lin_p, ang_p), dim=-1)


def link_positions_palm_local(env, link_cfg: SceneEntityCfg, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    """Flattened [B, N*3] positions of selected hand links in palm frame."""
    palm_pos, palm_quat = palm_frame_pose(env, robot_cfg)
    robot = env.scene[link_cfg.name]
    pos_w = robot.data.body_link_pos_w[:, link_cfg.body_ids]
    rel = pos_w - palm_pos.unsqueeze(1)
    palm_rot_T = quat_to_mat(palm_quat).transpose(-1, -2)
    local = mv(palm_rot_T.unsqueeze(1), rel)
    return local.reshape(env.num_envs, -1)


def dr_summary_privileged(
    env,
    robot_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return 6-dim privileged DR summary [friction, obj_mass, kp, kd, damping, obj_size]."""
    model = env.sim.model
    n = env.num_envs
    device = env.device

    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]

    def _ratio(field: str, ids: torch.Tensor, idx_last: int | None = None) -> torch.Tensor:
        cur = getattr(model, field)
        default = env.sim.get_default_field(field)
        if idx_last is not None:
            c = cur[:, ids, idx_last] if cur.ndim == 3 else cur[ids, idx_last].unsqueeze(0)
            d = default[ids, idx_last].unsqueeze(0)
        else:
            c = cur[:, ids] if cur.ndim == 2 else cur[ids].unsqueeze(0)
            d = default[ids].unsqueeze(0)
        return (c / d.clamp_min(1e-8)).mean(dim=-1).expand(n).float()

    r_gids = robot.indexing.geom_ids[robot_cfg.geom_ids].long() if robot_cfg.geom_ids else robot.indexing.geom_ids.long()
    o_bids = obj.indexing.body_ids[object_cfg.body_ids].long() if object_cfg.body_ids else obj.indexing.body_ids.long()
    o_gids = obj.indexing.geom_ids[object_cfg.geom_ids].long() if object_cfg.geom_ids else obj.indexing.geom_ids.long()
    a_ids = robot.indexing.ctrl_ids.long()
    j_ids = robot.indexing.joint_ids.long()

    friction_ratio = _ratio("geom_friction", r_gids, 0)
    mass_ratio = _ratio("body_mass", o_bids)
    kp_ratio = _ratio("actuator_gainprm", a_ids, 0)
    kd_cur = model.actuator_biasprm[:, a_ids, 2] if model.actuator_biasprm.ndim == 3 else model.actuator_biasprm[a_ids, 2].unsqueeze(0)
    kd_def = env.sim.get_default_field("actuator_biasprm")[a_ids, 2].unsqueeze(0)
    kd_ratio = (kd_cur / kd_def.clamp(max=-1e-8)).mean(dim=-1).expand(n).float()
    damping_cur = model.dof_damping[:, j_ids] if model.dof_damping.ndim == 2 else model.dof_damping[j_ids].unsqueeze(0)
    damping_def = env.sim.get_default_field("dof_damping")[j_ids].unsqueeze(0)
    damping_ratio = torch.where(
        damping_def.abs() > 1e-8,
        damping_cur / damping_def.clamp_min(1e-8),
        torch.ones_like(damping_cur),
    ).mean(dim=-1).expand(n).float()
    size_ratio = _ratio("geom_size", o_gids, 0)
    return torch.stack((friction_ratio, mass_ratio, kp_ratio, kd_ratio, damping_ratio, size_ratio), dim=-1)
