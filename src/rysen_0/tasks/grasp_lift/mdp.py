"""S1 reference command, S0 residual action, observations, rewards, and terminations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

from ...assets.apex_hand import APEX_FINGER_JOINTS, WRIST_JOINTS
from ...sensors.tactile import active_tactile_pad_count


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass(kw_only=True)
class S1GraspLiftCommandCfg(CommandTermCfg):
    """Scripted System-1 trajectory generator for approach -> close -> adjust -> lift -> hold."""

    robot_name: str = "robot"
    object_name: str = "object"
    resampling_time_range: tuple[float, float] = (1e9, 1e9)

    # Relative to DEFAULT_WRIST_ORIGIN = (0.22, -0.12, 0.16)
    park_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    contact_pos: tuple[float, float, float] = (-0.149, 0.0, -0.04)
    lift_delta: tuple[float, float, float] = (0.0, 0.08, 0.15)

    thumb_open_rad: float = math.radians(90.0)
    close_fraction: float = 0.65
    thumb_lead: float = 0.75

    t_approach: float = 1.0
    t_close: float = 1.2
    t_adjust: float = 0.8
    t_lift: float = 1.8

    lift_success_delta_z: float = 0.08

    def build(self, env: ManagerBasedRlEnv) -> S1GraspLiftCommand:
        return S1GraspLiftCommand(self, env)


class S1GraspLiftCommand(CommandTerm):
    """Generates time-indexed S1 wrist and 16-DoF finger reference trajectories."""

    cfg: S1GraspLiftCommandCfg

    def __init__(self, cfg: S1GraspLiftCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.robot_name]
        self.obj: Entity = env.scene[cfg.object_name]

        f_ids, f_names = self.robot.find_joints(APEX_FINGER_JOINTS, preserve_order=True)
        w_ids, _ = self.robot.find_joints(WRIST_JOINTS, preserve_order=True)
        self.finger_joint_ids = torch.tensor(f_ids, dtype=torch.long, device=self.device)
        self.wrist_joint_ids = torch.tensor(w_ids, dtype=torch.long, device=self.device)

        limits = self.robot.data.soft_joint_pos_limits[0, self.finger_joint_ids]
        low = limits[:, 0]
        high = limits[:, 1]

        # Open pose: thumb_j0 swung out to 90 deg, other joints at 0 (clamped).
        open_pose = torch.zeros_like(low)
        thumb_j0_idx = f_names.index("right_thumb_j0")
        open_pose[thumb_j0_idx] = cfg.thumb_open_rad
        self.open_pose = open_pose.clamp(low, high)

        # Close pose: j0 stays put (and thumb_j2 stays put), others curl to close_fraction.
        close_pose = self.open_pose.clone()
        self.thumb_mask = torch.tensor(
            ["thumb" in name for name in f_names], dtype=torch.bool, device=self.device
        )
        for idx, name in enumerate(f_names):
            if name.endswith("_j0") or ("thumb" in name and name.endswith("_j2")):
                continue
            close_pose[idx] = low[idx] + cfg.close_fraction * (high[idx] - low[idx])
        self.close_pose = close_pose

        self.park_pos_t = torch.tensor(cfg.park_pos, dtype=torch.float32, device=self.device)
        self.contact_pos_t = torch.tensor(cfg.contact_pos, dtype=torch.float32, device=self.device)
        self.lift_pos_t = self.contact_pos_t + torch.tensor(
            cfg.lift_delta, dtype=torch.float32, device=self.device
        )

        self.wrist_ref = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self.finger_ref = torch.zeros((self.num_envs, len(f_ids)), dtype=torch.float32, device=self.device)
        self.phase_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.s1_elapsed_s = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.obj_init_z = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.obj_init_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self.episode_success = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self.metrics["object_lift_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["episode_success"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """16-dim finger reference + normalized phase progress [B, 17]."""
        phase_norm = (self.phase_id.to(torch.float32) / 4.0).unsqueeze(-1)
        return torch.cat((self.finger_ref, phase_norm), dim=-1)

    def _compute_schedule(self, t: torch.Tensor) -> None:
        c = self.cfg
        t1 = c.t_approach
        t2 = t1 + c.t_close
        t3 = t2 + c.t_adjust
        t4 = t3 + c.t_lift

        # Approach: park -> contact, keep open_pose.
        a_app = _smoothstep(t / t1).unsqueeze(-1)
        pos_app = self.park_pos_t + a_app * (self.contact_pos_t - self.park_pos_t)

        # Close: stay at contact, open_pose -> close_pose with thumb lead.
        a_cls = _smoothstep((t - t1) / c.t_close).unsqueeze(-1)
        thumb_prog = (a_cls / c.thumb_lead).clamp(0.0, 1.0)
        prog = torch.where(self.thumb_mask.unsqueeze(0), thumb_prog, a_cls)
        finger_cls = self.open_pose + prog * (self.close_pose - self.open_pose)

        # Lift + transfer: contact -> lift_pos, keep close_pose.
        a_lift = _smoothstep((t - t3) / c.t_lift).unsqueeze(-1)
        pos_lift = self.contact_pos_t + a_lift * (self.lift_pos_t - self.contact_pos_t)

        in_app = (t < t1).unsqueeze(-1)
        in_cls = ((t >= t1) & (t < t2)).unsqueeze(-1)
        in_adj = ((t >= t2) & (t < t3)).unsqueeze(-1)
        in_lift = (t >= t3).unsqueeze(-1)

        wrist_xyz = torch.where(
            in_app,
            pos_app,
            torch.where(in_lift, pos_lift, self.contact_pos_t.unsqueeze(0).expand(self.num_envs, -1)),
        )
        self.wrist_ref[:, :3] = wrist_xyz
        self.wrist_ref[:, 3:] = 0.0

        self.finger_ref[:] = torch.where(in_app, self.open_pose.unsqueeze(0), finger_cls)
        self.phase_id[:] = torch.where(
            t < t1, 0, torch.where(t < t2, 1, torch.where(t < t3, 2, torch.where(t < t4, 3, 4)))
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.s1_elapsed_s[env_ids] = 0.0
        self.episode_success[env_ids] = 0.0
        pos_w = self.obj.data.root_link_pos_w[env_ids]
        self.obj_init_z[env_ids] = pos_w[:, 2]
        self.obj_init_xy[env_ids] = pos_w[:, :2]
        self._update_command(env_ids)

    def compute(
        self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> None:
        if env_ids is None:
            self.s1_elapsed_s += dt
        super().compute(dt, env_ids)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        del env_ids
        self._compute_schedule(self.s1_elapsed_s)

    def _update_metrics(self) -> None:
        lift_z = self.obj.data.root_link_pos_w[:, 2] - self.obj_init_z
        lifted = (lift_z >= self.cfg.lift_success_delta_z) & (self.phase_id >= 3)
        self.episode_success = torch.maximum(self.episode_success, lifted.to(torch.float32))
        self.metrics["object_lift_z"] = lift_z
        self.metrics["episode_success"] = self.episode_success


@dataclass(kw_only=True)
class S1ResidualHandActionCfg(ActionTermCfg):
    """Apply 16-DoF S0 finger residual on top of S1 reference while S1 drives the 6-DoF wrist."""

    command_name: str = "s1_ref"
    residual_scale: float = 0.35
    ema_alpha: float = 0.4

    def build(self, env: ManagerBasedRlEnv) -> S1ResidualHandAction:
        return S1ResidualHandAction(self, env)


class S1ResidualHandAction(ActionTerm):
    """RL outputs 16 finger residuals; S1 command supplies wrist + finger reference."""

    cfg: S1ResidualHandActionCfg

    def __init__(self, cfg: S1ResidualHandActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        f_ids, _ = self._entity.find_joints(APEX_FINGER_JOINTS, preserve_order=True)
        w_ids, _ = self._entity.find_joints(WRIST_JOINTS, preserve_order=True)
        self._finger_ids = torch.tensor(f_ids, dtype=torch.long, device=self.device)
        self._wrist_ids = torch.tensor(w_ids, dtype=torch.long, device=self.device)
        self._all_ids = torch.cat((self._wrist_ids, self._finger_ids), dim=0)

        limits = self._entity.data.soft_joint_pos_limits[0, self._finger_ids]
        self._finger_low = limits[:, 0]
        self._finger_high = limits[:, 1]

        self._raw_actions = torch.zeros((self.num_envs, len(f_ids)), device=self.device)
        self._ema_residual = torch.zeros_like(self._raw_actions)

    @property
    def action_dim(self) -> int:
        return len(APEX_FINGER_JOINTS)

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._ema_residual[env_ids] = 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        requested = self.cfg.residual_scale * actions.clamp(-1.0, 1.0)
        alpha = self.cfg.ema_alpha
        self._ema_residual[:] = alpha * requested + (1.0 - alpha) * self._ema_residual

    def apply_actions(self) -> None:
        cmd = cast(S1GraspLiftCommand, self._env.command_manager.get_term(self.cfg.command_name))
        finger_target = (cmd.finger_ref + self._ema_residual).clamp(
            self._finger_low, self._finger_high
        )
        combined = torch.cat((cmd.wrist_ref, finger_target), dim=-1)
        self._entity.set_joint_position_target(combined, joint_ids=self._all_ids)


# --- Observations ---


def finger_pos(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.joint_pos[:, asset_cfg.joint_ids]


def finger_vel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.joint_vel[:, asset_cfg.joint_ids]


def finger_tracking_error(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    cmd = cast(S1GraspLiftCommand, env.command_manager.get_term(command_name))
    return robot.data.joint_pos[:, asset_cfg.joint_ids] - cmd.finger_ref


def object_rel_palm(
    env: ManagerBasedRlEnv,
    object_name: str = "object",
    robot_name: str = "robot",
) -> torch.Tensor:
    robot: Entity = env.scene[robot_name]
    obj: Entity = env.scene[object_name]
    palm_id = robot.find_bodies("right_palm_link")[0][0]
    palm_pos = robot.data.body_link_pos_w[:, palm_id]
    return obj.data.root_link_pos_w - palm_pos


def object_velocity(env: ManagerBasedRlEnv, object_name: str = "object") -> torch.Tensor:
    obj: Entity = env.scene[object_name]
    return torch.cat((obj.data.root_link_lin_vel_w, obj.data.root_link_ang_vel_w), dim=-1)


# --- Rewards ---


def object_lift_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "s1_ref",
    object_name: str = "object",
    max_lift_m: float = 0.18,
) -> torch.Tensor:
    """Dense reward for lifting object height above its initial resting height."""
    cmd = cast(S1GraspLiftCommand, env.command_manager.get_term(command_name))
    obj: Entity = env.scene[object_name]
    lift_z = (obj.data.root_link_pos_w[:, 2] - cmd.obj_init_z).clamp(0.0, max_lift_m)
    active = (cmd.phase_id >= 2).to(torch.float32)
    return (lift_z / max_lift_m) * (0.2 + 0.8 * active)


def tactile_contact_coverage_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "s1_ref",
    sensor_name: str = "tactile_619",
    threshold_n: float = 0.05,
) -> torch.Tensor:
    """Reward multi-pad tactile contact during close, adjust, lift, and hold."""
    cmd = cast(S1GraspLiftCommand, env.command_manager.get_term(command_name))
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    active = (cmd.phase_id >= 1).to(torch.float32)
    pads = active_tactile_pad_count(env, sensor_name=sensor_name, threshold_n=threshold_n)
    return (pads / 8.0).clamp(0.0, 1.0) * active


def object_hold_near_palm_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "s1_ref",
    object_name: str = "object",
    robot_name: str = "robot",
    std: float = 0.10,
) -> torch.Tensor:
    """Reward keeping the object close to the palm during lift and transfer."""
    cmd = cast(S1GraspLiftCommand, env.command_manager.get_term(command_name))
    rel = object_rel_palm(env, object_name=object_name, robot_name=robot_name)
    dist2 = torch.sum(rel * rel, dim=-1)
    active = (cmd.phase_id >= 2).to(torch.float32)
    return torch.exp(-dist2 / (std**2)) * active


def finger_reference_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    err = finger_tracking_error(env, command_name=command_name, asset_cfg=asset_cfg)
    return torch.sum(err * err, dim=-1)


def residual_action_l2_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    act = env.action_manager.action
    return torch.sum(act * act, dim=-1)


def lift_success_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "s1_ref",
    object_name: str = "object",
) -> torch.Tensor:
    cmd = cast(S1GraspLiftCommand, env.command_manager.get_term(command_name))
    obj: Entity = env.scene[object_name]
    lift_z = obj.data.root_link_pos_w[:, 2] - cmd.obj_init_z
    in_lift = (cmd.phase_id >= 3) & (lift_z >= cmd.cfg.lift_success_delta_z)
    return in_lift.to(torch.float32)


# --- Terminations ---


def object_dropped(
    env: ManagerBasedRlEnv,
    command_name: str = "s1_ref",
    object_name: str = "object",
    min_z: float = -0.05,
    max_xy_drift: float = 0.35,
) -> torch.Tensor:
    """Terminate if object falls off the table or flies far from initial position."""
    cmd = cast(S1GraspLiftCommand, env.command_manager.get_term(command_name))
    obj: Entity = env.scene[object_name]
    pos = obj.data.root_link_pos_w
    xy_drift = torch.linalg.vector_norm(pos[:, :2] - cmd.obj_init_xy, dim=-1)
    return (pos[:, 2] < min_z) | (xy_drift > max_xy_drift)
