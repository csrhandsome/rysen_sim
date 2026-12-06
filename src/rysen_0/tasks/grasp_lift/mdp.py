"""S1 reference command, S0 residual action, observations, rewards, and terminations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.events import _sample_se3_range, resolve_env_ids
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

from ...assets.apex_hand import APEX_FINGER_JOINTS, DEFAULT_WRIST_ORIGIN, WRIST_JOINTS
from ...sensors.tactile import active_tactile_pad_count


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply quaternions in (w, x, y, z) format."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Conjugate quaternion in (w, x, y, z) format."""
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)


def _relative_yaw_z(q_cur: torch.Tensor, q_init: torch.Tensor) -> torch.Tensor:
    """Extract world-Z delta yaw between current and nominal quaternions (w, x, y, z)."""
    q_rel = _quat_mul(q_cur, _quat_conj(q_init))
    w, x, y, z = q_rel.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _euler_xyz_to_mat(rx: torch.Tensor, ry: torch.Tensor, rz: torch.Tensor) -> torch.Tensor:
    """Intrinsic XYZ Euler angles Rx(rx) @ Ry(ry) @ Rz(rz) -> [..., 3, 3]."""
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    row0 = torch.stack((cy * cz, -cy * sz, sy), dim=-1)
    row1 = torch.stack((cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy), dim=-1)
    row2 = torch.stack((sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _transform_wrist_se2(
    wrist_nom: torch.Tensor,
    dxy: torch.Tensor,
    dyaw: torch.Tensor,
    wrist_origin: torch.Tensor,
) -> torch.Tensor:
    """Apply world SE(2) object shift (dxy, dyaw) around world origin to 6-DoF wrist targets."""
    p_nom = wrist_nom[:, :3] + wrist_origin.unsqueeze(0)
    ca = torch.cos(dyaw)
    sa = torch.sin(dyaw)
    px = ca * p_nom[:, 0] - sa * p_nom[:, 1] + dxy[:, 0]
    py = sa * p_nom[:, 0] + ca * p_nom[:, 1] + dxy[:, 1]
    pz = p_nom[:, 2]
    trans = torch.stack((px, py, pz), dim=-1) - wrist_origin.unsqueeze(0)

    r_nom = _euler_xyz_to_mat(wrist_nom[:, 3], wrist_nom[:, 4], wrist_nom[:, 5])
    zeros = torch.zeros_like(ca)
    ones = torch.ones_like(ca)
    rz = torch.stack(
        (
            torch.stack((ca, -sa, zeros), dim=-1),
            torch.stack((sa, ca, zeros), dim=-1),
            torch.stack((zeros, zeros, ones), dim=-1),
        ),
        dim=-2,
    )
    r_new = rz @ r_nom
    ry = torch.asin(r_new[:, 0, 2].clamp(-0.99999, 0.99999))
    rx = torch.atan2(-r_new[:, 1, 2], r_new[:, 2, 2])
    rz_out = torch.atan2(-r_new[:, 0, 1], r_new[:, 0, 0])
    return torch.cat((trans, torch.stack((rx, ry, rz_out), dim=-1)), dim=-1)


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

    # Optional Dexonomy + mjlab GPU verified grasp cache & SE(2) alignment.
    grasp_cache_path: str | None = None
    t_pregrasp: float = 0.7
    t_descend: float = 0.6
    t_squeeze: float = 0.6
    perception_xy_noise: float = 0.0
    perception_yaw_noise: float = 0.0
    wrist_origin: tuple[float, float, float] = DEFAULT_WRIST_ORIGIN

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
        self.wrist_origin_t = torch.tensor(cfg.wrist_origin, dtype=torch.float32, device=self.device)
        self.lift_delta_6_t = torch.tensor(
            (*cfg.lift_delta, 0.0, 0.0, 0.0), dtype=torch.float32, device=self.device
        )

        self.use_cache = cfg.grasp_cache_path is not None
        if self.use_cache:
            assert cfg.grasp_cache_path is not None
            cache = torch.load(
                Path(cfg.grasp_cache_path), map_location=self.device, weights_only=True
            )
            self.cache_pregrasp_wrist = cache["pregrasp_wrist"].to(self.device, dtype=torch.float32)
            self.cache_grasp_wrist = cache["grasp_wrist"].to(self.device, dtype=torch.float32)
            self.cache_pregrasp_fingers = cache["pregrasp_fingers"].to(
                self.device, dtype=torch.float32
            )
            self.cache_grasp_fingers = cache["grasp_fingers"].to(self.device, dtype=torch.float32)
            self.cache_squeeze_fingers = cache["squeeze_fingers"].to(
                self.device, dtype=torch.float32
            )
            self.env_pregrasp_wrist = torch.zeros(
                (self.num_envs, 6), dtype=torch.float32, device=self.device
            )
            self.env_grasp_wrist = torch.zeros_like(self.env_pregrasp_wrist)
            self.env_lift_wrist = torch.zeros_like(self.env_pregrasp_wrist)
            self.env_pregrasp_fingers = torch.zeros(
                (self.num_envs, len(f_ids)), dtype=torch.float32, device=self.device
            )
            self.env_grasp_fingers = torch.zeros_like(self.env_pregrasp_fingers)
            self.env_squeeze_fingers = torch.zeros_like(self.env_pregrasp_fingers)
            self.default_obj_xy = self.obj.data.default_root_state[0, :2].clone()
            self.default_obj_quat = self.obj.data.default_root_state[0, 3:7].clone()

        self.wrist_ref = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self.finger_ref = torch.zeros((self.num_envs, len(f_ids)), dtype=torch.float32, device=self.device)
        self.phase_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.s1_elapsed_s = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.obj_init_z = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.obj_init_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self.episode_success = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._needs_resample = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        self.metrics["object_lift_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["episode_success"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """16-dim finger reference + normalized phase progress [B, 17]."""
        phase_norm = (self.phase_id.to(torch.float32) / 4.0).unsqueeze(-1)
        return torch.cat((self.finger_ref, phase_norm), dim=-1)

    def _compute_schedule(self, t: torch.Tensor) -> None:
        c = self.cfg
        if self.use_cache:
            t1 = c.t_pregrasp
            t2 = t1 + c.t_descend
            t3 = t2 + c.t_close
            t4 = t3 + c.t_squeeze
            t5 = t4 + c.t_lift

            a0 = _smoothstep(t / t1).unsqueeze(-1)
            a1 = _smoothstep((t - t1) / c.t_descend).unsqueeze(-1)
            a2 = _smoothstep((t - t2) / c.t_close).unsqueeze(-1)
            a3 = _smoothstep((t - t3) / c.t_squeeze).unsqueeze(-1)
            a4 = _smoothstep((t - t4) / c.t_lift).unsqueeze(-1)

            w0 = a0 * self.env_pregrasp_wrist
            w1 = self.env_pregrasp_wrist + a1 * (self.env_grasp_wrist - self.env_pregrasp_wrist)
            w_lift = self.env_grasp_wrist + a4 * (self.env_lift_wrist - self.env_grasp_wrist)

            in0 = (t < t1).unsqueeze(-1)
            in1 = ((t >= t1) & (t < t2)).unsqueeze(-1)
            in_lift = (t >= t4).unsqueeze(-1)
            self.wrist_ref[:] = torch.where(
                in0, w0, torch.where(in1, w1, torch.where(in_lift, w_lift, self.env_grasp_wrist))
            )

            thumb_prog = (a2 / c.thumb_lead).clamp(0.0, 1.0)
            prog = torch.where(self.thumb_mask.unsqueeze(0), thumb_prog, a2)
            f_cls = self.env_pregrasp_fingers + prog * (
                self.env_grasp_fingers - self.env_pregrasp_fingers
            )
            f_sqz = self.env_grasp_fingers + a3 * (
                self.env_squeeze_fingers - self.env_grasp_fingers
            )
            in_pre = (t < t2).unsqueeze(-1)
            in_cls = ((t >= t2) & (t < t3)).unsqueeze(-1)
            self.finger_ref[:] = torch.where(
                in_pre,
                self.env_pregrasp_fingers,
                torch.where(in_cls, f_cls, f_sqz),
            )
            self.phase_id[:] = torch.where(
                t < t1,
                0,
                torch.where(
                    t < t3, 1, torch.where(t < t4, 2, torch.where(t < t5, 3, 4))
                ),
            )
            return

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
        # Defer pose read & SE(2) sampling to _update_command after sim.forward() refreshes xpos/xquat.
        self._needs_resample[env_ids] = True

    def _apply_pending_resamples(self) -> None:
        if not self._needs_resample.any():
            return
        env_ids = torch.where(self._needs_resample)[0]
        pos_w = self.obj.data.root_link_pos_w[env_ids]
        self.obj_init_z[env_ids] = pos_w[:, 2]
        self.obj_init_xy[env_ids] = pos_w[:, :2]
        if self.use_cache:
            k = self.cache_grasp_wrist.shape[0]
            cand_idx = torch.randint(0, k, (len(env_ids),), device=self.device)
            env_origins_xy = self._env.scene.env_origins[env_ids, :2]
            dxy = (pos_w[:, :2] - env_origins_xy) - self.default_obj_xy.unsqueeze(0)
            quat_w = self.obj.data.root_link_quat_w[env_ids]
            dyaw = _relative_yaw_z(quat_w, self.default_obj_quat.unsqueeze(0))
            if self.cfg.perception_xy_noise > 0.0:
                dxy = dxy + (torch.rand_like(dxy) * 2.0 - 1.0) * self.cfg.perception_xy_noise
            if self.cfg.perception_yaw_noise > 0.0:
                dyaw = dyaw + (torch.rand_like(dyaw) * 2.0 - 1.0) * self.cfg.perception_yaw_noise
            pw = _transform_wrist_se2(
                self.cache_pregrasp_wrist[cand_idx], dxy, dyaw, self.wrist_origin_t
            )
            gw = _transform_wrist_se2(
                self.cache_grasp_wrist[cand_idx], dxy, dyaw, self.wrist_origin_t
            )
            self.env_pregrasp_wrist[env_ids] = pw
            self.env_grasp_wrist[env_ids] = gw
            self.env_lift_wrist[env_ids] = gw + self.lift_delta_6_t.unsqueeze(0)
            self.env_pregrasp_fingers[env_ids] = self.cache_pregrasp_fingers[cand_idx]
            self.env_grasp_fingers[env_ids] = self.cache_grasp_fingers[cand_idx]
            self.env_squeeze_fingers[env_ids] = self.cache_squeeze_fingers[cand_idx]
        self._needs_resample[env_ids] = False

    def compute(
        self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> None:
        if env_ids is None:
            self.s1_elapsed_s += dt
        super().compute(dt, env_ids)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        del env_ids
        self._apply_pending_resamples()
        self._compute_schedule(self.s1_elapsed_s)

    def _update_metrics(self) -> None:
        lift_z = self.obj.data.root_link_pos_w[:, 2] - self.obj_init_z
        lifted = (lift_z >= self.cfg.lift_success_delta_z) & (self.phase_id >= 3)
        self.episode_success = torch.maximum(self.episode_success, lifted.to(torch.float32))
        self.metrics["object_lift_z"] = lift_z
        self.metrics["episode_success"] = self.episode_success


@dataclass(kw_only=True)
class S1ResidualHandActionCfg(ActionTermCfg):
    """Apply 16-DoF S0 finger action on top of S1 reference while S1 drives the 6-DoF wrist.

    ``action_mode="residual"`` adds scaled residuals to ``cmd.finger_ref``; ``"direct_ref"``
    is reserved for future Reference-conditioned Direct Action Policy extensions.
    """

    command_name: str = "s1_ref"
    action_mode: Literal["residual", "direct_ref"] = "residual"
    residual_scale: float = 0.35
    ema_alpha: float = 0.4

    def build(self, env: ManagerBasedRlEnv) -> S1ResidualHandAction:
        if self.action_mode != "residual":
            raise NotImplementedError(
                f"action_mode={self.action_mode!r} is reserved for future Reference-conditioned Direct Action Policy."
            )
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
        residual = self._ema_residual
        if cmd.use_cache:
            # Keep free-space pregrasp approach clean; activate S0 tactile adaptation from descend/close onward.
            residual = residual * (cmd.phase_id >= 1).to(residual.dtype).unsqueeze(-1)
        finger_target = (cmd.finger_ref + residual).clamp(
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


def residual_action_rate_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    diff = env.action_manager.action - env.action_manager.prev_action
    return torch.sum(diff * diff, dim=-1)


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


def sustained_lift_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "s1_ref",
    object_name: str = "object",
    target_lift_m: float = 0.08,
    max_lift_m: float = 0.16,
) -> torch.Tensor:
    """tactile-genesis style dense + sustained hold reward during lift and hold phases."""
    cmd = cast(S1GraspLiftCommand, env.command_manager.get_term(command_name))
    obj: Entity = env.scene[object_name]
    lift_z = (obj.data.root_link_pos_w[:, 2] - cmd.obj_init_z).clamp(0.0, max_lift_m)
    in_lift_or_hold = (cmd.phase_id >= 3).to(torch.float32)
    in_squeeze_or_later = (cmd.phase_id >= 2).to(torch.float32)
    prog = lift_z / max_lift_m
    sustained = (lift_z >= target_lift_m).to(torch.float32)
    return in_squeeze_or_later * prog + in_lift_or_hold * sustained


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


# --- Events ---


def reset_object_pose_world_yaw(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]] | None = None,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> None:
    """Reset tabletop object pose with world-Z yaw (so non-identity DGN init_rot stays upright)."""
    resolved_ids = resolve_env_ids(env, env_ids)
    asset: Entity = env.scene[asset_cfg.name]
    default_root_state = asset.data.default_root_state
    assert default_root_state is not None
    root_states = default_root_state[resolved_ids].clone()

    pose_samples = _sample_se3_range(pose_range, (len(resolved_ids), 6), env.device)
    positions = (
        root_states[:, 0:3] + pose_samples[:, 0:3] + env.scene.env_origins[resolved_ids]
    )
    half_yaw = 0.5 * pose_samples[:, 5]
    zeros = torch.zeros_like(half_yaw)
    world_yaw_quat = torch.stack(
        (torch.cos(half_yaw), zeros, zeros, torch.sin(half_yaw)), dim=-1
    )
    orientations = _quat_mul(world_yaw_quat, root_states[:, 3:7])

    vel_samples = _sample_se3_range(velocity_range, (len(resolved_ids), 6), env.device)
    velocities = root_states[:, 7:13] + vel_samples

    asset.write_root_link_pose_to_sim(
        torch.cat((positions, orientations), dim=-1), env_ids=resolved_ids
    )
    asset.write_root_link_velocity_to_sim(velocities, env_ids=resolved_ids)
