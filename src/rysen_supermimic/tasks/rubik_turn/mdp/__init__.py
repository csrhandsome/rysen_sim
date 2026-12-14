"""MDP terms for Rysen APEX Single-Axis Rubik Face Turn."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_error_magnitude, quat_from_angle_axis
from mjlab.utils.nan_guard import NanGuard

from ....assets.hand import APEX_ACTIVE_LOWER, APEX_ACTIVE_UPPER, APEX_ALL_JOINTS, expand_active_to_21
from ....common.rotations import mat_to_rot6d, mm, quat_to_mat, random_quat_uniform

_ROBOT = SceneEntityCfg("robot", body_names=("right_palm_link",))
_OBJECT = SceneEntityCfg("object")

# Calibrated initial posture cradling lower 2 layers with thumb/ring/pinky while index/middle reach top layer.
RUBIK_GRASP_TARGET: tuple[float, ...] = (
    1.12, 0.30, 0.42, 0.42,   # thumb (supports lower/mid corner & assists turns)
    0.05, 0.55, 0.72,         # index (positioned at top layer height)
    0.00, 0.55, 0.72,         # middle (positioned at top layer height)
    0.00, 0.78, 0.88,         # ring (cradles lower two layers)
    -0.06, 0.78, 0.88,        # pinky (cradles lower two layers)
)

RUBIK_TARGET_ANGLES_RAD: tuple[float, ...] = (
    -math.pi / 2.0,
    math.pi / 2.0,
    math.pi,
)


@dataclass(kw_only=True)
class RubikTurnCommandCfg(CommandTermCfg):
    entity_name: str = "object"
    hinge_joint_name: str = "face_hinge"
    target_angles_rad: tuple[float, ...] = RUBIK_TARGET_ANGLES_RAD
    success_threshold_rad: float = 0.30  # ~17.2 deg (well within 20 deg eval)
    success_hold_steps: int = 4
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    debug_vis: bool = False

    def build(self, env) -> RubikTurnCommand:
        return RubikTurnCommand(self, env)


class RubikTurnCommand(CommandTerm):
    cfg: RubikTurnCommandCfg

    def __init__(self, cfg: RubikTurnCommandCfg, env) -> None:
        super().__init__(cfg, env)
        self.object = env.scene[cfg.entity_name]
        j_ids, _ = self.object.find_joints((cfg.hinge_joint_name,))
        self.hinge_id = int(j_ids[0])
        self.target_pool = torch.tensor(cfg.target_angles_rad, dtype=torch.float32, device=self.device)

        self.initial_angle = torch.zeros(self.num_envs, device=self.device)
        self.target_delta = torch.zeros(self.num_envs, device=self.device)
        self.base_goal_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self.base_goal_quat[:, 0] = 1.0
        self.hold_counter = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.turn_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.just_succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.prev_abs_err = torch.zeros(self.num_envs, device=self.device)

    @property
    def hinge_angle(self) -> torch.Tensor:
        return self.object.data.joint_pos[:, self.hinge_id]

    @property
    def hinge_vel(self) -> torch.Tensor:
        return self.object.data.joint_vel[:, self.hinge_id]

    @property
    def target_angle(self) -> torch.Tensor:
        return self.initial_angle + self.target_delta

    @property
    def angle_error(self) -> torch.Tensor:
        return self.hinge_angle - self.target_angle

    @property
    def command(self) -> torch.Tensor:
        err = self.angle_error
        tgt = self.target_delta
        return torch.stack(
            (torch.sin(tgt), torch.cos(tgt), torch.sin(err), torch.cos(err), err / math.pi),
            dim=-1,
        )

    def _sample_target(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.initial_angle[env_ids] = self.hinge_angle[env_ids]
        # First turn samples {-90, +90} deg; subsequent turns include 180 deg.
        first_turn = self.turn_count[env_ids] == 0
        idx = torch.randint(len(self.target_pool), (len(env_ids),), device=self.device)
        idx_90 = torch.randint(2, (len(env_ids),), device=self.device)
        chosen = torch.where(first_turn, idx_90, idx)
        self.target_delta[env_ids] = self.target_pool[chosen]
        self.prev_abs_err[env_ids] = self.angle_error[env_ids].abs()

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.base_goal_quat[env_ids] = self.object.data.root_link_quat_w[env_ids].clone()
        self._sample_target(env_ids)
        self.hold_counter[env_ids] = 0
        self.turn_count[env_ids] = 0
        self.just_succeeded[env_ids] = False

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        sel = slice(None) if env_ids is None else env_ids
        abs_err = self.angle_error[sel].abs()
        within = abs_err < self.cfg.success_threshold_rad
        hold = torch.where(within, self.hold_counter[sel] + 1, torch.zeros_like(self.hold_counter[sel]))
        succ = hold >= self.cfg.success_hold_steps
        self.hold_counter[sel] = torch.where(succ, torch.zeros_like(hold), hold)
        self.turn_count[sel] += succ.int()
        self.just_succeeded[sel] = succ
        self.prev_abs_err[sel] = abs_err

        if succ.any():
            succ_ids = succ.nonzero(as_tuple=False).squeeze(-1) if isinstance(sel, slice) else sel[succ]
            self._sample_target(succ_ids)

    def _update_metrics(self) -> None:
        pass


class ApexRubikAction(BaseAction):
    """EMA 16-DoF position controller around RUBIK_GRASP_TARGET."""

    cfg: ApexRubikActionCfg

    def __init__(self, cfg: ApexRubikActionCfg, env) -> None:
        super().__init__(cfg, env)
        self._lower = torch.as_tensor(APEX_ACTIVE_LOWER, dtype=torch.float32, device=self.device)
        self._upper = torch.as_tensor(APEX_ACTIVE_UPPER, dtype=torch.float32, device=self.device)
        self._center = torch.as_tensor(RUBIK_GRASP_TARGET, dtype=torch.float32, device=self.device).clamp(self._lower, self._upper)
        self._targets = self._center.unsqueeze(0).expand(self.num_envs, -1).clone()
        self._max_step = cfg.max_speed_rad_s * float(env.step_dt)

    @property
    def processed_action(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        requested = (self._center + self.cfg.action_scale * actions.clamp(-1.0, 1.0)).clamp(self._lower, self._upper)
        delta = (self.cfg.alpha * (requested - self._targets)).clamp(-self._max_step, self._max_step)
        self._targets[:] = (self._targets + delta).clamp(self._lower, self._upper)
        self._processed_actions[:] = self._targets

    def apply_actions(self) -> None:
        encoder_bias = (
            self._entity.data.encoder_bias[:, self._target_ids]
            if hasattr(self._entity.data, "encoder_bias")
            else 0.0
        )
        u = (self._targets - encoder_bias).clamp(self._lower, self._upper)
        self._entity.set_joint_position_target(u, joint_ids=self._target_ids)

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self._raw_actions[idx] = 0.0
        self._targets[idx] = self._center
        self._processed_actions[idx] = self._center


@dataclass(kw_only=True)
class ApexRubikActionCfg(BaseActionCfg):
    action_scale: float = 1.05
    alpha: float = 0.50
    max_speed_rad_s: float = 4.5

    def build(self, env) -> ApexRubikAction:
        return ApexRubikAction(self, env)


def rubik_hinge_state(env, object_cfg: SceneEntityCfg = _OBJECT, command_name: str = "rubik_command") -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    ang = cmd.hinge_angle
    vel = cmd.hinge_vel
    return torch.stack((torch.sin(ang), torch.cos(ang), vel * 0.2), dim=-1)


def rubik_base_pose_palm_local(env, robot_cfg: SceneEntityCfg = _ROBOT, object_cfg: SceneEntityCfg = _OBJECT) -> torch.Tensor:
    robot, obj = env.scene[robot_cfg.name], env.scene[object_cfg.name]
    palm_pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids][:, 0]
    palm_quat = robot.data.body_link_quat_w[:, robot_cfg.body_ids][:, 0]
    pos_p = quat_apply_inverse(palm_quat, obj.data.root_link_pos_w - palm_pos)
    rot_p = mat_to_rot6d(mm(quat_to_mat(palm_quat).transpose(-1, -2), quat_to_mat(obj.data.root_link_quat_w)))
    return torch.cat((pos_p / 0.15, rot_p), dim=-1)


def face_progress_reward(env, command_name: str = "rubik_command") -> torch.Tensor:
    """Dense anti-stall progress reward for actively rotating top_layer toward target."""
    cmd = env.command_manager.get_term(command_name)
    err = cmd.angle_error.abs()
    return (cmd.prev_abs_err - err).clamp(-0.6, 0.6)


def face_angle_tracking_reward(env, command_name: str = "rubik_command") -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    err = cmd.angle_error.abs()
    return 0.5 * torch.exp(-3.0 * err) + 0.5 * torch.exp(-8.0 * err)


def face_turn_success_reward(env, command_name: str = "rubik_command") -> torch.Tensor:
    return env.command_manager.get_term(command_name).just_succeeded.float()


def rubik_base_stability_reward(
    env,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    command_name: str = "rubik_command",
    nominal_palm_pos: tuple[float, float, float] = (0.060, 0.005, 0.105),
) -> torch.Tensor:
    """Penalize drifting/tilting of rubik_base rather than bribing freezing."""
    robot, obj = env.scene[robot_cfg.name], env.scene[object_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    palm_pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids][:, 0]
    palm_quat = robot.data.body_link_quat_w[:, robot_cfg.body_ids][:, 0]
    pos_p = quat_apply_inverse(palm_quat, obj.data.root_link_pos_w - palm_pos)
    pos_err = torch.linalg.norm(pos_p - pos_p.new_tensor(nominal_palm_pos), dim=-1)
    ori_err = quat_error_magnitude(obj.data.root_link_quat_w, cmd.base_goal_quat)
    return pos_err + 0.1 * ori_err


def dual_layer_contact_reward(
    env,
    base_sensor_name: str = "base_layer_contact",
    top_sensor_name: str = "top_layer_contact",
) -> torch.Tensor:
    """Reward simultaneous support on lower layers and manipulation contact on top layer."""
    base_found = (env.scene[base_sensor_name].data.found > 0).float().sum(dim=-1).clamp(max=3.0) / 3.0
    top_found = (env.scene[top_sensor_name].data.found > 0).float().sum(dim=-1).clamp(max=2.0) / 2.0
    return 0.4 * base_found + 0.6 * top_found


def apply_rubik_detent_torque(
    env,
    env_ids,
    detent_stiffness: float = 0.0025,
    object_cfg: SceneEntityCfg = _OBJECT,
    hinge_joint_name: str = "face_hinge",
) -> None:
    """Apply smooth 4-fold magnetic speedcube detent ``-k * sin(4 * theta)`` on face_hinge."""
    del env_ids
    obj = env.scene[object_cfg.name]
    j_ids, _ = obj.find_joints((hinge_joint_name,))
    dof_adr = int(obj.indexing.joint_v_adr[j_ids[0]].item())
    theta = obj.data.joint_pos[:, j_ids[0]]
    tau_detent = -detent_stiffness * torch.sin(4.0 * theta)
    env.sim.data.qfrc_applied[:, dof_adr] = tau_detent


def reset_rubik_grasp(
    env,
    env_ids,
    cube_start_world: tuple[float, float, float] = (0.105, -0.005, 0.410),
    pos_noise: float = 0.003,
    yaw_noise_rad: float = 0.25,
) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    robot = env.scene["robot"]
    obj = env.scene["object"]

    q21 = torch.as_tensor(expand_active_to_21(RUBIK_GRASP_TARGET), dtype=torch.float32, device=env.device)
    canonical_ids, _ = robot.find_joints(APEX_ALL_JOINTS, preserve_order=True)
    j_ids = torch.tensor(canonical_ids, device=env.device, dtype=torch.long)
    q_batch = q21.unsqueeze(0).expand(len(env_ids), -1).clone()
    q_batch += torch.empty_like(q_batch).uniform_(-0.02, 0.02)
    robot.write_joint_state_to_sim(q_batch, torch.zeros_like(q_batch), joint_ids=j_ids, env_ids=env_ids)

    pos = torch.tensor(cube_start_world, device=env.device, dtype=torch.float32).unsqueeze(0).expand(len(env_ids), -1).clone()
    pos += env.scene.env_origins[env_ids]
    pos[:, :2] += torch.empty((len(env_ids), 2), device=env.device).uniform_(-pos_noise, pos_noise)
    yaw = torch.empty((len(env_ids),), device=env.device).uniform_(-yaw_noise_rad, yaw_noise_rad)
    z_axis = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(len(env_ids), -1)
    quat = quat_from_angle_axis(yaw, z_axis)
    vel = torch.zeros((len(env_ids), 6), device=env.device)
    obj.write_root_state_to_sim(torch.cat((pos, quat, vel), dim=-1), env_ids=env_ids)

    # Reset internal face_hinge to 0.
    h_ids, _ = obj.find_joints(("face_hinge",))
    h_t = torch.tensor(h_ids, device=env.device, dtype=torch.long)
    zeros = torch.zeros((len(env_ids), 1), device=env.device)
    obj.write_joint_state_to_sim(zeros, zeros, joint_ids=h_t, env_ids=env_ids)


def rubik_dropped(
    env,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    nominal_palm_pos: tuple[float, float, float] = (0.060, 0.005, 0.105),
    max_dist: float = 0.095,
) -> torch.Tensor:
    robot, obj = env.scene[robot_cfg.name], env.scene[object_cfg.name]
    palm_pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids][:, 0]
    palm_quat = robot.data.body_link_quat_w[:, robot_cfg.body_ids][:, 0]
    pos_p = quat_apply_inverse(palm_quat, obj.data.root_link_pos_w - palm_pos)
    return (torch.linalg.norm(pos_p - pos_p.new_tensor(nominal_palm_pos), dim=-1) > max_dist) | (pos_p[:, 0] < -0.02)


def rubik_nan_guard(env, object_cfg: SceneEntityCfg = _OBJECT) -> torch.Tensor:
    obj = env.scene[object_cfg.name]
    return NanGuard.detect_nans(env.sim.data) | (obj.data.root_link_lin_vel_w.abs() > 50.0).any(-1)
