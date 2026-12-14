"""MDP terms for Rysen APEX Cube Reorientation (aligned with Dex-SuperMimic)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_error_magnitude, quat_from_angle_axis, quat_mul
from mjlab.utils.nan_guard import NanGuard

from ....assets.hand import APEX_ACTIVE_LOWER, APEX_ACTIVE_UPPER, APEX_ALL_JOINTS, APEX_TIP_SITES, expand_active_to_21
from ....common.contacts import five_finger_contact_binary
from ....common.observations import active_joint_pos_norm, palm_frame_pose
from ....common.rotations import mat_to_rot6d, mm, mv, quat_to_mat, random_quat_uniform

_ROBOT = SceneEntityCfg("robot", body_names=("right_palm_link",))
_OBJECT = SceneEntityCfg("object")
_CAGE_COUNTER_ATTR = "_cage_penalty_counter"

CUBE_PALM_QUAT: tuple[float, float, float, float] = (
    0.0,
    math.cos(math.radians(39.0)),
    0.0,
    math.sin(math.radians(39.0)),
)  # PALM_QUAT pitched +12 deg about world +Y for distal fingertip cradling
CUBE_GRASP_TARGET: tuple[float, ...] = (
    1.30, 0.20, 0.70, 0.55,  # thumb (unblocked opposition cradle)
    0.08, 0.05, 1.35,        # index (horizontal proximal shelf + curled distal wall)
    0.02, 0.05, 1.40,        # middle
    -0.02, 0.12, 1.40,       # ring
    -0.08, 0.25, 1.35,       # pinky
)
CUBE_START_WORLD: tuple[float, float, float] = (0.160, -0.003, 0.384)
CUBE_NOMINAL_PALM_POS: tuple[float, float, float] = (0.066, 0.004, 0.142)


@dataclass(kw_only=True)
class InHandCubeCommandCfg(CommandTermCfg):
    entity_name: str = "object"
    robot_entity_name: str = "robot"
    palm_body_pattern: str = "right_palm_link"
    success_threshold_rad: float = 0.20
    success_hold_steps: int = 13
    goal_switch_delay: int = 50
    min_goal_interval_s: float = 0.0
    goal_mode: str = "so3"  # "so3", "curriculum", "single_z30", "single_z90", "six_axis_90"
    goal_curriculum_steps: int = 0
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    debug_vis: bool = False

    def build(self, env) -> InHandCubeCommand:
        return InHandCubeCommand(self, env)


class InHandCubeCommand(CommandTerm):
    cfg: InHandCubeCommandCfg

    def __init__(self, cfg: InHandCubeCommandCfg, env) -> None:
        super().__init__(cfg, env)
        self.object = env.scene[cfg.entity_name]
        self.robot = env.scene[cfg.robot_entity_name]
        palm_ids, _ = self.robot.find_bodies(cfg.palm_body_pattern)
        self.palm_body_id = int(palm_ids[0])

        self.goal_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        self.goal_quat_w[:, 0] = 1.0
        self.hold_counter = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.goal_timer = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.goal_reach_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        self.in_success_window = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.window_timer = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.reward_hold_counter = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.reward_hold_counter_snapshot = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.just_succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.goal_switched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.within_threshold = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.prev_ori_err = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        palm_quat = self.robot.data.body_link_quat_w[:, self.palm_body_id]
        rel = mm(quat_to_mat(palm_quat).transpose(-1, -2), quat_to_mat(self.goal_quat_w))
        return mat_to_rot6d(rel)

    @property
    def goal_quat(self) -> torch.Tensor:
        return self.goal_quat_w

    def _sample_goal(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        cur_q = self.object.data.root_link_quat_w[env_ids]
        mode = self.cfg.goal_mode

        if mode == "single_z30":
            axes = torch.tensor([[0.0, 0.0, 1.0]], device=self.device).expand(n, -1)
            angs = torch.full((n,), math.radians(30.0), device=self.device)
            self.goal_quat_w[env_ids] = quat_mul(quat_from_angle_axis(angs, axes), cur_q)
        elif mode == "single_z90":
            axes = torch.tensor([[0.0, 0.0, 1.0]], device=self.device).expand(n, -1)
            angs = torch.full((n,), 0.5 * math.pi, device=self.device)
            self.goal_quat_w[env_ids] = quat_mul(quat_from_angle_axis(angs, axes), cur_q)
        elif mode == "six_axis_90":
            card_axes = torch.tensor(
                [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
                device=self.device,
                dtype=torch.float32,
            )
            ax_idx = torch.randint(6, (n,), device=self.device)
            ang90 = torch.full((n,), 0.5 * math.pi, device=self.device)
            self.goal_quat_w[env_ids] = quat_mul(quat_from_angle_axis(ang90, card_axes[ax_idx]), cur_q)
        elif mode == "curriculum" and self.cfg.goal_curriculum_steps > 0:
            step_now = float(getattr(self._env, "common_step_counter", 0))
            frac = min(1.0, max(0.0, step_now / float(self.cfg.goal_curriculum_steps)))
            if frac < 0.99:
                max_ang = 0.52 + (math.pi - 0.52) * frac
                axes = torch.randn((n, 3), device=self.device)
                axes = axes / torch.linalg.norm(axes, dim=-1, keepdim=True).clamp_min(1e-6)
                angs = torch.empty((n,), device=self.device).uniform_(0.35, float(max_ang))
                so3_q = quat_mul(quat_from_angle_axis(angs, axes), cur_q)
            else:
                so3_q = random_quat_uniform(n, self.device)
            card_axes = torch.tensor(
                [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
                device=self.device,
                dtype=torch.float32,
            )
            ax_idx = torch.randint(6, (n,), device=self.device)
            ang90 = torch.full((n,), 0.5 * math.pi, device=self.device)
            card_q = quat_mul(quat_from_angle_axis(ang90, card_axes[ax_idx]), cur_q)
            use_card = (torch.rand((n,), device=self.device) < 0.40).unsqueeze(-1)
            self.goal_quat_w[env_ids] = torch.where(use_card, card_q, so3_q)
        else:
            self.goal_quat_w[env_ids] = random_quat_uniform(n, self.device)

        self.prev_ori_err[env_ids] = quat_error_magnitude(cur_q, self.goal_quat_w[env_ids])

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self._sample_goal(env_ids)
        self.hold_counter[env_ids] = 0
        self.goal_timer[env_ids] = 0
        self.goal_reach_count[env_ids] = 0
        self.in_success_window[env_ids] = False
        self.window_timer[env_ids] = 0
        self.reward_hold_counter[env_ids] = 0
        self.reward_hold_counter_snapshot[env_ids] = 0
        self.just_succeeded[env_ids] = False
        self.goal_switched[env_ids] = False
        self.within_threshold[env_ids] = False

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        sel = slice(None) if env_ids is None else env_ids
        goal_timer = self.goal_timer[sel] + 1
        err = quat_error_magnitude(self.object.data.root_link_quat_w[sel], self.goal_quat_w[sel])
        within = err < self.cfg.success_threshold_rad

        approaching = ~self.in_success_window[sel]
        hold = self.hold_counter[sel]
        hold = torch.where(
            approaching & within,
            hold + 1,
            torch.where(approaching, torch.zeros_like(hold), hold),
        )
        succ = approaching & (hold >= self.cfg.success_hold_steps)

        in_window = self.in_success_window[sel] | succ
        window_timer = torch.where(succ, torch.zeros_like(self.window_timer[sel]), self.window_timer[sel])
        hold = torch.where(succ, torch.zeros_like(hold), hold)
        self.goal_reach_count[sel] += succ.int()
        self.just_succeeded[sel] = succ

        window_timer = torch.where(in_window, window_timer + 1, window_timer)
        reward_hold = self.reward_hold_counter[sel]
        reward_hold = torch.where(in_window & within, reward_hold + 1, reward_hold)
        reward_hold = torch.where(succ, torch.zeros_like(reward_hold), reward_hold)

        min_goal_steps = max(int(round(self.cfg.min_goal_interval_s / self._env.step_dt)), 0)
        should_switch = in_window & (window_timer >= self.cfg.goal_switch_delay) & (goal_timer >= min_goal_steps)

        advance_ids = should_switch.nonzero(as_tuple=False).squeeze(-1)
        if env_ids is not None:
            advance_ids = env_ids[advance_ids]
        if advance_ids.numel() > 0:
            self._sample_goal(advance_ids)

        self.goal_switched[sel] = should_switch
        self.reward_hold_counter_snapshot[sel] = reward_hold

        in_window = torch.where(should_switch, torch.zeros_like(in_window), in_window)
        window_timer = torch.where(should_switch, torch.zeros_like(window_timer), window_timer)
        hold = torch.where(should_switch, torch.zeros_like(hold), hold)
        goal_timer = torch.where(should_switch, torch.zeros_like(goal_timer), goal_timer)
        reward_hold = torch.where(should_switch, torch.zeros_like(reward_hold), reward_hold)

        self.within_threshold[sel] = within
        self.hold_counter[sel] = hold
        self.goal_timer[sel] = goal_timer
        self.in_success_window[sel] = in_window
        self.window_timer[sel] = window_timer
        self.reward_hold_counter[sel] = reward_hold
        self.prev_ori_err[sel] = err

    def _update_metrics(self) -> None:
        pass


class ApexCubeAction(BaseAction):
    """Absolute EMA 16-DoF position controller around CUBE_GRASP_TARGET with initial settle warmup."""

    cfg: ApexCubeActionCfg

    def __init__(self, cfg: ApexCubeActionCfg, env) -> None:
        super().__init__(cfg, env)
        self._lower = torch.as_tensor(APEX_ACTIVE_LOWER, dtype=torch.float32, device=self.device)
        self._upper = torch.as_tensor(APEX_ACTIVE_UPPER, dtype=torch.float32, device=self.device)
        self._center = torch.as_tensor(CUBE_GRASP_TARGET, dtype=torch.float32, device=self.device).clamp(self._lower, self._upper)
        self._targets = self._center.unsqueeze(0).expand(self.num_envs, -1).clone()
        self._max_step = cfg.max_speed_rad_s * float(env.step_dt)
        self._warmup_steps = max(0, int(round(cfg.warmup_time_s / float(env.step_dt))))

    @property
    def processed_action(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        requested = (self._center + self.cfg.action_scale * actions.clamp(-1.0, 1.0)).clamp(self._lower, self._upper)
        delta = (self.cfg.alpha * (requested - self._targets)).clamp(-self._max_step, self._max_step)
        cmd = (self._targets + delta).clamp(self._lower, self._upper)
        if self._warmup_steps > 0:
            warm = self._env.episode_length_buf < self._warmup_steps
            cmd = torch.where(warm.unsqueeze(-1), self._center.unsqueeze(0), cmd)
        self._targets[:] = cmd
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
class ApexCubeActionCfg(BaseActionCfg):
    action_scale: float = 0.90
    alpha: float = 0.30
    max_speed_rad_s: float = 5.0
    warmup_time_s: float = 0.40

    def build(self, env) -> ApexCubeAction:
        return ApexCubeAction(self, env)


def cube_pos_palm_local(env, robot_cfg: SceneEntityCfg = _ROBOT, object_cfg: SceneEntityCfg = _OBJECT) -> torch.Tensor:
    robot, obj = env.scene[robot_cfg.name], env.scene[object_cfg.name]
    palm_pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids][:, 0]
    palm_quat = robot.data.body_link_quat_w[:, robot_cfg.body_ids][:, 0]
    return quat_apply_inverse(palm_quat, obj.data.root_link_pos_w - palm_pos)


def cube_ori_error_6d(
    env,
    command_name: str = "reorient_command",
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
) -> torch.Tensor:
    """Palm-local 6D orientation residual R_palm_obj @ R_palm_goal^T (matches adapter)."""
    robot, obj = env.scene[robot_cfg.name], env.scene[object_cfg.name]
    palm_quat = robot.data.body_link_quat_w[:, robot_cfg.body_ids][:, 0]
    palm_T = quat_to_mat(palm_quat).transpose(-1, -2)
    r_obj = mm(palm_T, quat_to_mat(obj.data.root_link_quat_w))
    goal = env.command_manager.get_term(command_name).goal_quat
    r_goal = mm(palm_T, quat_to_mat(goal))
    return mat_to_rot6d(mm(r_obj, r_goal.transpose(-1, -2)))


def target_pos_norm(env) -> torch.Tensor:
    act = env.action_manager.get_term("joint_pos")
    span = (act._upper - act._lower).clamp_min(1e-6)
    return 2.0 * (act._targets - act._lower) / span - 1.0


def qpos_error(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Normalized active joint tracking error (q_norm - target_norm), matching Dex-SuperMimic."""
    return active_joint_pos_norm(env, asset_cfg) - target_pos_norm(env)


def fingertip_pos_palm_local(
    env,
    tip_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Flattened [B, 15] palm-local positions of the 5 APEX fingertip sites."""
    palm_pos, palm_quat = palm_frame_pose(env, robot_cfg)
    robot = env.scene[tip_cfg.name]
    tip_w = robot.data.site_pos_w[:, tip_cfg.site_ids]
    rel = tip_w - palm_pos.unsqueeze(1)
    palm_rot_T = quat_to_mat(palm_quat).transpose(-1, -2)
    return mv(palm_rot_T.unsqueeze(1), rel).reshape(env.num_envs, -1)


def command_state_progress(env, command_name: str = "reorient_command") -> torch.Tensor:
    """4-dim progress features [hold/hold_steps, window_timer/switch_steps, age/max_steps, count]."""
    cmd = env.command_manager.get_term(command_name)
    hold_steps = max(float(cmd.cfg.success_hold_steps), 1.0)
    switch_steps = max(float(cmd.cfg.goal_switch_delay), 1.0)
    max_steps = max(float(env.max_episode_length), 1.0)
    return torch.stack(
        (
            cmd.hold_counter.float() / hold_steps,
            cmd.window_timer.float() / switch_steps,
            env.episode_length_buf.float() / max_steps,
            cmd.goal_reach_count.float(),
        ),
        dim=-1,
    )


def cage_counter_progress(env, max_outside_steps: int = 25) -> torch.Tensor:
    counter = getattr(env, _CAGE_COUNTER_ATTR, None)
    if counter is None:
        return torch.zeros((env.num_envs, 1), device=env.device)
    return (counter / max(float(max_outside_steps), 1.0)).clamp(max=1.0).unsqueeze(-1)


def orientation_alignment_linear(
    env,
    command_name: str = "reorient_command",
    object_cfg: SceneEntityCfg = _OBJECT,
    bound: float = 0.20,
    margin: float = math.pi,
) -> torch.Tensor:
    """Global linear alignment reward (1 - clamp(err - bound, 0) / margin), matching Dex-SuperMimic."""
    obj = env.scene[object_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    err = quat_error_magnitude(obj.data.root_link_quat_w, cmd.goal_quat)
    return torch.clamp(1.0 - torch.clamp(err - bound, min=0.0) / max(margin, 1e-6), min=0.0)


def orientation_progress_reward(env, command_name: str = "reorient_command", object_cfg: SceneEntityCfg = _OBJECT) -> torch.Tensor:
    obj = env.scene[object_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    err = quat_error_magnitude(obj.data.root_link_quat_w, cmd.goal_quat)
    return (cmd.prev_ori_err - err).clamp(-0.6, 0.6)


def hold_escalation_reward(env, command_name: str = "reorient_command") -> torch.Tensor:
    """Time-escalating dense reward inside SUCCESS_WINDOW, matching Dex-SuperMimic."""
    cmd = env.command_manager.get_term(command_name)
    return (cmd.in_success_window & cmd.within_threshold).float() * cmd.reward_hold_counter_snapshot.float()


def palm_detach_reward(
    env,
    palm_sensor_name: str = "palm_proximal_contact",
    distal_sensor_name: str = "distal_object_contact",
) -> torch.Tensor:
    """Reward keeping cube off palm/proximal links while engaging distal links."""
    palm_in = (env.scene[palm_sensor_name].data.found > 0).any(dim=-1)
    distal_in = (env.scene[distal_sensor_name].data.found > 0).any(dim=-1)
    return (~palm_in & distal_in).float()


def hand_pose_reg(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    center = q.new_tensor(CUBE_GRASP_TARGET)
    return torch.sum(torch.square(q - center), dim=-1)


class TipSlidePenalty(ManagerTermBase):
    """Penalize fingertip relative linear velocity against cube when fingertip pad is in contact."""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        robot_cfg: SceneEntityCfg = cfg.params.get("robot_cfg", SceneEntityCfg("robot", site_names=APEX_TIP_SITES, preserve_order=True))
        object_cfg: SceneEntityCfg = cfg.params.get("object_cfg", _OBJECT)
        self._robot = env.scene[robot_cfg.name]
        self._object = env.scene[object_cfg.name]
        self._site_ids = robot_cfg.site_ids
        self._sensor_name: str = cfg.params.get("sensor_name", "tip_object_contact")

    def __call__(self, env, **_params) -> torch.Tensor:
        tip_v = self._robot.data.site_lin_vel_w[:, self._site_ids, :]
        obj_v = self._object.data.root_link_lin_vel_w.unsqueeze(1)
        rel_v = torch.linalg.vector_norm(tip_v - obj_v, dim=-1)
        contact_mask = five_finger_contact_binary(env, sensor_name=self._sensor_name)
        return torch.sum(rel_v * contact_mask, dim=-1)


class CageEscapePenalty(ManagerTermBase):
    """Palm-local hand AABB cage penalty with hysteresis counter (matches Dex-SuperMimic)."""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        p = cfg.params
        self._object_cfg: SceneEntityCfg = p.get("object_cfg", _OBJECT)
        self._robot_cfg: SceneEntityCfg = p.get("robot_cfg", SceneEntityCfg("robot", body_names=("right_palm_link", r"right_.*_link[1-4]"), preserve_order=True))
        self._margin: float = float(p.get("margin", 0.01))
        self._up_margin: float = float(p.get("up_margin", 0.03))
        self._up_axis: int = int(p.get("up_axis", 0))
        self._max_outside_steps: int = int(p.get("max_outside_steps", 25))
        self._drop_scale: float = float(p.get("drop_scale", 4.0))
        self._decay_rate: float = float(p.get("counter_decay_rate", 0.5))
        self._max_count: float = float(p.get("max_count", 37.5))
        self._penalty_counter = torch.zeros(env.num_envs, device=env.device)
        setattr(env, _CAGE_COUNTER_ATTR, self._penalty_counter)

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self._penalty_counter[idx] = 0.0
        setattr(self._env, _CAGE_COUNTER_ATTR, self._penalty_counter)

    def __call__(self, env, **_params) -> torch.Tensor:
        robot = env.scene[self._robot_cfg.name]
        obj = env.scene[self._object_cfg.name]
        palm_pos = robot.data.body_link_pos_w[:, self._robot_cfg.body_ids][:, 0]
        palm_quat = robot.data.body_link_quat_w[:, self._robot_cfg.body_ids][:, 0]
        hand_pos_w = robot.data.body_link_pos_w[:, self._robot_cfg.body_ids]
        hand_rel = hand_pos_w - palm_pos.unsqueeze(1)
        hand_in_palm = quat_apply_inverse(palm_quat.unsqueeze(1).expand(-1, hand_rel.shape[1], -1), hand_rel)
        cube_in_palm = quat_apply_inverse(palm_quat, obj.data.root_link_pos_w - palm_pos)

        lo = hand_in_palm.min(dim=1).values - self._margin
        hi = hand_in_palm.max(dim=1).values + self._margin
        hi[:, self._up_axis] = hand_in_palm[:, :, self._up_axis].max(dim=1).values + self._up_margin
        outside = ((cube_in_palm < lo) | (cube_in_palm > hi)).any(dim=-1)

        updated = torch.where(outside, self._penalty_counter + 1.0, (self._penalty_counter - self._decay_rate).clamp_min(0.0))
        self._penalty_counter[:] = updated.clamp_max(self._max_count)
        return outside.float() * self._penalty_counter / max(float(self._max_outside_steps), 1.0) * self._drop_scale


class ActionHighFreqPenalty(ManagerTermBase):
    """Second-order finite difference penalty on EMA control targets (matches Dex-SuperMimic 50 Hz)."""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        del cfg
        self._c1: torch.Tensor | None = None
        self._c2: torch.Tensor | None = None
        self._age: torch.Tensor | None = None

    def reset(self, env_ids=None) -> None:
        if self._c1 is None:
            return
        idx = slice(None) if env_ids is None else env_ids
        self._c1[idx] = 0.0
        self._c2[idx] = 0.0
        self._age[idx] = 0

    def __call__(self, env) -> torch.Tensor:
        c = env.action_manager.get_term("joint_pos").processed_action
        if self._c1 is None:
            self._c1 = torch.zeros_like(c)
            self._c2 = torch.zeros_like(c)
            self._age = torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
        jerk = c - 2.0 * self._c1 + self._c2
        penalty = torch.sum(torch.square(jerk), dim=-1)
        penalty = torch.where(self._age >= 2, penalty, torch.zeros_like(penalty))
        self._c2 = self._c1.clone()
        self._c1 = c.clone()
        self._age = self._age + 1
        return penalty


def reset_cube_grasp(
    env,
    env_ids,
    cube_start_world: tuple[float, float, float] = CUBE_START_WORLD,
    pos_noise: float = 0.004,
    fixed_init: bool = False,
) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    robot = env.scene["robot"]
    obj = env.scene["object"]

    q21 = torch.as_tensor(expand_active_to_21(CUBE_GRASP_TARGET), dtype=torch.float32, device=env.device)
    canonical_ids, _ = robot.find_joints(APEX_ALL_JOINTS, preserve_order=True)
    j_ids = torch.tensor(canonical_ids, device=env.device, dtype=torch.long)
    q_batch = q21.unsqueeze(0).expand(len(env_ids), -1).clone()
    if not fixed_init:
        q_batch += torch.empty_like(q_batch).uniform_(-0.015, 0.015)
    robot.write_joint_state_to_sim(q_batch, torch.zeros_like(q_batch), joint_ids=j_ids, env_ids=env_ids)

    pos = torch.tensor(cube_start_world, device=env.device, dtype=torch.float32).unsqueeze(0).expand(len(env_ids), -1).clone()
    pos += env.scene.env_origins[env_ids]
    if fixed_init:
        quat = torch.zeros((len(env_ids), 4), device=env.device, dtype=torch.float32)
        quat[:, 0] = 1.0
    else:
        pos[:, :2] += torch.empty((len(env_ids), 2), device=env.device).uniform_(-pos_noise, pos_noise)
        q_oct_base = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.70710678, 0.70710678, 0.0, 0.0],
                [0.70710678, -0.70710678, 0.0, 0.0],
                [0.70710678, 0.0, 0.70710678, 0.0],
                [0.70710678, 0.0, -0.70710678, 0.0],
            ],
            device=env.device,
            dtype=torch.float32,
        )
        q_yaw = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.70710678, 0.0, 0.0, 0.70710678],
                [0.0, 0.0, 0.0, 1.0],
                [0.70710678, 0.0, 0.0, -0.70710678],
            ],
            device=env.device,
            dtype=torch.float32,
        )
        f_idx = torch.randint(6, (len(env_ids),), device=env.device)
        y_idx = torch.randint(4, (len(env_ids),), device=env.device)
        q0 = quat_mul(q_yaw[y_idx], q_oct_base[f_idx])
        tilt_ax = torch.randn((len(env_ids), 3), device=env.device)
        tilt_ax = tilt_ax / torch.linalg.norm(tilt_ax, dim=-1, keepdim=True).clamp_min(1e-6)
        tilt_ang = torch.empty((len(env_ids),), device=env.device).uniform_(-0.12, 0.12)
        quat = quat_mul(quat_from_angle_axis(tilt_ang, tilt_ax), q0)
    vel = torch.zeros((len(env_ids), 6), device=env.device)
    obj.write_root_state_to_sim(torch.cat((pos, quat, vel), dim=-1), env_ids=env_ids)


def cube_dropped(
    env,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    nominal_palm_pos: tuple[float, float, float] = CUBE_NOMINAL_PALM_POS,
    max_outside_steps: int = 25,
    hard_max_dist: float = 0.22,
) -> torch.Tensor:
    counter = getattr(env, _CAGE_COUNTER_ATTR, None)
    pos = cube_pos_palm_local(env, robot_cfg, object_cfg)
    nom = pos.new_tensor(nominal_palm_pos)
    far_drop = (torch.linalg.norm(pos - nom, dim=-1) > hard_max_dist) | (pos[:, 0] < -0.06)
    if counter is None:
        return far_drop
    return (counter >= float(max_outside_steps)) | far_drop


def cube_nan_guard(env, object_cfg: SceneEntityCfg = _OBJECT) -> torch.Tensor:
    obj = env.scene[object_cfg.name]
    return NanGuard.detect_nans(env.sim.data) | (obj.data.root_link_lin_vel_w.abs() > 50.0).any(-1)
