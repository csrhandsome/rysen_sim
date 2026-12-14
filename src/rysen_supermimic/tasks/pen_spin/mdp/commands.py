"""Pen-spin reference motion command manager with RSI and adaptive failure-rate sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import combine_frame_transforms, quat_apply

from ....assets.hand import APEX_ACTIVE_JOINTS, APEX_HAND_LINK_NAMES, PALM_ORIGIN, PALM_QUAT, extract_active_16
from ....motion.motion_library import DEFAULT_RYSEN_MOTION_DIR, MotionLibrary
from ....motion.state_pool import PenSpinStatePool
from .observations import bounded_object_pose_to_points_palm_local, make_axis_points, object_pose_to_points_palm_local


@dataclass(kw_only=True)
class ApexPenSpinCommandCfg(CommandTermCfg):
    motion_dir: str = str(DEFAULT_RYSEN_MOTION_DIR)
    recipe_path: str | None = None
    axis_point_radius_m: float = 0.10
    object_position_tanh_scale_m: float = 0.15
    trajectory_sampling_mode: str = "adaptive"
    adaptive_sampling_ema_decay: float = 0.99
    adaptive_sampling_uniform_mix: float = 0.20
    adaptive_sampling_bin_seconds: float = 0.5
    adaptive_sampling_update_steps: int = 40
    first_frame_hold_prob: float = 0.15
    first_frame_hold_s: tuple[float, float] = (0.3, 1.5)
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    joint_names: tuple[str, ...] = APEX_ACTIVE_JOINTS
    link_names: tuple[str, ...] = APEX_HAND_LINK_NAMES
    fixed_palm_pose_w: tuple[float, ...] = PALM_ORIGIN + PALM_QUAT
    debug_vis: bool = False

    def build(self, env) -> ApexPenSpinCommand:
        return ApexPenSpinCommand(self, env)


class ApexPenSpinCommand(CommandTerm):
    cfg: ApexPenSpinCommandCfg

    def __init__(self, cfg: ApexPenSpinCommandCfg, env) -> None:
        super().__init__(cfg, env)
        self.library = MotionLibrary.from_directory(
            cfg.motion_dir, recipe_path=cfg.recipe_path, device=self.device
        )
        control_dt = float(env.step_dt)
        if abs(self.library.frame_dt - control_dt) > 1e-3 * control_dt:
            raise ValueError(f"Motion frame_dt {self.library.frame_dt} != env.step_dt {control_dt}")

        self.pool = PenSpinStatePool(
            self.library,
            bin_seconds=cfg.adaptive_sampling_bin_seconds,
            ema_decay=cfg.adaptive_sampling_ema_decay,
            uniform_mix=cfg.adaptive_sampling_uniform_mix,
            update_steps=cfg.adaptive_sampling_update_steps,
            device=self.device,
        )

        pose = torch.as_tensor(cfg.fixed_palm_pose_w, dtype=torch.float32, device=self.device)
        pose[3:] /= torch.linalg.vector_norm(pose[3:]).clamp_min(1e-8)
        self.palm_pose_w = pose

        n_frames = self.library.pen_pos.shape[0]
        palm_pos = pose[:3].unsqueeze(0).expand(n_frames, -1)
        palm_quat = pose[3:].unsqueeze(0).expand(n_frames, -1)
        self._object_pose_l = torch.cat((self.library.pen_pos, self.library.pen_quat), dim=-1)
        pos_w, quat_w = combine_frame_transforms(
            palm_pos, palm_quat, self.library.pen_pos, self.library.pen_quat
        )
        self._object_pose_w = torch.cat((pos_w, quat_w), dim=-1)
        self._object_linvel_w = quat_apply(palm_quat, self.library.pen_linvel)
        self._object_angvel_w = quat_apply(palm_quat, self.library.pen_angvel)

        self.axis_points = make_axis_points(cfg.axis_point_radius_m, device=self.device, dtype=torch.float32)
        self._object_axis_points = object_pose_to_points_palm_local(self._object_pose_l, self.axis_points).flatten(1)
        self._bounded_object_axis_points = bounded_object_pose_to_points_palm_local(
            self._object_pose_l, self.axis_points, position_tanh_scale_m=cfg.object_position_tanh_scale_m
        ).flatten(1)

        self.trajectory_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.time_steps = torch.zeros_like(self.trajectory_ids)
        self._episode_start_steps = torch.zeros_like(self.trajectory_ids)
        self._reset_prepared = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def trajectory_starts(self) -> torch.Tensor:
        return self.library.trajectory_starts[self.trajectory_ids]

    @property
    def trajectory_ends(self) -> torch.Tensor:
        return self.library.trajectory_ends[self.trajectory_ids]

    @property
    def trajectory_lengths(self) -> torch.Tensor:
        return self.trajectory_ends - self.trajectory_starts

    def _frame_ids_offset(self, offset: int = 0) -> torch.Tensor:
        elapsed = (self.time_steps + offset).clamp_min(0).minimum(self.trajectory_lengths - 1)
        return self.trajectory_starts + elapsed

    @property
    def frame_ids(self) -> torch.Tensor:
        return self._frame_ids_offset(0)

    @property
    def holding_first_frame(self) -> torch.Tensor:
        return self.time_steps < 0

    @property
    def all_joint_pos(self) -> torch.Tensor:
        return self.library.hand_qpos[self.frame_ids]

    @property
    def all_joint_vel(self) -> torch.Tensor:
        return self.library.hand_qvel[self.frame_ids] * (~self.holding_first_frame).unsqueeze(-1)

    @property
    def joint_pos(self) -> torch.Tensor:
        """16 active reference joint targets at current frame."""
        return self.library.hand_ctrl[self.frame_ids]

    @property
    def joint_vel(self) -> torch.Tensor:
        return extract_active_16(self.all_joint_vel)

    @property
    def object_pose(self) -> torch.Tensor:
        return self._object_pose_l[self.frame_ids]

    @property
    def object_linvel_w(self) -> torch.Tensor:
        return self._object_linvel_w[self.frame_ids] * (~self.holding_first_frame).unsqueeze(-1)

    @property
    def object_angvel_w(self) -> torch.Tensor:
        return self._object_angvel_w[self.frame_ids] * (~self.holding_first_frame).unsqueeze(-1)

    @property
    def pen_angvel_palm(self) -> torch.Tensor:
        return self.library.pen_angvel[self.frame_ids] * (~self.holding_first_frame).unsqueeze(-1)

    @property
    def link_pos(self) -> torch.Tensor:
        return self.library.link_pos[self.frame_ids]

    @property
    def contact_mask(self) -> torch.Tensor:
        return self.library.contact_mask[self.frame_ids]

    @property
    def object_axis_points(self) -> torch.Tensor:
        return self._object_axis_points[self.frame_ids]

    @property
    def bounded_object_axis_points(self) -> torch.Tensor:
        return self._bounded_object_axis_points[self.frame_ids]

    @property
    def phase_sin_cos(self) -> torch.Tensor:
        ph = self.library.phase[self.frame_ids] * (2.0 * math.pi)
        return torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1)

    @property
    def future_ctrl(self) -> torch.Tensor:
        f1 = self.library.hand_ctrl[self._frame_ids_offset(1)]
        f2 = self.library.hand_ctrl[self._frame_ids_offset(2)]
        return torch.cat((f1, f2), dim=-1)

    @property
    def command(self) -> torch.Tensor:
        """Current + 2 future reference ctrls + bounded axis points + phase sin/cos (56 dims)."""
        return torch.cat(
            (
                self.joint_pos,              # 16
                self.future_ctrl,            # 32
                self.bounded_object_axis_points,  # 6
                self.phase_sin_cos,          # 2
            ),
            dim=-1,
        )

    def prepare_reset(self, env_ids: torch.Tensor) -> None:
        tm = self._env.termination_manager
        terminated = tm.terminated[env_ids]
        timed_out = tm.time_outs[env_ids]
        unstable = tm.get_term("unstable")[env_ids]
        failed = terminated & ~unstable
        succeeded = timed_out & ~terminated
        has_outcome = (failed | succeeded) & ~unstable & (self._env.episode_length_buf[env_ids] > 0)
        if has_outcome.any():
            sel = env_ids[has_outcome]
            self.pool.record_outcomes(
                self.trajectory_ids[sel],
                self._episode_start_steps[sel],
                self.time_steps[sel],
                failed[has_outcome],
            )
        traj_ids, steps, _ = self.pool.sample(len(env_ids), mode=self.cfg.trajectory_sampling_mode)
        self.trajectory_ids[env_ids] = traj_ids
        self.time_steps[env_ids] = steps
        if self.cfg.first_frame_hold_prob > 0.0:
            held = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.first_frame_hold_prob]
            if len(held) > 0:
                hmin, hmax = (round(s / self.library.frame_dt) for s in self.cfg.first_frame_hold_s)
                self.time_steps[held] = -torch.randint(hmin, max(hmin + 1, hmax + 1), (len(held),), device=self.device)
        self._episode_start_steps[env_ids] = self.time_steps[env_ids]
        self._reset_prepared[env_ids] = True

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pending = env_ids[~self._reset_prepared[env_ids]]
        if len(pending):
            self.prepare_reset(pending)
        self._reset_prepared[env_ids] = False

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.time_steps += 1
            if self.cfg.trajectory_sampling_mode == "adaptive":
                self.pool.step_update()
        else:
            self.time_steps[env_ids] += 1

    def _update_metrics(self) -> None:
        pass
