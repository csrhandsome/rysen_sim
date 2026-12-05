"""Shared single-hand task and Gymnasium interface."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ...assets.hand import GRASP_TARGET
from . import mdp


class ReorientTask(gym.Env):
    def __init__(self, config, limits, physics_dt):
        self.cfg = config
        self.limits = limits
        self.frame_skip = round(1 / (config.control_hz * physics_dt))
        if not np.isclose(self.frame_skip * physics_dt, 1 / config.control_hz):
            raise ValueError("Control period must be an integer number of physics steps")
        self.action_space = spaces.Box(-1, 1, shape=(mdp.ACTION_SIZE,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(mdp.OBS_SIZE,), dtype=np.float32)
        self.center = np.clip(GRASP_TARGET, *self.limits.T)

    def _obs(self):
        pos, quat = self._cube_pose()
        q, dq = self._joint_state()
        return mdp.observation(
            q, dq,
            pos, quat, self.goal, self.target, self.limits,
        )

    def _start_episode(self):
        pos, initial_rotation = self._cube_pose()
        self.start_pos = pos.copy()
        if self.start_pos[2] <= self.cfg.drop_height or not self._hand_contact():
            raise RuntimeError(f"Cube reset failed to settle in hand at {self.start_pos.tolist()}")
        self.goal = mdp.yaw_goal(initial_rotation, np.deg2rad(self.cfg.yaw_degrees))
        self.error = mdp.angle_error(initial_rotation, self.goal)
        self.steps = self.held = 0
        return self._obs(), {"angle_error_deg": float(np.rad2deg(self.error))}

    def step(self, action):
        cfg = self.cfg
        prev_target = self.target
        self.target = mdp.position_target(
            action, prev_target, self.limits, self.center, cfg.action_scale_rad,
            cfg.ema_alpha, cfg.max_step,
        )
        self._advance(self.frame_skip)
        self.steps += 1
        pos, quat = self._cube_pose()
        error = mdp.angle_error(quat, self.goal)
        travel = np.linalg.norm(pos - self.start_pos)
        dropped = pos[2] < cfg.drop_height or travel > cfg.max_cube_travel
        contact = self._hand_contact()
        self.held = self.held + 1 if error <= np.deg2rad(cfg.tolerance_degrees) and contact and not dropped else 0
        success = self.held >= int(np.ceil(cfg.success_hold_seconds * cfg.control_hz))
        truncated = self.steps >= round(cfg.episode_seconds * cfg.control_hz)
        reward = mdp.compute_reward(
            self.error,
            error,
            travel,
            np.linalg.norm(self.target - prev_target),
            success,
            dropped,
        )
        self.error = error
        return self._obs(), float(reward), bool(success or dropped), truncated, {
            "success": bool(success), "dropped": bool(dropped),
            "angle_error_deg": float(np.rad2deg(error)),
        }
