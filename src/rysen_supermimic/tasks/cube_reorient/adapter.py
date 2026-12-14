"""Differentiable TaskAdapter for Rysen APEX Cube Reorientation (1:1 aligned with env_cfg)."""

from __future__ import annotations

import math

import torch
from mjlab.managers import SceneEntityCfg

from ...assets.hand import (
    ACTIVE_IN_ALL_INDICES,
    APEX_ACTIVE_JOINTS,
    APEX_ACTIVE_LOWER,
    APEX_ACTIVE_UPPER,
)
from ...common.contacts import five_finger_contact_binary
from ...common.controllers import absolute_ema_target, apex_pd_torque
from ...common.observations import dr_summary_privileged
from ...common.rotations import angle_error_mat, mat_to_rot6d, mm, mv, quat_to_mat, random_quat_uniform, so3_exp, so3_log
from ...motion.retarget import ApexHandFK
from ...rl.supermimic.task_adapter import TaskAdapter
from .mdp import CUBE_GRASP_TARGET, CUBE_NOMINAL_PALM_POS


class ApexCubeReorientAdapter(TaskAdapter):
    def __init__(self, env) -> None:
        self.env = env
        self.device = torch.device(env.device)
        self.robot = env.scene["robot"]
        self.obj = env.scene["object"]
        self.cmd = env.command_manager.get_term("reorient_command")
        self.fk = ApexHandFK(device=self.device)

        self.action_dim = len(APEX_ACTIVE_JOINTS)
        self.num_all_joints = len(self.fk.joint_names)
        self.state_dim = 2 * self.num_all_joints + 18
        self.delta_dim = 2 * self.num_all_joints + 12

        # Map robot joint order <-> ApexHandFK joint order if ever different.
        fk_idx = {name: i for i, name in enumerate(self.fk.joint_names)}
        self._robot_to_fk_q = torch.tensor([fk_idx[name] for name in self.robot.joint_names], dtype=torch.long, device=self.device)
        self._fk_order_same = list(self.robot.joint_names) == list(self.fk.joint_names)

        self.active_in_all = torch.tensor(ACTIVE_IN_ALL_INDICES, dtype=torch.long, device=self.device)
        self.lower = torch.as_tensor(APEX_ACTIVE_LOWER, dtype=torch.float32, device=self.device)
        self.upper = torch.as_tensor(APEX_ACTIVE_UPPER, dtype=torch.float32, device=self.device)
        self.center = torch.as_tensor(CUBE_GRASP_TARGET, dtype=torch.float32, device=self.device).clamp(self.lower, self.upper)
        active_ids_in_robot, _ = self.robot.find_joints(APEX_ACTIVE_JOINTS, preserve_order=True)
        self.default_q16 = self.robot.data.default_joint_pos[0, active_ids_in_robot].clone()
        self.nominal_palm_pos = torch.tensor(CUBE_NOMINAL_PALM_POS, dtype=torch.float32, device=self.device)

        act_term = env.action_manager.get_term("joint_pos")
        self.action_scale = float(act_term.cfg.action_scale)
        self.ema_alpha = float(act_term.cfg.alpha)
        self.dt = float(env.step_dt)
        self.max_step = float(act_term.cfg.max_speed_rad_s) * self.dt
        self.warmup_steps = int(act_term._warmup_steps)

        self.success_threshold_rad = float(self.cmd.cfg.success_threshold_rad)
        self.success_hold_steps = int(self.cmd.cfg.success_hold_steps)
        self.goal_switch_delay = int(self.cmd.cfg.goal_switch_delay)
        self.max_episode_steps = max(float(env.max_episode_length), 1.0)

        self._rew_weights = {
            name: float(env.reward_manager.get_term_cfg(name).weight)
            for name in env.reward_manager._term_names
        }
        cage_p = env.reward_manager.get_term_cfg("cage_escape").params
        self.cage_margin = float(cage_p.get("margin", 0.01))
        self.cage_up_margin = float(cage_p.get("up_margin", 0.03))
        self.cage_up_axis = int(cage_p.get("up_axis", 0))
        self.max_outside = int(cage_p.get("max_outside_steps", 25))
        self.cage_drop_scale = float(cage_p.get("drop_scale", 4.0))
        self.cage_decay = float(cage_p.get("counter_decay_rate", 0.5))
        self.cage_max_count = float(cage_p.get("max_count", 37.5))

        align_p = env.reward_manager.get_term_cfg("orientation_alignment").params
        self.align_bound = float(align_p.get("bound", 0.20))
        self.align_margin = float(align_p.get("margin", math.pi))

        ctrl_ids = self.robot.indexing.ctrl_ids.long()
        model = env.sim.model
        gainprm = env.sim.get_default_field("actuator_gainprm")
        biasprm = env.sim.get_default_field("actuator_biasprm")
        self.kp_default = (gainprm[ctrl_ids, 0] if gainprm.ndim == 2 else gainprm[0, ctrl_ids, 0]).float().to(self.device)
        self.kd_default = (biasprm[ctrl_ids, 2] if biasprm.ndim == 2 else biasprm[0, ctrl_ids, 2]).float().to(self.device)
        fr = model.actuator_forcerange
        fr = fr[:, ctrl_ids, :] if fr.ndim == 3 else fr[ctrl_ids, :]
        if fr.ndim == 3:
            fr = fr[0]
        self.force_lower = fr[:, 0].float().to(self.device)
        self.force_upper = fr[:, 1].float().to(self.device)
        self.nominal_limits = torch.maximum(self.force_lower.abs(), self.force_upper.abs()).clamp_min(1e-4)

        palm_ids, _ = self.robot.find_bodies(("right_palm_link",))
        self.palm_body_id = int(palm_ids[0])
        self.refresh_frame()

        self.xi = self._read_xi()
        self.contact_dim = self.contact().shape[-1]
        self.aux_dim = self.auxiliary().shape[-1]
        self.dist_dim = self.disturbance(self.auxiliary()).shape[-1]
        self.dynamics_dim = self.state_dim + self.xi.shape[-1] + self.dist_dim
        self.obs_dim = env.observation_manager.group_obs_dim["policy"][0]
        self.critic_dim = env.observation_manager.group_obs_dim["critic"][0]
        self.context_dim = self.critic_dim + self.xi.shape[-1]
        self.reward_snapshot: dict | None = None

        self._history_len = 3
        self._frame_slices = (self.action_dim, self.action_dim, 3, 6, self.action_dim)
        self._flat_slices = tuple(self._history_len * d for d in self._frame_slices)

        self._mem_dims = {
            "c1": self.action_dim,
            "c2": self.action_dim,
            "a1": self.action_dim,
            "a2": self.action_dim,
            "goal": 9,
            "hold": 1,
            "goal_timer": 1,
            "window": 1,
            "window_timer": 1,
            "reward_hold": 1,
            "reward_snapshot": 1,
            "within": 1,
            "cage": 1,
            "prev_err": 1,
            "age": 1,
            "count": 1,
        }

    def delta_error_floor(self) -> torch.Tensor:
        return torch.tensor(
            [0.003] * self.num_all_joints
            + [0.05] * self.num_all_joints
            + [0.001] * 3
            + [0.005] * 3
            + [0.02] * 3
            + [0.05] * 3,
            device=self.device,
        )

    def _unpack(self, x: torch.Tensor):
        q, qd, p, r, v, w = x.split((self.num_all_joints, self.num_all_joints, 3, 9, 3, 3), dim=-1)
        return q, qd, p, r.reshape(*r.shape[:-1], 3, 3), v, w

    def _pack(self, q, qd, p, r, v, w) -> torch.Tensor:
        return torch.cat((q, qd, p, r.flatten(-2), v, w), dim=-1)

    def integrate(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        q, qd, p, r, v, w = self._unpack(x)
        dq, dqd, dp, dr, dv, dw = delta.split((self.num_all_joints, self.num_all_joints, 3, 3, 3, 3), dim=-1)
        return self._pack(q + dq, qd + dqd, p + dp, mm(r, so3_exp(dr)), v + dv, w + dw)

    def difference(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        q, qd, p, r, v, w = self._unpack(x)
        qt, qdt, pt, rt, vt, wt = self._unpack(target)
        return torch.cat((qt - q, qdt - qd, pt - p, so3_log(mm(r.transpose(-1, -2), rt)), vt - v, wt - w), dim=-1)

    def refresh_frame(self) -> None:
        self.palm_pos = self.robot.data.body_link_pos_w[:, self.palm_body_id].clone()
        self.palm_rot = quat_to_mat(self.robot.data.body_link_quat_w[:, self.palm_body_id])

    def state(self) -> torch.Tensor:
        d = self.env.sim.data
        q = d.qpos[:, self.robot.indexing.joint_q_adr.long()].clone()
        qd = d.qvel[:, self.robot.indexing.joint_v_adr.long()].clone()
        if not self._fk_order_same:
            q_fk = torch.empty_like(q)
            qd_fk = torch.empty_like(qd)
            q_fk[:, self._robot_to_fk_q] = q
            qd_fk[:, self._robot_to_fk_q] = qd
            q, qd = q_fk, qd_fk
        fq = self.obj.indexing.free_joint_q_adr.long()
        fv = self.obj.indexing.free_joint_v_adr.long()
        obj_q = d.qpos[:, fq]
        obj_v = d.qvel[:, fv]
        r = quat_to_mat(obj_q[:, 3:7])
        inv = self.palm_rot.transpose(-1, -2)
        return self._pack(
            q, qd, mv(inv, obj_q[:, :3] - self.palm_pos), mm(inv, r), mv(inv, obj_v[:, :3]), mv(inv, mv(r, obj_v[:, 3:6]))
        )

    def contact(self) -> torch.Tensor:
        tips = five_finger_contact_binary(self.env, "tip_object_contact")
        palm = (self.env.scene["palm_proximal_contact"].data.found > 0).any(dim=-1, keepdim=True).float()
        distal = (self.env.scene["distal_object_contact"].data.found > 0).any(dim=-1, keepdim=True).float()
        collision = (self.env.scene["finger_collision"].data.found > 0).float().flatten(1)
        return torch.cat((tips, palm, distal, collision), dim=-1)

    def _read_xi(self) -> torch.Tensor:
        dr_6 = dr_summary_privileged(
            self.env,
            SceneEntityCfg("robot"),
            SceneEntityCfg("object", body_names=("cube",), geom_names=("cube",)),
        )
        model = self.env.sim.model
        act_ids = self.robot.indexing.ctrl_ids.long()
        n = self.env.num_envs
        env_a, act_a = torch.meshgrid(torch.arange(n, device=self.device), act_ids, indexing="ij")
        kp_cur = model.actuator_gainprm[env_a, act_a, 0] if model.actuator_gainprm.ndim == 3 else model.actuator_gainprm[act_a, 0]
        kd_cur = model.actuator_biasprm[env_a, act_a, 2] if model.actuator_biasprm.ndim == 3 else model.actuator_biasprm[act_a, 2]
        return torch.cat(
            (dr_6, kp_cur / self.kp_default.unsqueeze(0).clamp_min(1e-8), kd_cur / self.kd_default.unsqueeze(0).clamp(max=-1e-8)),
            dim=-1,
        )

    def context(self) -> torch.Tensor:
        return self.xi

    def auxiliary(self) -> torch.Tensor:
        return torch.cat((self.palm_pos, self.palm_rot.flatten(1)), dim=-1).clone()

    def disturbance(self, auxiliary: torch.Tensor) -> torch.Tensor:
        return auxiliary[:, :0]

    def memory(self) -> dict[str, torch.Tensor]:
        act = self.env.action_manager.get_term("joint_pos")
        hf = self.env.reward_manager.get_term_cfg("action_hf").func
        c1 = act.processed_action.clone()
        c2 = hf._c2.clone() if getattr(hf, "_c2", None) is not None else c1.clone()
        cage = getattr(self.env, "_cage_penalty_counter", torch.zeros(self.env.num_envs, device=self.device))
        goal_l = mm(self.palm_rot.transpose(-1, -2), quat_to_mat(self.cmd.goal_quat)).flatten(-2)
        scalar = lambda t: t.float().unsqueeze(-1).clone()
        return {
            "c1": c1,
            "c2": c2,
            "a1": self.env.action_manager.action.clone(),
            "a2": self.env.action_manager.prev_action.clone(),
            "goal": goal_l,
            "hold": scalar(self.cmd.hold_counter),
            "goal_timer": scalar(self.cmd.goal_timer),
            "window": scalar(self.cmd.in_success_window),
            "window_timer": scalar(self.cmd.window_timer),
            "reward_hold": scalar(self.cmd.reward_hold_counter),
            "reward_snapshot": scalar(self.cmd.reward_hold_counter_snapshot),
            "within": scalar(self.cmd.within_threshold),
            "cage": scalar(cage),
            "prev_err": self.cmd.prev_ori_err.unsqueeze(-1).clone(),
            "age": scalar(self.env.episode_length_buf),
            "count": scalar(self.cmd.goal_reach_count),
        }

    def flatten_memory(self, memory: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([memory[k] for k in self._mem_dims], dim=-1)

    def unflatten_memory(self, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        return dict(zip(self._mem_dims, tensor.split(tuple(self._mem_dims.values()), dim=-1)))

    def executed_target(self) -> torch.Tensor:
        u = self.env.action_manager.get_term("joint_pos")._targets
        bias = self.robot.data.encoder_bias[:, self.robot.indexing.ctrl_ids] if hasattr(self.robot.data, "encoder_bias") else 0.0
        return (u - bias).clamp(self.lower, self.upper)

    def control_target(self, action, memory, encoder_bias):
        bias16 = encoder_bias[..., self.active_in_all] if encoder_bias.shape[-1] == self.num_all_joints else encoder_bias
        return absolute_ema_target(
            action,
            memory["c1"],
            self.center,
            self.lower,
            self.upper,
            bias16,
            action_scale=self.action_scale,
            ema_alpha=self.ema_alpha,
            max_step=self.max_step,
            age=memory["age"].squeeze(-1),
            warmup_steps=self.warmup_steps,
        )

    def pd_torque(self, x, u, simulator_context, memory=None):
        del memory
        q, qd, *_ = self._unpack(x)
        q16 = q[..., self.active_in_all]
        qd16 = qd[..., self.active_in_all]
        kp = self.kp_default * simulator_context[..., 6 : 6 + self.action_dim]
        kd = self.kd_default * simulator_context[..., 6 + self.action_dim :]
        return apex_pd_torque(q16, qd16, u, kp, kd, self.force_lower, self.force_upper)

    def dynamics_features(self, x, simulator_context, disturbance):
        return torch.cat((x, simulator_context, disturbance), dim=-1)

    def _cage(
        self,
        p: torch.Tensor,
        counter: torch.Tensor,
        body_pos: torch.Tensor,
        *,
        soft: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        points = body_pos[..., self.fk.cage_body_ids, :]
        lo = points.amin(dim=-2) - self.cage_margin
        hi = points.amax(dim=-2) + self.cage_margin
        hi[:, self.cage_up_axis] = points[..., self.cage_up_axis].amax(dim=-1) + self.cage_up_margin
        if soft:
            signed = torch.maximum(lo - p, p - hi).amax(dim=-1, keepdim=True)
            outside = torch.sigmoid(signed / 0.002)
        else:
            outside = ((p < lo) | (p > hi)).any(dim=-1, keepdim=True).to(p.dtype)
        next_counter = (
            outside * (counter + 1.0) + (1.0 - outside) * (counter - self.cage_decay).clamp_min(0.0)
        ).clamp_max(self.cage_max_count)
        esc = outside * next_counter / max(float(self.max_outside), 1.0) * self.cage_drop_scale
        return esc.squeeze(-1), next_counter

    def rewards(self, x1, memory, action, ctrl_state, contact, torque, *, soft=True):
        q, qd, p, r, v, _ = self._unpack(x1)
        q16 = q[..., self.active_in_all]
        fk_out = self.fk.forward_with_vel(q, qd)

        goal_r = memory["goal"].reshape(-1, 3, 3)
        err = angle_error_mat(r, goal_r)
        align = torch.clamp(1.0 - torch.clamp(err - self.align_bound, min=0.0) / max(self.align_margin, 1e-6), min=0.0)
        esc, next_cage = self._cage(p, memory["cage"], fk_out["body_pos"], soft=soft)

        w = self._rew_weights
        terms: dict[str, torch.Tensor] = {
            "orientation_alignment": w["orientation_alignment"] * align,
            "hold_escalation": w["hold_escalation"]
            * (memory["window"] * memory["within"] * memory["reward_snapshot"]).squeeze(-1),
            "palm_detach": w["palm_detach"] * (1.0 - contact[..., 5]) * contact[..., 6],
            "tip_slide": w["tip_slide"]
            * (torch.linalg.vector_norm(fk_out["tip_vel"] - v.unsqueeze(-2), dim=-1) * contact[..., :5]).sum(dim=-1),
            "cage_escape": w["cage_escape"] * esc,
            "hand_pose": w["hand_pose"] * (q16 - self.default_q16).square().sum(dim=-1),
            "action_hf": w["action_hf"]
            * (ctrl_state - 2.0 * memory["c1"] + memory["c2"]).square().sum(dim=-1)
            * (memory["age"].squeeze(-1) >= 2).float(),
            "torque": w["torque"] * (torque / self.nominal_limits).square().sum(dim=-1),
            "finger_collision": w["finger_collision"] * contact[..., 7:].sum(dim=-1),
        }
        if "orientation_progress" in w and w["orientation_progress"] != 0.0:
            progress = (memory["prev_err"].squeeze(-1) - err).clamp(-0.6, 0.6)
            terms["orientation_progress"] = w["orientation_progress"] * progress

        scaled = {k: val * self.dt for k, val in terms.items()}
        return sum(scaled.values()), next_cage, scaled

    def termination(self, x1, memory):
        del x1
        return torch.sigmoid((memory["cage"].squeeze(-1) - float(self.max_outside) + 0.5) / 0.25)

    def command_step(self, x1, memory, next_goal=None, *, soft=True):
        r = self._unpack(x1)[3]
        err = angle_error_mat(r, memory["goal"].reshape(-1, 3, 3)).unsqueeze(-1)
        within = (
            torch.sigmoid((self.success_threshold_rad - err) / 0.02)
            if soft
            else (err < self.success_threshold_rad).to(x1.dtype)
        )
        window = memory["window"]
        approaching = 1.0 - window
        hold = approaching * within * (memory["hold"] + 1.0) + window * memory["hold"]
        succ = approaching * (
            torch.sigmoid((hold - self.success_hold_steps + 0.5) / 0.25)
            if soft
            else (hold >= self.success_hold_steps).to(x1.dtype)
        )
        window = window + (1.0 - window) * succ
        timer = (1.0 - succ) * memory["window_timer"] + window
        reward_hold = (1.0 - succ) * (memory["reward_hold"] + window * within)
        switch = window * (
            torch.sigmoid((timer - self.goal_switch_delay + 0.5) / 0.25)
            if soft
            else (timer >= self.goal_switch_delay).to(x1.dtype)
        )
        if next_goal is None:
            next_goal = quat_to_mat(random_quat_uniform(x1.shape[0], x1.device))
        out = dict(memory)
        out["goal"] = torch.where(switch > 0.5, next_goal.flatten(-2), memory["goal"])
        out.update(
            hold=(1.0 - switch) * (1.0 - succ) * hold,
            goal_timer=(1.0 - switch) * (memory["goal_timer"] + 1.0),
            window=(1.0 - switch) * window,
            window_timer=(1.0 - switch) * timer,
            reward_hold=(1.0 - switch) * reward_hold,
            reward_snapshot=reward_hold,
            within=within,
            prev_err=err,
            count=memory["count"] + succ,
        )
        return out

    def advance_memory(self, x1, memory, action, ctrl_state, aux_counter, next_goal=None, *, soft=True):
        out = self.command_step(x1, memory, next_goal, soft=soft)
        out.update(
            c1=ctrl_state,
            c2=memory["c1"],
            a1=action,
            a2=memory["a1"],
            cage=aux_counter,
            age=memory["age"] + 1.0,
        )
        return out

    def history_from_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [part.reshape(*part.shape[:-1], self._history_len, d) for part, d in zip(obs.split(self._flat_slices, dim=-1), self._frame_slices)],
            dim=-1,
        )

    def flatten_history(self, history: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [part.flatten(-2) for part in history.split(self._frame_slices, dim=-1)],
            dim=-1,
        )

    def policy_observation(self, x, memory, auxiliary, *, noisy=True):
        del auxiliary
        q, _, p, r, _, _ = self._unpack(x)
        q16 = q[..., self.active_in_all]
        span = (self.upper - self.lower).clamp_min(1e-6)
        qn_clean = 2.0 * (q16 - self.lower) / span - 1.0
        tn = 2.0 * (memory["c1"] - self.lower) / span - 1.0
        q_err = qn_clean - tn
        goal_r = memory["goal"].reshape(-1, 3, 3)
        ori_err = mat_to_rot6d(mm(r, goal_r.transpose(-1, -2)))
        qn = qn_clean
        pn = p
        if noisy:
            qn = qn + torch.empty_like(qn).uniform_(-0.04, 0.04)
            pn = pn + torch.empty_like(pn).uniform_(-0.006, 0.006)
            ori_err = ori_err + torch.empty_like(ori_err).uniform_(-0.04, 0.04)
        return torch.cat((qn, q_err, pn, ori_err, memory["a1"]), dim=-1)

    def failure_context(self, x, memory, auxiliary, simulator_context):
        del auxiliary
        q, qd, p, r, v, w = self._unpack(x)
        q16 = q[..., self.active_in_all]
        qd16 = qd[..., self.active_in_all] * 0.15
        span = (self.upper - self.lower).clamp_min(1e-6)
        qn = 2.0 * (q16 - self.lower) / span - 1.0
        tn = 2.0 * (memory["c1"] - self.lower) / span - 1.0
        q_err = qn - tn
        goal_r = memory["goal"].reshape(-1, 3, 3)
        ori_err = mat_to_rot6d(mm(r, goal_r.transpose(-1, -2)))
        q_rel = q16 - self.default_q16
        fk_out = self.fk.forward_with_vel(q, qd)
        tips_scaled = fk_out["tip_pos"].reshape(x.shape[0], -1) * 5.0
        state_prog = torch.cat(
            (
                memory["hold"] / max(float(self.success_hold_steps), 1.0),
                memory["window_timer"] / max(float(self.goal_switch_delay), 1.0),
                memory["age"] / self.max_episode_steps,
                memory["count"],
            ),
            dim=-1,
        )
        cage_prog = (memory["cage"] / max(float(self.max_outside), 1.0)).clamp(max=1.0)
        dr_6 = simulator_context[..., :6]
        critic_frame = torch.cat(
            (qn, q_err, p, ori_err, memory["a1"], q_rel, qd16, tips_scaled, v, w, state_prog, cage_prog, dr_6),
            dim=-1,
        )
        return torch.cat((critic_frame, simulator_context), dim=-1)

    def critic_observation(self, failure_context):
        return failure_context

    def attach_capture(self) -> None:
        env = self.env
        self._orig_reward = env.reward_manager.compute

        def _capture_reward(dt: float):
            physics = self.state()
            contact = self.contact().clone()
            torque = (
                self.robot.data.actuator_force[:, self.robot.indexing.ctrl_ids].clone()
                if self.robot.data.actuator_force.shape[-1] != self.action_dim
                else self.robot.data.actuator_force.clone()
            )
            nan = env.termination_manager.get_term("nan_guard").clone()
            drop = env.termination_manager.terminated.clone()
            res = self._orig_reward(dt)
            scale = dt if getattr(env.reward_manager, "_scale_by_dt", True) else 1.0
            terms = {
                name: env.reward_manager._step_reward[:, j].clone() * scale
                for j, name in enumerate(env.reward_manager._term_names)
            }
            self.reward_snapshot = {
                "physics": physics,
                "contact": contact,
                "torque": torque,
                "nan": nan,
                "drop": drop,
                "reward": res.clone(),
                "terms": terms,
            }
            return res

        env.reward_manager.compute = _capture_reward

    def detach_capture(self) -> None:
        if hasattr(self, "_orig_reward"):
            self.env.reward_manager.compute = self._orig_reward
