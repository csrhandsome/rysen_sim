"""Differentiable TaskAdapter for Rysen APEX Single-Axis Rubik Face Turn."""

from __future__ import annotations

import math

import torch
from mjlab.managers import SceneEntityCfg

from ...assets.hand import APEX_ACTIVE_JOINTS, APEX_ACTIVE_LOWER, APEX_ACTIVE_UPPER, ACTIVE_IN_ALL_INDICES
from ...common.controllers import absolute_ema_target, apex_pd_torque
from ...common.observations import dr_summary_privileged
from ...common.rotations import angle_error_mat, mat_to_rot6d, mm, mv, quat_to_mat, so3_exp, so3_log
from ...motion.retarget import ApexHandFK
from ...rl.supermimic.task_adapter import TaskAdapter
from .mdp import RUBIK_GRASP_TARGET


class ApexRubikTurnAdapter(TaskAdapter):
    """SuperMimic TaskAdapter with internal Rubik ``face_hinge`` state & velocity."""

    def __init__(self, env) -> None:
        self.env = env
        self.device = torch.device(env.device)
        self.robot = env.scene["robot"]
        self.obj = env.scene["object"]
        self.cmd = env.command_manager.get_term("rubik_command")
        self.fk = ApexHandFK(device=self.device)

        self.action_dim = len(APEX_ACTIVE_JOINTS)
        self.num_all_joints = len(self.fk.joint_names)
        # state = [q_21, qd_21, base_pos(3), base_rot(9), base_linvel(3), base_angvel(3), hinge_pos(1), hinge_vel(1)] = 62
        self.state_dim = 2 * self.num_all_joints + 20
        self.delta_dim = 2 * self.num_all_joints + 14

        self.active_in_all = torch.tensor(ACTIVE_IN_ALL_INDICES, dtype=torch.long, device=self.device)
        self.lower = torch.as_tensor(APEX_ACTIVE_LOWER, dtype=torch.float32, device=self.device)
        self.upper = torch.as_tensor(APEX_ACTIVE_UPPER, dtype=torch.float32, device=self.device)
        self.center = torch.as_tensor(RUBIK_GRASP_TARGET, dtype=torch.float32, device=self.device).clamp(self.lower, self.upper)
        self.nominal_palm_pos = torch.tensor([0.060, 0.005, 0.105], dtype=torch.float32, device=self.device)

        act_term = env.action_manager.get_term("joint_pos")
        self.action_scale = float(act_term.cfg.action_scale)
        self.ema_alpha = float(act_term.cfg.alpha)
        self.dt = float(env.step_dt)
        self.max_step = float(act_term.cfg.max_speed_rad_s) * self.dt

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
        h_ids, _ = self.obj.find_joints(("face_hinge",))
        self.hinge_q_adr = int(self.obj.indexing.joint_q_adr[h_ids[0]].item())
        self.hinge_v_adr = int(self.obj.indexing.joint_v_adr[h_ids[0]].item())
        self.refresh_frame()

        self.xi = self._read_xi()
        self.contact_dim = self.contact().shape[-1]
        self.aux_dim = self.auxiliary().shape[-1]
        self.dist_dim = self.disturbance(self.auxiliary()).shape[-1]
        self.dynamics_dim = self.state_dim + self.xi.shape[-1] + self.dist_dim
        self.obs_dim = env.observation_manager.group_obs_dim["policy"][0]
        self.critic_dim = env.observation_manager.group_obs_dim["critic"][0]
        self.context_dim = self.critic_dim + 1 + self.xi.shape[-1]
        self.reward_snapshot: dict | None = None

        self._mem_dims = {
            "c1": self.action_dim,
            "a1": self.action_dim,
            "a2": self.action_dim,
            "target_angle": 1,
            "target_delta": 1,
            "prev_err": 1,
            "base_goal": 9,
            "hold": 1,
            "age": 1,
        }

    def delta_error_floor(self) -> torch.Tensor:
        return torch.tensor(
            [0.003] * self.num_all_joints
            + [0.05] * self.num_all_joints
            + [0.001] * 3
            + [0.005] * 3
            + [0.02] * 3
            + [0.05] * 3
            + [0.005, 0.05],
            device=self.device,
        )

    def _unpack(self, x: torch.Tensor):
        q, qd, p, r, v, w, h, hd = x.split((self.num_all_joints, self.num_all_joints, 3, 9, 3, 3, 1, 1), dim=-1)
        return q, qd, p, r.reshape(*r.shape[:-1], 3, 3), v, w, h, hd

    def _pack(self, q, qd, p, r, v, w, h, hd) -> torch.Tensor:
        return torch.cat((q, qd, p, r.flatten(-2), v, w, h, hd), dim=-1)

    def integrate(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        q, qd, p, r, v, w, h, hd = self._unpack(x)
        dq, dqd, dp, dr, dv, dw, dh, dhd = delta.split((self.num_all_joints, self.num_all_joints, 3, 3, 3, 3, 1, 1), dim=-1)
        return self._pack(q + dq, qd + dqd, p + dp, mm(r, so3_exp(dr)), v + dv, w + dw, h + dh, hd + dhd)

    def difference(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        q, qd, p, r, v, w, h, hd = self._unpack(x)
        qt, qdt, pt, rt, vt, wt, ht, hdt = self._unpack(target)
        return torch.cat((qt - q, qdt - qd, pt - p, so3_log(mm(r.transpose(-1, -2), rt)), vt - v, wt - w, ht - h, hdt - hd), dim=-1)

    def refresh_frame(self) -> None:
        self.palm_pos = self.robot.data.body_link_pos_w[:, self.palm_body_id].clone()
        self.palm_rot = quat_to_mat(self.robot.data.body_link_quat_w[:, self.palm_body_id])

    def state(self) -> torch.Tensor:
        d = self.env.sim.data
        q = d.qpos[:, self.robot.indexing.joint_q_adr.long()].clone()
        qd = d.qvel[:, self.robot.indexing.joint_v_adr.long()].clone()
        fq = self.obj.indexing.free_joint_q_adr.long()
        fv = self.obj.indexing.free_joint_v_adr.long()
        obj_q = d.qpos[:, fq]
        obj_v = d.qvel[:, fv]
        r = quat_to_mat(obj_q[:, 3:7])
        inv = self.palm_rot.transpose(-1, -2)
        h = d.qpos[:, self.hinge_q_adr : self.hinge_q_adr + 1].clone()
        hd = d.qvel[:, self.hinge_v_adr : self.hinge_v_adr + 1].clone()
        return self._pack(
            q, qd, mv(inv, obj_q[:, :3] - self.palm_pos), mm(inv, r), mv(inv, obj_v[:, :3]), mv(inv, mv(r, obj_v[:, 3:6])), h, hd
        )

    def contact(self) -> torch.Tensor:
        base_c = (self.env.scene["base_layer_contact"].data.found > 0).any(dim=-1, keepdim=True).float()
        top_c = (self.env.scene["top_layer_contact"].data.found > 0).any(dim=-1, keepdim=True).float()
        self_c = (self.env.scene["finger_collision"].data.found > 0).float()
        return torch.cat((base_c, top_c, self_c), dim=-1)

    def _read_xi(self) -> torch.Tensor:
        dr_6 = dr_summary_privileged(self.env, SceneEntityCfg("robot"), SceneEntityCfg("object"))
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
        return torch.cat(
            (self.palm_pos, self.palm_rot.flatten(1), self.robot.data.body_external_wrench.flatten(1), self.obj.data.body_external_wrench.flatten(1)),
            dim=-1,
        ).clone()

    def disturbance(self, auxiliary: torch.Tensor) -> torch.Tensor:
        return auxiliary[:, 12:]

    def memory(self) -> dict[str, torch.Tensor]:
        act = self.env.action_manager.get_term("joint_pos")
        base_goal_l = mm(self.palm_rot.transpose(-1, -2), quat_to_mat(self.cmd.base_goal_quat)).flatten(-2)
        return {
            "c1": act.processed_action.clone(),
            "a1": self.env.action_manager.action.clone(),
            "a2": self.env.action_manager.prev_action.clone(),
            "target_angle": self.cmd.target_angle.unsqueeze(-1).clone(),
            "target_delta": self.cmd.target_delta.unsqueeze(-1).clone(),
            "prev_err": self.cmd.prev_abs_err.unsqueeze(-1).clone(),
            "base_goal": base_goal_l,
            "hold": self.cmd.hold_counter.float().unsqueeze(-1).clone(),
            "age": self.env.episode_length_buf.float().unsqueeze(-1).clone(),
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

    def rewards(self, x1, memory, action, ctrl_state, contact, torque, *, soft=True):
        del ctrl_state
        _, _, p, r, _, _, h, _ = self._unpack(x1)
        err = (h.squeeze(-1) - memory["target_angle"].squeeze(-1)).abs()
        align = 0.5 * torch.exp(-3.0 * err) + 0.5 * torch.exp(-8.0 * err)
        pos_err = (p - self.nominal_palm_pos).norm(dim=-1)
        ori_err = angle_error_mat(r, memory["base_goal"].reshape(-1, 3, 3))
        base_drift = pos_err + 0.1 * ori_err

        within = torch.sigmoid((0.25 - err) / 0.02) if soft else (err < 0.25).float()
        hold = within * (memory["hold"].squeeze(-1) + 1.0)
        succ = torch.sigmoid((hold - 5.0 + 0.5) / 0.25) if soft else (hold >= 5.0).float()
        progress = (memory["prev_err"].squeeze(-1) - err).clamp(-0.6, 0.6)
        drop_prob = self.termination(x1, memory)

        terms = {
            "face_progress": 500.0 * progress,
            "face_angle": 25.0 * align,
            "turn_success": 3000.0 * succ,
            "base_drift": -1.2 * base_drift,
            "drop_penalty": -250.0 * drop_prob,
            "action_rate": -0.0002 * ((action - memory["a1"]).square() + (action - 2.0 * memory["a1"] + memory["a2"]).square()).sum(dim=-1),
            "torque": -0.005 * (torque / self.nominal_limits).square().sum(dim=-1),
            "finger_collision": -0.02 * contact[..., 2:].sum(dim=-1),
        }
        scaled = {k: v * self.dt for k, v in terms.items()}
        return sum(scaled.values()), hold.unsqueeze(-1), scaled

    def termination(self, x1, memory):
        del memory
        _, _, p, *_ = self._unpack(x1)
        dist = (p - self.nominal_palm_pos).norm(dim=-1)
        d1 = torch.sigmoid((dist - 0.095) / 0.005)
        d2 = torch.sigmoid((-0.02 - p[:, 0]) / 0.005)
        return 1.0 - (1.0 - d1) * (1.0 - d2)

    def command_step(self, x1, memory, next_goal=None, *, soft=True):
        del next_goal
        h = self._unpack(x1)[6].squeeze(-1)
        err = (h - memory["target_angle"].squeeze(-1)).abs()
        within = torch.sigmoid((0.25 - err) / 0.02) if soft else (err < 0.25).float()
        hold = within * (memory["hold"].squeeze(-1) + 1.0)
        succ = (hold >= 5.0).float()
        out = dict(memory)
        out["hold"] = ((1.0 - succ) * hold).unsqueeze(-1)
        out["prev_err"] = err.unsqueeze(-1)
        return out

    def advance_memory(self, x1, memory, action, ctrl_state, aux_counter, next_goal=None, *, soft=True):
        del aux_counter
        out = self.command_step(x1, memory, next_goal, soft=soft)
        out.update(c1=ctrl_state, a1=action, a2=memory["a1"], age=memory["age"] + 1.0)
        return out

    def _obs_parts(self, x, memory, noisy: bool):
        q, qd, p, r, v, w, h, hd = self._unpack(x)
        q16 = q[..., self.active_in_all]
        qd16 = qd[..., self.active_in_all] * 0.15
        span = (self.upper - self.lower).clamp_min(1e-6)
        qn = 2.0 * (q16 - self.lower) / span - 1.0
        tn = 2.0 * (memory["c1"] - self.lower) / span - 1.0
        base = torch.cat((p / 0.15, mat_to_rot6d(r)), dim=-1)
        hinge = torch.cat((torch.sin(h), torch.cos(h), hd * 0.2), dim=-1)
        err = h - memory["target_angle"]
        tgt = memory["target_delta"]
        cmd = torch.cat((torch.sin(tgt), torch.cos(tgt), torch.sin(err), torch.cos(err), err / math.pi), dim=-1)
        if noisy:
            qn = qn + torch.empty_like(qn).uniform_(-0.02, 0.02)
            qd16 = qd16 + torch.empty_like(qd16).uniform_(-0.05, 0.05)
            base = base + torch.empty_like(base).uniform_(-0.02, 0.02)
            hinge = hinge + torch.empty_like(hinge).uniform_(-0.03, 0.03)
        return qn, qd16, tn, base, torch.cat((v, w), dim=-1), hinge, cmd

    def policy_observation(self, x, memory, auxiliary, *, noisy=True):
        del auxiliary
        qn, qd16, tn, base, _, hinge, cmd = self._obs_parts(x, memory, noisy=noisy)
        return torch.cat((qn, qd16, tn, base, hinge, cmd, memory["a1"]), dim=-1)

    def failure_context(self, x, memory, auxiliary, simulator_context):
        del auxiliary
        qn, qd16, tn, base, vel, hinge, cmd = self._obs_parts(x, memory, noisy=False)
        critic_frame = torch.cat((qn, qd16, tn, base, vel, hinge, cmd, memory["a1"]), dim=-1)
        return torch.cat((critic_frame, memory["hold"] / 8.0, simulator_context), dim=-1)

    def critic_observation(self, failure_context):
        return failure_context[..., : self.critic_dim]

    def attach_capture(self) -> None:
        env = self.env
        self._orig_reward = env.reward_manager.compute

        def _capture_reward(dt: float):
            physics = self.state()
            contact = self.contact().clone()
            torque = self.robot.data.actuator_force[:, self.robot.indexing.ctrl_ids].clone() if self.robot.data.actuator_force.shape[-1] != self.action_dim else self.robot.data.actuator_force.clone()
            nan = env.termination_manager.get_term("nan_guard").clone()
            drop = env.termination_manager.terminated.clone()
            res = self._orig_reward(dt)
            self.reward_snapshot = {"physics": physics, "contact": contact, "torque": torque, "nan": nan, "drop": drop, "reward": res.clone()}
            return res

        env.reward_manager.compute = _capture_reward

    def detach_capture(self) -> None:
        if hasattr(self, "_orig_reward"):
            self.env.reward_manager.compute = self._orig_reward
