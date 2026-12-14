"""Differentiable TaskAdapter for Rysen APEX Pen Spin in SuperMimic."""

from __future__ import annotations

import math

import torch
from mjlab.managers import SceneEntityCfg

from ...assets.hand import APEX_ACTIVE_JOINTS, APEX_ACTIVE_LOWER, APEX_ACTIVE_UPPER, APEX_HAND_LINK_NAMES, ACTIVE_IN_ALL_INDICES
from ...common.controllers import apex_pd_torque, residual_ema_target
from ...common.observations import dr_summary_privileged
from ...common.rotations import mat_to_rot6d, mm, mv, quat_to_mat, so3_exp, so3_log
from ...motion.retarget import ApexHandFK
from ...rl.supermimic.task_adapter import TaskAdapter


class ApexPenSpinAdapter(TaskAdapter):
    """Bridges ``ManagerBasedRlEnv`` (Pen Spin) and ``SuperMimicRunner``."""

    def __init__(self, env) -> None:
        self.env = env
        self.device = torch.device(env.device)
        self.robot = env.scene["robot"]
        self.obj = env.scene["object"]
        self.motion = env.command_manager.get_term("motion")
        self.fk = ApexHandFK(device=self.device)

        self.action_dim = len(APEX_ACTIVE_JOINTS)  # 16
        self.num_all_joints = len(self.fk.joint_names)  # 21
        self.state_dim = 2 * self.num_all_joints + 18  # 60
        self.delta_dim = 2 * self.num_all_joints + 12  # 54

        self.active_in_all = torch.tensor(ACTIVE_IN_ALL_INDICES, dtype=torch.long, device=self.device)
        self.lower = torch.as_tensor(APEX_ACTIVE_LOWER, dtype=torch.float32, device=self.device)
        self.upper = torch.as_tensor(APEX_ACTIVE_UPPER, dtype=torch.float32, device=self.device)

        act_term = env.action_manager.get_term("joint_pos")
        self.residual_scale = float(act_term._scale) if isinstance(act_term._scale, (int, float)) else float(act_term._scale.reshape(-1)[0].item())
        self.residual_clip = float(act_term.cfg.residual_clip[1]) if act_term.cfg.residual_clip else 0.6
        self.ema_alpha = float(act_term.cfg.alpha)
        self.dt = float(env.step_dt)
        self.bound = float(self.motion.cfg.object_position_tanh_scale_m)
        self.axis_points = self.motion.axis_points.to(self.device)

        # Read actuator defaults (supports asymmetric pull-only limits).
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
        self.context_dim = self.critic_dim + self.action_dim + 1 + self.xi.shape[-1]
        self.reward_snapshot: dict | None = None

        self._mem_dims = {
            "c1": self.action_dim,
            "a1": self.action_dim,
            "a2": self.action_dim,
            "charge": self.action_dim,
            "time": 1,
            "start": 1,
            "end": 1,
            "age": 1,
            "f_lower": self.action_dim,
            "f_upper": self.action_dim,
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
        fq = self.obj.indexing.free_joint_q_adr.long()
        fv = self.obj.indexing.free_joint_v_adr.long()
        obj_q = d.qpos[:, fq]
        obj_v = d.qvel[:, fv]
        r = quat_to_mat(obj_q[:, 3:7])
        inv = self.palm_rot.transpose(-1, -2)
        return self._pack(
            q,
            qd,
            mv(inv, obj_q[:, :3] - self.palm_pos),
            mm(inv, r),
            mv(inv, obj_v[:, :3]),
            mv(inv, mv(r, obj_v[:, 3:6])),
        )

    def contact(self) -> torch.Tensor:
        from ...common.contacts import five_finger_contact_binary

        finger_c = five_finger_contact_binary(self.env, "pad_object_contact")
        self_c = (self.env.scene["finger_collision"].data.found > 0).float()
        return torch.cat((finger_c, self_c), dim=-1)

    def _read_xi(self) -> torch.Tensor:
        robot_cfg = SceneEntityCfg("robot")
        obj_cfg = SceneEntityCfg("object")
        dr_6 = dr_summary_privileged(self.env, robot_cfg, obj_cfg)
        model = self.env.sim.model
        act_ids = self.robot.indexing.ctrl_ids.long()
        n = self.env.num_envs
        env_a, act_a = torch.meshgrid(torch.arange(n, device=self.device), act_ids, indexing="ij")
        kp_cur = model.actuator_gainprm[env_a, act_a, 0] if model.actuator_gainprm.ndim == 3 else model.actuator_gainprm[act_a, 0]
        kd_cur = model.actuator_biasprm[env_a, act_a, 2] if model.actuator_biasprm.ndim == 3 else model.actuator_biasprm[act_a, 2]
        kp_ratio = kp_cur / self.kp_default.unsqueeze(0).clamp_min(1e-8)
        kd_ratio = kd_cur / self.kd_default.unsqueeze(0).clamp(max=-1e-8)
        return torch.cat((dr_6, kp_ratio, kd_ratio), dim=-1)

    def context(self) -> torch.Tensor:
        return self.xi

    def auxiliary(self) -> torch.Tensor:
        return torch.cat(
            (
                self.palm_pos,
                self.palm_rot.flatten(1),
                self.robot.data.body_external_wrench.flatten(1),
                self.obj.data.body_external_wrench.flatten(1),
            ),
            dim=-1,
        ).clone()

    def disturbance(self, auxiliary: torch.Tensor) -> torch.Tensor:
        return auxiliary[:, 12:]

    def memory(self) -> dict[str, torch.Tensor]:
        act = self.env.action_manager.get_term("joint_pos")
        overcurrent = self.env.reward_manager.get_term_cfg("overcurrent").func
        ctrl_ids = self.robot.indexing.ctrl_ids.long()
        fr = self.env.sim.model.actuator_forcerange
        if fr.ndim == 3:
            f_lo = fr[:, ctrl_ids, 0].expand(self.env.num_envs, -1).clone()
            f_hi = fr[:, ctrl_ids, 1].expand(self.env.num_envs, -1).clone()
        else:
            f_lo = fr[ctrl_ids, 0][None].expand(self.env.num_envs, -1).clone()
            f_hi = fr[ctrl_ids, 1][None].expand(self.env.num_envs, -1).clone()
        return {
            "c1": act.processed_action.clone(),
            "a1": self.env.action_manager.action.clone(),
            "a2": self.env.action_manager.prev_action.clone(),
            "charge": overcurrent._charge.clone(),
            "time": self.motion.time_steps.float().unsqueeze(-1).clone(),
            "start": self.motion.trajectory_starts.float().unsqueeze(-1).clone(),
            "end": self.motion.trajectory_ends.float().unsqueeze(-1).clone(),
            "age": self.env.episode_length_buf.float().unsqueeze(-1).clone(),
            "f_lower": f_lo,
            "f_upper": f_hi,
        }

    def flatten_memory(self, memory: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([memory[k] for k in self._mem_dims], dim=-1)

    def unflatten_memory(self, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        return dict(zip(self._mem_dims, tensor.split(tuple(self._mem_dims.values()), dim=-1)))

    def executed_target(self) -> torch.Tensor:
        return self.env.action_manager.get_term("joint_pos")._targets.clone()

    def _ref_at(self, memory: dict[str, torch.Tensor], offset: int = 0):
        idx = (
            (memory["start"] + (memory["time"] + offset).clamp_min(0))
            .minimum(memory["end"] - 1)
            .long()
            .squeeze(-1)
        )
        lib = self.motion.library
        return (
            lib.hand_ctrl[idx],
            lib.pen_pos[idx],
            quat_to_mat(lib.pen_quat[idx]),
            lib.pen_angvel[idx],
            lib.link_pos[idx],
            lib.contact_mask[idx],
            lib.phase[idx],
        )

    def control_target(
        self,
        action: torch.Tensor,
        memory: dict[str, torch.Tensor],
        encoder_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ref_ctrl = self._ref_at(memory, 0)[0]
        bias16 = encoder_bias[..., self.active_in_all] if encoder_bias.shape[-1] == self.num_all_joints else encoder_bias
        return residual_ema_target(
            action,
            memory["c1"],
            ref_ctrl,
            self.lower,
            self.upper,
            bias16,
            residual_scale=self.residual_scale,
            residual_clip=self.residual_clip,
            ema_alpha=self.ema_alpha,
        )

    def pd_torque(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        simulator_context: torch.Tensor,
        memory: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        q, qd, *_ = self._unpack(x)
        q16 = q[..., self.active_in_all]
        qd16 = qd[..., self.active_in_all]
        kp = self.kp_default * simulator_context[..., 6 : 6 + self.action_dim]
        kd = self.kd_default * simulator_context[..., 6 + self.action_dim :]
        f_lo = memory["f_lower"] if memory is not None else self.force_lower
        f_hi = memory["f_upper"] if memory is not None else self.force_upper
        return apex_pd_torque(q16, qd16, u, kp, kd, f_lo, f_hi)

    def dynamics_features(
        self,
        x: torch.Tensor,
        simulator_context: torch.Tensor,
        disturbance: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat((x, simulator_context, disturbance), dim=-1)

    def _axis_points(self, pos: torch.Tensor, rot: torch.Tensor, bounded: bool = False) -> torch.Tensor:
        off = rot[..., :, 0] * self.motion.cfg.axis_point_radius_m
        pts = torch.stack((pos + off, pos - off), dim=-2)
        return self.bound * torch.tanh(pts / self.bound) if bounded else pts

    def rewards(
        self,
        x1: torch.Tensor,
        memory: dict[str, torch.Tensor],
        action: torch.Tensor,
        ctrl_state: torch.Tensor,
        contact: torch.Tensor,
        torque: torch.Tensor,
        *,
        soft: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        del ctrl_state, soft
        q, _, p, r, _, w = self._unpack(x1)
        q16 = q[..., self.active_in_all]
        ref_ctrl, ref_p, ref_r, ref_w, ref_links, ref_contact, _ = self._ref_at(memory, 0)
        links = self.fk.forward(q16)["body_pos"]

        pt_err = (self._axis_points(p, r) - self._axis_points(ref_p, ref_r)).norm(dim=-1).mean(dim=-1)
        pos_err = (p - ref_p).norm(dim=-1)
        in_grasp = torch.sigmoid((0.045 - pos_err) / 0.008)

        ref_speed = ref_w.norm(dim=-1).clamp_min(1e-4)
        ref_dir = ref_w / ref_speed.unsqueeze(-1)
        proj_w = (w * ref_dir).sum(dim=-1)
        active = (ref_speed > 0.25).float()
        spin_rew = in_grasp * (active * torch.exp(-((proj_w - ref_speed) / 4.0).square()) + (1.0 - active) * torch.exp(-0.2 * proj_w.square()))

        pred_c5 = contact[..., :5]
        c_agree = 1.0 - (pred_c5 - ref_contact).abs().mean(dim=-1)
        c_multi = torch.sigmoid((pred_c5.sum(dim=-1) - 1.5) / 0.25)
        contact_rew = 0.6 * c_agree + 0.4 * c_multi

        limits = torch.maximum(memory["f_lower"].abs(), memory["f_upper"].abs()).clamp_min(1e-4)
        load = (torque.abs() / limits).clamp(max=1.0)
        charge = (memory["charge"] + self.dt * (load - memory["charge"] / 2.0)).clamp(0.0, 1.0)
        span = (self.upper - self.lower).clamp_min(1e-6)

        terms = {
            "object_pos": 2.0 * torch.exp(-(pos_err / 0.05).square()),
            "object_rot": 8.0 * torch.exp(-(pt_err / 0.04).square()),
            "link_pos": torch.exp(-((links - ref_links).norm(dim=-1) / 0.025).square()).mean(dim=-1),
            "joint_pos": torch.exp(-((q16 - ref_ctrl).abs() / span / 0.12).square()).mean(dim=-1),
            "spin_progress": 2.0 * spin_rew,
            "contact_tracking": 1.0 * contact_rew,
            "action_rate": -0.08 * ((action - memory["a1"]).square() + (action - 2.0 * memory["a1"] + memory["a2"]).square()).sum(dim=-1),
            "torque": -0.5 * (torque / self.nominal_limits).square().sum(dim=-1),
            "overcurrent": -2.0 * (charge - 0.8).clamp_min(0.0).sum(dim=-1) / 0.2,
            "finger_collision": -0.5 * contact[..., 5:].sum(dim=-1),
        }
        scaled = {k: v * self.dt for k, v in terms.items()}
        return sum(scaled.values()), charge, scaled

    def termination(self, x1: torch.Tensor, memory: dict[str, torch.Tensor]) -> torch.Tensor:
        _, _, p, r, _, _ = self._unpack(x1)
        _, ref_p, ref_r, *_ = self._ref_at(memory, 0)
        pos_d = torch.sigmoid(((p - ref_p).norm(dim=-1) - 0.06) / 0.004)
        cos_a = (r[..., :, 0] * ref_r[..., :, 0]).sum(dim=-1)
        ori_d = torch.sigmoid((math.cos(math.radians(65.0)) - cos_a) / 0.03)
        ref_end = (memory["time"] + 1 >= memory["end"] - memory["start"]).squeeze(-1)
        d = 1.0 - (1.0 - pos_d) * (1.0 - ori_d)
        return torch.where(ref_end, torch.ones_like(d), d)

    def command_step(
        self,
        x1: torch.Tensor,
        memory: dict[str, torch.Tensor],
        next_goal: torch.Tensor | None = None,
        *,
        soft: bool = True,
    ) -> dict[str, torch.Tensor]:
        del x1, next_goal, soft
        out = dict(memory)
        out["time"] = memory["time"] + 1.0
        return out

    def advance_memory(
        self,
        x1: torch.Tensor,
        memory: dict[str, torch.Tensor],
        action: torch.Tensor,
        ctrl_state: torch.Tensor,
        aux_counter: torch.Tensor,
        next_goal: torch.Tensor | None = None,
        *,
        soft: bool = True,
    ) -> dict[str, torch.Tensor]:
        out = self.command_step(x1, memory, next_goal, soft=soft)
        out.update(c1=ctrl_state, a1=action, a2=memory["a1"], charge=aux_counter, age=memory["age"] + 1.0)
        return out

    def _command_vec(self, memory: dict[str, torch.Tensor]) -> torch.Tensor:
        ref_ctrl, ref_p, ref_r, _, _, _, ph = self._ref_at(memory, 0)
        f1 = self._ref_at(memory, 1)[0]
        f2 = self._ref_at(memory, 2)[0]
        pts = self._axis_points(ref_p, ref_r, bounded=True).flatten(-2)
        ph_rad = ph * (2.0 * math.pi)
        return torch.cat((ref_ctrl, f1, f2, pts, torch.stack((torch.sin(ph_rad), torch.cos(ph_rad)), dim=-1)), dim=-1)

    def policy_observation(
        self,
        x: torch.Tensor,
        memory: dict[str, torch.Tensor],
        auxiliary: torch.Tensor,
        *,
        noisy: bool = True,
    ) -> torch.Tensor:
        del auxiliary
        q, qd, p, r, _, _ = self._unpack(x)
        q16 = q[..., self.active_in_all]
        qd16 = qd[..., self.active_in_all] * 0.25
        default16 = self.robot.data.default_joint_pos[0, self.active_in_all]
        pts = self._axis_points(p, r, bounded=True).flatten(-2)
        if noisy:
            q16 = q16 + torch.empty_like(q16).uniform_(-0.015, 0.015)
            qd16 = qd16 + torch.empty_like(qd16).uniform_(-0.05, 0.05)
            pts = pts + torch.empty_like(pts).uniform_(-0.004, 0.004)
        return torch.cat((self._command_vec(memory), q16 - default16, qd16, pts, memory["a1"]), dim=-1)

    def failure_context(
        self,
        x: torch.Tensor,
        memory: dict[str, torch.Tensor],
        auxiliary: torch.Tensor,
        simulator_context: torch.Tensor,
    ) -> torch.Tensor:
        del auxiliary
        q, qd, p, r, v, w = self._unpack(x)
        q16 = q[..., self.active_in_all]
        qd16 = qd[..., self.active_in_all] * 0.25
        default16 = self.robot.data.default_joint_pos[0, self.active_in_all]
        ref_ctrl, _, _, _, ref_links, _, _ = self._ref_at(memory, 0)
        links = self.fk.forward(q16)["body_pos"]
        pts = self._axis_points(p, r, bounded=True).flatten(-2)
        clean_frame = torch.cat(
            (
                self._command_vec(memory),
                q16 - default16,
                qd16,
                pts,
                memory["a1"],
                v,
                w,
                links.flatten(-2),
                q16 - ref_ctrl,
                (links - ref_links).flatten(-2),
            ),
            dim=-1,
        )
        return torch.cat((clean_frame, memory["charge"], memory["time"] * self.dt, simulator_context), dim=-1)

    def critic_observation(self, failure_context: torch.Tensor) -> torch.Tensor:
        return failure_context[..., : self.critic_dim]

    def attach_capture(self) -> None:
        env = self.env
        self._orig_reward = env.reward_manager.compute

        def _capture_reward(dt: float):
            physics = self.state()
            contact = self.contact().clone()
            torque = self.robot.data.actuator_force[:, self.robot.indexing.ctrl_ids].clone() if self.robot.data.actuator_force.shape[-1] != self.action_dim else self.robot.data.actuator_force.clone()
            nan = env.termination_manager.get_term("unstable").clone()
            drop = env.termination_manager.terminated.clone()
            res = self._orig_reward(dt)
            self.reward_snapshot = {
                "physics": physics,
                "contact": contact,
                "torque": torque,
                "nan": nan,
                "drop": drop,
                "reward": res.clone(),
            }
            return res

        env.reward_manager.compute = _capture_reward

    def detach_capture(self) -> None:
        if hasattr(self, "_orig_reward"):
            self.env.reward_manager.compute = self._orig_reward
