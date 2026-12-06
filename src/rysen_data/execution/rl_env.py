"""Stage D2 multi-object privileged RL reference-tracking environment (mjlab + rsl_rl VecEnv)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rsl_rl.env import VecEnv
from tensordict import TensorDict
import torch

from mjlab.entity import Entity
from mjlab.entity.variants import VariantEntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

from ..registry.object_registry import build_object_mjspec
from ..robot.apex_model import (
    ACTIVE_FINGER_JOINTS,
    ACTIVE_JOINT_LOWER,
    ACTIVE_JOINT_UPPER,
    ALL_HAND_JOINTS,
    FINGER_NAMES,
    FINGER_PAD_MAP,
    TACTILE_PAD_BODIES,
    active_to_all_21_qpos,
    add_se3_wrist_weld,
    build_apex_entity_cfg,
)
from ..robot.tactile_force import build_tactile_sensor_cfgs, extract_tactile_and_forces
from ..schemas import ObjectRecord, PHASE_TO_ID, ReferenceTrajectory
from .metrics import EvalCriteriaConfig
from .scene_builder import build_table_entity_cfg
from .state_pool import (
    PhysicsStatePool,
    RSI_PHASE_TAGS,
    RSI_PHASE_TO_IDX,
    build_state_pool_from_dataset,
)


# ---------------------------------------------------------------------------
# Vectorized wxyz quaternion math (PyTorch)
# ---------------------------------------------------------------------------

def quat_conj(q: torch.Tensor) -> torch.Tensor:
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_vec = q[..., 1:]
    uv = torch.cross(q_vec, v, dim=-1)
    uuv = torch.cross(q_vec, uv, dim=-1)
    return v + 2.0 * (q[..., :1] * uv + uuv)


def quat_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    # Shortest arc: ensure w >= 0.
    sign = torch.where(q[..., :1] < 0.0, -1.0, 1.0)
    q = q * sign
    vec = q[..., 1:]
    vec_norm = vec.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(vec_norm, q[..., :1].clamp_min(1e-8))
    scale = torch.where(vec_norm > 1e-6, angle / vec_norm.clamp_min(1e-6), 2.0)
    return vec * scale


def rotvec_to_quat(rv: torch.Tensor) -> torch.Tensor:
    angle = rv.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    small = angle < 1e-6
    scale = torch.where(small, 0.5 - angle * angle / 48.0, torch.sin(half) / angle.clamp_min(1e-8))
    w = torch.cos(half)
    return torch.cat([w, rv * scale], dim=-1)


# ---------------------------------------------------------------------------
# Reference trajectory helpers shared between training and rollout
# ---------------------------------------------------------------------------

def compute_expected_object_trajectory(ref: ReferenceTrajectory) -> np.ndarray:
    """Compute per-frame expected object xyz (S, 3) along the planned reference."""
    s_cnt = ref.num_states
    obj0 = ref.object_initial_pose[:3].astype(np.float64)
    exp_pos = np.tile(obj0[None, :], (s_cnt, 1))
    lift_id = PHASE_TO_ID["lift"]
    lift_indices = np.where(ref.phase_id >= lift_id)[0]
    if len(lift_indices) == 0:
        return exp_pos.astype(np.float32)

    t0 = max(0, int(lift_indices[0]) - 1)
    p_w0 = ref.wrist_pos_ref[t0].astype(np.float64)
    q_w0 = torch.tensor(ref.wrist_quat_wxyz_ref[t0], dtype=torch.float64)
    rel0 = quat_apply(
        quat_conj(q_w0),
        torch.tensor(obj0 - p_w0, dtype=torch.float64),
    ).numpy()
    q_all = torch.tensor(ref.wrist_quat_wxyz_ref[t0 + 1 :], dtype=torch.float64)
    rel_t = torch.tensor(rel0, dtype=torch.float64).unsqueeze(0).expand(len(q_all), 3)
    exp_pos[t0 + 1 :] = ref.wrist_pos_ref[t0 + 1 :].astype(np.float64) + quat_apply(q_all, rel_t).numpy()
    return exp_pos.astype(np.float32)


@dataclass
class ResidualActionSpec:
    wrist_pos_scale: float = 0.035
    wrist_rot_scale: float = 0.25
    finger_q_scale: float = 0.40
    ema_alpha: float = 0.60


def apply_residual_action(
    raw_action: torch.Tensor,
    prev_smoothed_action: torch.Tensor,
    ref_wrist_pos: torch.Tensor,
    ref_wrist_quat: torch.Tensor,
    ref_finger_q: torch.Tensor,
    q16_low: torch.Tensor,
    q16_high: torch.Tensor,
    spec: ResidualActionSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blend residual policy action with Stage C reference command."""
    if torch.all(raw_action == 0) and torch.all(prev_smoothed_action == 0):
        return (
            ref_wrist_pos,
            ref_wrist_quat,
            torch.clamp(ref_finger_q, q16_low, q16_high),
            prev_smoothed_action,
        )
    clipped = raw_action.clamp(-1.0, 1.0)
    smoothed = spec.ema_alpha * clipped + (1.0 - spec.ema_alpha) * prev_smoothed_action

    cmd_pos = ref_wrist_pos + smoothed[:, 0:3] * spec.wrist_pos_scale
    delta_q = rotvec_to_quat(smoothed[:, 3:6] * spec.wrist_rot_scale)
    cmd_quat = quat_mul(delta_q, ref_wrist_quat)
    cmd_quat = cmd_quat / cmd_quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cmd_q16 = torch.clamp(ref_finger_q + smoothed[:, 6:22] * spec.finger_q_scale, q16_low, q16_high)
    return cmd_pos, cmd_quat, cmd_q16, smoothed


def build_tracking_observations(
    *,
    hand_q_21: torch.Tensor,
    hand_dq_21: torch.Tensor,
    wrist_pos: torch.Tensor,
    wrist_quat: torch.Tensor,
    wrist_lin_vel: torch.Tensor,
    wrist_ang_vel: torch.Tensor,
    tip_pos_w: torch.Tensor,
    obj_pos: torch.Tensor,
    obj_quat: torch.Tensor,
    obj_lin_vel: torch.Tensor,
    obj_ang_vel: torch.Tensor,
    pad_obj_force_w: torch.Tensor,
    finger_obj_force_w: torch.Tensor,
    prev_action: torch.Tensor,
    phase_id: torch.Tensor,
    ref_wrist_pos_curr: torch.Tensor,
    ref_wrist_quat_curr: torch.Tensor,
    ref_wrist_pos_next: torch.Tensor,
    ref_wrist_quat_next: torch.Tensor,
    ref_finger_q_next: torch.Tensor,
    expected_obj_pos_next: torch.Tensor,
    active_16_indices: list[int],
    future_wrist_pos: torch.Tensor,
    future_finger_q: torch.Tensor,
    obj_mass_kg: torch.Tensor,
    obj_scale: torch.Tensor,
    qfrc_actuator_hand: torch.Tensor,
    wrist_wrench: torch.Tensor,
) -> TensorDict:
    """Construct synchronized actor (173-D) and privileged critic (280-D) observations."""
    bsz = hand_q_21.shape[0]
    active_q16 = hand_q_21[:, active_16_indices]

    wrist_pos_err = ref_wrist_pos_next - wrist_pos
    wrist_rot_err_vec = quat_to_rotvec(quat_mul(ref_wrist_quat_next, quat_conj(wrist_quat)))
    tip_pos_rel_wrist = (tip_pos_w - wrist_pos.unsqueeze(1)).reshape(bsz, 15)

    phase_clamped = phase_id.clamp(0, 7).long()
    phase_onehot = torch.nn.functional.one_hot(phase_clamped, num_classes=8).to(dtype=torch.float32)

    next_wrist_delta_pos = ref_wrist_pos_next - ref_wrist_pos_curr
    next_wrist_delta_rotvec = quat_to_rotvec(
        quat_mul(ref_wrist_quat_next, quat_conj(ref_wrist_quat_curr))
    )
    finger_ref_err = ref_finger_q_next - active_q16

    obj_pos_rel_wrist = obj_pos - wrist_pos
    obj_to_expected_pos = expected_obj_pos_next - obj_pos
    live_tip_to_obj_dist = torch.norm(tip_pos_w - obj_pos.unsqueeze(1), dim=-1)

    pad_force_norm = pad_obj_force_w.norm(dim=-1).clamp(0.0, 20.0) / 10.0
    finger_force_scaled = (finger_obj_force_w / 10.0).reshape(bsz, 15)

    actor_obs = torch.cat(
        [
            hand_q_21,
            hand_dq_21 * 0.1,
            wrist_pos_err,
            wrist_rot_err_vec,
            wrist_lin_vel,
            wrist_ang_vel * 0.2,
            tip_pos_rel_wrist,
            prev_action,
            phase_onehot,
            next_wrist_delta_pos,
            next_wrist_delta_rotvec,
            finger_ref_err,
            obj_pos_rel_wrist,
            obj_quat,
            obj_lin_vel,
            obj_ang_vel * 0.2,
            obj_to_expected_pos,
            live_tip_to_obj_dist,
            pad_force_norm,
            finger_force_scaled,
        ],
        dim=-1,
    )  # (B, 173)

    fut_wrist_rel = (future_wrist_pos - wrist_pos.unsqueeze(1)).reshape(bsz, -1)  # (B, 12)
    fut_finger_rel = (future_finger_q - active_q16.unsqueeze(1)).reshape(bsz, -1)  # (B, 64)
    critic_obs = torch.cat(
        [
            actor_obs,
            fut_wrist_rel,
            fut_finger_rel,
            obj_mass_kg.unsqueeze(-1),
            obj_scale,
            qfrc_actuator_hand * 0.2,
            wrist_wrench * 0.05,
        ],
        dim=-1,
    )  # (B, 280)

    return TensorDict({"actor": actor_obs, "critic": critic_obs}, batch_size=[bsz])


# ---------------------------------------------------------------------------
# Multi-object GPU RL tracking VecEnv
# ---------------------------------------------------------------------------

class MultiObjectTrackingEnv(VecEnv):
    """Single GPU simulation training a privileged PPO teacher across multiple objects & grasps."""

    def __init__(
        self,
        objects_by_id: dict[str, ObjectRecord],
        references: list[ReferenceTrajectory],
        *,
        num_envs: int = 128,
        device: str = "cuda:0",
        physics_dt: float = 0.002,
        table_z: float = 0.0,
        action_spec: ResidualActionSpec | None = None,
        state_pool_dir: Path | str | None = None,
        t0_prob: float = 0.50,
        curriculum_total_steps: int = 1_500_000,
        seed: int = 42,
    ) -> None:
        if not references:
            raise ValueError("MultiObjectTrackingEnv requires at least one reference trajectory.")

        self.num_envs = int(num_envs)
        self.num_actions = 22
        self.device = torch.device(device)
        self._device_str = device
        self.physics_dt = float(physics_dt)
        self.table_z = float(table_z)
        self.action_spec = action_spec or ResidualActionSpec()
        self._t0_prob = float(np.clip(t0_prob, 0.0, 1.0))
        self._curriculum_total_steps = max(1, int(curriculum_total_steps))
        self._global_env_steps = 0
        self._eval_cfg = EvalCriteriaConfig()
        self._rng = np.random.default_rng(seed)

        self.control_hz = float(references[0].control_hz)
        self.decimation = max(1, int(round(1.0 / (self.control_hz * self.physics_dt))))

        # Group references by unique object_id for VariantEntityCfg.
        refs_by_obj: dict[str, list[ReferenceTrajectory]] = {}
        for r in references:
            refs_by_obj.setdefault(r.object_id, []).append(r)
        self.variant_obj_ids = sorted(refs_by_obj.keys())

        variants = {
            oid: (lambda o=objects_by_id[oid]: build_object_mjspec(o, static=False))
            for oid in self.variant_obj_ids
        }
        weights = {oid: float(len(refs_by_obj[oid])) for oid in self.variant_obj_ids}
        obj_cfg = VariantEntityCfg(variants=variants, assignment=weights)

        scene_cfg = SceneCfg(
            num_envs=self.num_envs,
            env_spacing=2.0,
            entities={
                "table": build_table_entity_cfg(table_z=self.table_z),
                "object": obj_cfg,
                "robot": build_apex_entity_cfg(with_tactile=True),
            },
            sensors=build_tactile_sensor_cfgs(
                robot_entity="robot",
                object_entity="object",
                include_619=False,  # 16 pads (palm+5 fingers) during fast RL rollouts
            ),
            spec_fn=lambda sc_spec: add_se3_wrist_weld(
                sc_spec,
                robot_prefix="robot/",
                init_pos=(0.0, 0.0, self.table_z + 0.35),
                init_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                solref=(0.01, 1.0),
            ),
        )
        self.scene = Scene(scene_cfg, device=self._device_str)
        variant_info = self.scene.collect_variant_info()
        sim_cfg = SimulationCfg(
            nconmax=4096,
            njmax=16384,
            mujoco=MujocoCfg(
                timestep=self.physics_dt,
                integrator="implicitfast",
                cone="elliptic",
                impratio=10.0,
                iterations=100,
                ls_iterations=50,
                gravity=(0.0, 0.0, -9.81),
            ),
        )
        self.sim = Simulation(
            num_envs=self.num_envs,
            cfg=sim_cfg,
            spec=self.scene.spec,
            variant_info=variant_info,
            device=self._device_str,
        )
        # build_variant_model() compiles a copy of scene.spec, leaving entity spec IDs as -1;
        # compile scene.spec once so Entity.initialize() resolves exact body/geom/site/joint IDs.
        self.scene.compile()
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.sim.add_data_listener(self.scene.invalidate_sensor_caches)
        self.sim.wp_model.opt.run_rne_postconstraint = True
        self.sim.wp_model.opt.contact_sensor_maxmatch = 1024
        self.sim.create_graph()

        self.robot: Entity = self.scene["robot"]
        self.obj_ent: Entity = self.scene["object"]
        self.mocap_id = int(self.sim.mj_model.body_mocapid[self.sim.mj_model.body("wrist_mocap").id])
        assert self.mocap_id >= 0

        ent_j_names = [n.split("/")[-1] for n in self.robot.joint_names]
        self._ent_to_canon = [ent_j_names.index(j) for j in ALL_HAND_JOINTS]
        self._canon_to_ent = [ALL_HAND_JOINTS.index(j) for j in ent_j_names]
        self._active_16_in_canon = [ALL_HAND_JOINTS.index(j) for j in ACTIVE_FINGER_JOINTS]

        site_names = [n.split("/")[-1] for n in self.robot.site_names]
        self._tip_site_indices = [site_names.index(f"right_{f}_tip") for f in FINGER_NAMES]

        pad_idx = {pad: idx for idx, pad in enumerate(TACTILE_PAD_BODIES)}
        self._palm_pad_col = pad_idx["right_palm_tactile"]
        self._finger_pad_cols = [[pad_idx[p] for p in FINGER_PAD_MAP[f]] for f in FINGER_NAMES]

        self._q16_low = torch.tensor(ACTIVE_JOINT_LOWER, device=self.device, dtype=torch.float32)
        self._q16_high = torch.tensor(ACTIVE_JOINT_UPPER, device=self.device, dtype=torch.float32)

        # Pack all reference trajectories on GPU.
        self._references = references
        num_refs = len(references)
        max_s = max(r.num_states for r in references)
        self._max_s = max_s

        w_pos = np.zeros((num_refs, max_s, 3), dtype=np.float32)
        w_quat = np.zeros((num_refs, max_s, 4), dtype=np.float32)
        f_q16 = np.zeros((num_refs, max_s, 16), dtype=np.float32)
        f_q21_init = np.zeros((num_refs, 21), dtype=np.float32)
        ph_id = np.zeros((num_refs, max_s), dtype=np.int32)
        exp_obj = np.zeros((num_refs, max_s, 3), dtype=np.float32)
        obj_init = np.zeros((num_refs, 7), dtype=np.float32)
        obj_goal = np.zeros((num_refs, 3), dtype=np.float32)
        lift_end_t = np.zeros(num_refs, dtype=np.int64)
        ref_len = np.zeros(num_refs, dtype=np.int64)
        obj_mass = np.zeros(num_refs, dtype=np.float32)
        obj_scale = np.zeros((num_refs, 3), dtype=np.float32)

        self._ref_ids_per_variant: dict[int, list[int]] = {i: [] for i in range(len(self.variant_obj_ids))}
        var_idx_by_oid = {oid: i for i, oid in enumerate(self.variant_obj_ids)}

        for idx, r in enumerate(references):
            s_i = r.num_states
            ref_len[idx] = s_i
            w_pos[idx, :s_i] = r.wrist_pos_ref
            w_quat[idx, :s_i] = r.wrist_quat_wxyz_ref
            f_q16[idx, :s_i] = r.finger_qpos_ref
            ph_id[idx, :s_i] = r.phase_id
            exp_i = compute_expected_object_trajectory(r)
            exp_obj[idx, :s_i] = exp_i
            if s_i < max_s:
                w_pos[idx, s_i:] = r.wrist_pos_ref[-1]
                w_quat[idx, s_i:] = r.wrist_quat_wxyz_ref[-1]
                f_q16[idx, s_i:] = r.finger_qpos_ref[-1]
                ph_id[idx, s_i:] = r.phase_id[-1]
                exp_obj[idx, s_i:] = exp_i[-1]
            f_q21_init[idx] = active_to_all_21_qpos(r.finger_qpos_ref[0])
            lift_idx = np.where(r.phase_id == PHASE_TO_ID["lift"])[0]
            lift_end_t[idx] = int(lift_idx[-1]) if len(lift_idx) > 0 else (s_i - 1)
            obj_init[idx] = r.object_initial_pose.astype(np.float32)
            obj_goal[idx] = r.object_goal_pose[:3].astype(np.float32)
            o_rec = objects_by_id[r.object_id]
            obj_mass[idx] = o_rec.mass_kg
            obj_scale[idx] = np.asarray(o_rec.scale, dtype=np.float32)
            self._ref_ids_per_variant[var_idx_by_oid[r.object_id]].append(idx)

        self._ref_w_pos = torch.tensor(w_pos, device=self.device)
        self._ref_w_quat = torch.tensor(w_quat, device=self.device)
        self._ref_f_q16 = torch.tensor(f_q16, device=self.device)
        self._ref_f_q21_init = torch.tensor(f_q21_init, device=self.device)
        self._ref_lift_end_t = torch.tensor(lift_end_t, device=self.device, dtype=torch.long)
        self._ref_phase = torch.tensor(ph_id, device=self.device)
        self._ref_exp_obj = torch.tensor(exp_obj, device=self.device)
        self._ref_obj_init = torch.tensor(obj_init, device=self.device)
        self._ref_obj_goal = torch.tensor(obj_goal, device=self.device)
        self._ref_len = torch.tensor(ref_len, device=self.device, dtype=torch.long)
        self._ref_obj_mass = torch.tensor(obj_mass, device=self.device)
        self._ref_obj_scale = torch.tensor(obj_scale, device=self.device)

        # Pack optional physics-consistent multi-point RSI pool on GPU.
        self._state_pool: PhysicsStatePool | None = None
        if state_pool_dir is not None and Path(state_pool_dir).exists():
            self._state_pool = build_state_pool_from_dataset(Path(state_pool_dir), references)
            snaps = self._state_pool.all_snapshots
            if snaps:
                self._pool_ref_idx = torch.tensor([s.ref_idx for s in snaps], device=self.device, dtype=torch.long)
                self._pool_phase_id = torch.tensor(
                    [RSI_PHASE_TO_IDX[s.phase_tag] + 1 for s in snaps], device=self.device, dtype=torch.long
                )
                self._pool_step_t = torch.tensor([s.step_t for s in snaps], device=self.device, dtype=torch.long)
                self._pool_wrist_pose = torch.tensor(
                    np.stack([s.wrist_pose for s in snaps], axis=0), device=self.device
                )
                self._pool_wrist_vel = torch.tensor(
                    np.stack([s.wrist_vel_w for s in snaps], axis=0), device=self.device
                )
                self._pool_q21 = torch.tensor(
                    np.stack([s.hand_qpos_21 for s in snaps], axis=0), device=self.device
                )
                self._pool_dq21 = torch.tensor(
                    np.stack([s.hand_qvel_21 for s in snaps], axis=0), device=self.device
                )
                self._pool_obj_pose = torch.tensor(
                    np.stack([s.obj_pose for s in snaps], axis=0), device=self.device
                )
                self._pool_obj_vel = torch.tensor(
                    np.stack([s.obj_vel_w for s in snaps], axis=0), device=self.device
                )
                self._pool_mocap_pos = torch.tensor(
                    np.stack([s.mocap_pos for s in snaps], axis=0), device=self.device
                )
                self._pool_mocap_quat = torch.tensor(
                    np.stack([s.mocap_quat_wxyz for s in snaps], axis=0), device=self.device
                )
                self._pool_ctrl_16 = torch.tensor(
                    np.stack([s.ctrl_16 for s in snaps], axis=0), device=self.device
                )
                self._pool_pre_lift_h = torch.tensor(
                    [s.prefix_lift_height_m for s in snaps], device=self.device, dtype=torch.float32
                )
                self._pool_pre_min_lht_z = torch.tensor(
                    [s.prefix_min_lht_z for s in snaps], device=self.device, dtype=torch.float32
                )
                self._pool_pre_lht_steps = torch.tensor(
                    [s.prefix_lht_steps for s in snaps], device=self.device, dtype=torch.long
                )
                self._pool_pre_lht_contact = torch.tensor(
                    [s.prefix_lht_contact_steps for s in snaps], device=self.device, dtype=torch.long
                )
                self._pool_pre_hold_started = torch.tensor(
                    [s.prefix_hold_started for s in snaps], device=self.device, dtype=torch.bool
                )
                self._pool_pre_hold_rel0 = torch.tensor(
                    np.stack([s.prefix_hold_rel0 for s in snaps], axis=0), device=self.device
                )
                self._pool_pre_hold_slip = torch.tensor(
                    [s.prefix_hold_slip_max for s in snaps], device=self.device, dtype=torch.float32
                )
            else:
                self._state_pool = None

        self._env_variant = self.sim.world_to_variant["object"].cpu().numpy()
        self._env_ref_idx = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.max_episode_length = int(max_s - 1)
        self.cfg: dict[str, Any] = {
            "num_envs": self.num_envs,
            "control_hz": self.control_hz,
            "num_references": num_refs,
            "num_objects": len(self.variant_obj_ids),
            "t0_prob": self._t0_prob,
            "state_pool_snapshots": len(self._state_pool.all_snapshots) if self._state_pool else 0,
        }

        self._prev_action = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self._smoothed_action = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self._ep_rew_sum = torch.zeros(self.num_envs, device=self.device)
        self._last_success_rate = 0.0

        # Per-env online metrics.py accumulators.
        self._ep_is_t0 = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self._ep_start_phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._ep_lift_height = torch.full((self.num_envs,), -1.0e9, device=self.device, dtype=torch.float32)
        self._ep_min_lht_z = torch.full((self.num_envs,), 1.0e9, device=self.device, dtype=torch.float32)
        self._ep_lht_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._ep_lht_contact_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._ep_hold_started = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._ep_hold_rel0 = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self._ep_hold_slip_max = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # Rolling-100 evaluation histories split by start condition and criterion.
        self._hist_eval_succ: deque[float] = deque(maxlen=100)
        self._hist_eval_succ_t0: deque[float] = deque(maxlen=100)
        self._hist_eval_succ_rsi: deque[float] = deque(maxlen=100)
        self._hist_lift_ok: deque[float] = deque(maxlen=100)
        self._hist_slip_ok: deque[float] = deque(maxlen=100)
        self._hist_contact_ok: deque[float] = deque(maxlen=100)
        self._hist_transfer_ok: deque[float] = deque(maxlen=100)
        self._hist_not_dropped: deque[float] = deque(maxlen=100)
        self._hist_rsi_by_phase: dict[str, deque[float]] = {
            tag: deque(maxlen=100) for tag in RSI_PHASE_TAGS
        }

        self.reset()

    def _sample_ref_indices(self, env_ids: torch.Tensor) -> torch.Tensor:
        chosen = []
        for eid in env_ids.tolist():
            v = int(self._env_variant[eid])
            pool = self._ref_ids_per_variant[v]
            chosen.append(pool[int(self._rng.integers(0, len(pool)))])
        return torch.tensor(chosen, device=self.device, dtype=torch.long)

    def _curriculum_phase_weights(self) -> np.ndarray:
        """Interpolate RSI phase sampling from later stages early toward uniform across phases."""
        alpha = min(1.0, float(self._global_env_steps) / (0.5 * self._curriculum_total_steps))
        w_early = np.array([0.15, 0.25, 0.30, 0.30], dtype=np.float64)
        w_unif = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        return (1.0 - alpha) * w_early + alpha * w_unif

    def _sample_rsi_snapshot(self, ref_idx: int) -> int | None:
        if self._state_pool is None:
            return None
        phase_map = self._state_pool.by_ref.get(ref_idx)
        if not phase_map:
            return None
        weights = self._curriculum_phase_weights()
        avail_phases = [i for i, tag in enumerate(RSI_PHASE_TAGS) if (ref_idx, i) in self._state_pool.flat_indices]
        if not avail_phases:
            return None
        probs = np.array([weights[i] for i in avail_phases], dtype=np.float64)
        probs = probs / probs.sum()
        chosen_p = int(self._rng.choice(avail_phases, p=probs))
        pool = self._state_pool.flat_indices[(ref_idx, chosen_p)]
        return int(pool[int(self._rng.integers(0, len(pool)))])

    def restore_snapshots_batch(self, env_ids: torch.Tensor, snap_indices: list[int]) -> None:
        """Deterministically restore specific PhysicsStatePool indices into env_ids (for continuity audit)."""
        assert self._state_pool is not None, "PhysicsStatePool not loaded"
        self._reset_envs(env_ids, forced_snap_indices=snap_indices)

    def _reset_envs(self, env_ids: torch.Tensor, forced_snap_indices: list[int] | None = None) -> None:
        if env_ids.numel() == 0:
            return
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)

        n = len(env_ids)
        if forced_snap_indices is not None:
            assert len(forced_snap_indices) == n
            snap_t = torch.tensor(forced_snap_indices, device=self.device, dtype=torch.long)
            new_refs = self._pool_ref_idx[snap_t]
            use_rsi = torch.ones(n, device=self.device, dtype=torch.bool)
        else:
            new_refs = self._sample_ref_indices(env_ids)
            if self._state_pool is None or self._t0_prob >= 1.0:
                use_rsi = torch.zeros(n, device=self.device, dtype=torch.bool)
                snap_t = torch.zeros(n, device=self.device, dtype=torch.long)
            else:
                want_rsi = self._rng.random(n) >= self._t0_prob
                snap_list: list[int] = []
                rsi_mask_list: list[bool] = []
                for idx_i, r_val in enumerate(new_refs.tolist()):
                    s_idx = self._sample_rsi_snapshot(int(r_val)) if want_rsi[idx_i] else None
                    if s_idx is not None:
                        snap_list.append(s_idx)
                        rsi_mask_list.append(True)
                    else:
                        snap_list.append(0)
                        rsi_mask_list.append(False)
                use_rsi = torch.tensor(rsi_mask_list, device=self.device, dtype=torch.bool)
                snap_t = torch.tensor(snap_list, device=self.device, dtype=torch.long)

        self._env_ref_idx[env_ids] = new_refs
        self._prev_action[env_ids] = 0.0
        self._smoothed_action[env_ids] = 0.0
        self._ep_rew_sum[env_ids] = 0.0

        t0_init_wrist = torch.cat([self._ref_w_pos[new_refs, 0], self._ref_w_quat[new_refs, 0]], dim=-1)
        t0_q21 = self._ref_f_q21_init[new_refs]
        t0_zero6 = torch.zeros((n, 6), device=self.device, dtype=torch.float32)
        t0_zero21 = torch.zeros((n, 21), device=self.device, dtype=torch.float32)

        if self._state_pool is not None and torch.any(use_rsi):
            um = use_rsi.unsqueeze(-1)
            t0 = torch.where(use_rsi, self._pool_step_t[snap_t], torch.zeros_like(new_refs))
            obj_pose0 = torch.where(um, self._pool_obj_pose[snap_t], self._ref_obj_init[new_refs])
            obj_vel0 = torch.where(um, self._pool_obj_vel[snap_t], t0_zero6)
            w_pose0 = torch.where(um, self._pool_wrist_pose[snap_t], t0_init_wrist)
            w_vel0 = torch.where(um, self._pool_wrist_vel[snap_t], t0_zero6)
            q21_canon = torch.where(um, self._pool_q21[snap_t], t0_q21)
            dq21_canon = torch.where(um, self._pool_dq21[snap_t], t0_zero21)
            mocap_pos0 = torch.where(um, self._pool_mocap_pos[snap_t], self._ref_w_pos[new_refs, 0])
            mocap_quat0 = torch.where(um, self._pool_mocap_quat[snap_t], self._ref_w_quat[new_refs, 0])
            ctrl0 = torch.where(um, self._pool_ctrl_16[snap_t], self._ref_f_q16[new_refs, 0])

            self._ep_is_t0[env_ids] = ~use_rsi
            self._ep_start_phase[env_ids] = torch.where(use_rsi, self._pool_phase_id[snap_t], torch.zeros_like(new_refs))
            self._ep_lift_height[env_ids] = torch.where(
                use_rsi, self._pool_pre_lift_h[snap_t], torch.full((n,), -1.0e9, device=self.device)
            )
            self._ep_min_lht_z[env_ids] = torch.where(
                use_rsi, self._pool_pre_min_lht_z[snap_t], torch.full((n,), 1.0e9, device=self.device)
            )
            self._ep_lht_steps[env_ids] = torch.where(
                use_rsi, self._pool_pre_lht_steps[snap_t], torch.zeros_like(new_refs)
            )
            self._ep_lht_contact_steps[env_ids] = torch.where(
                use_rsi, self._pool_pre_lht_contact[snap_t], torch.zeros_like(new_refs)
            )
            self._ep_hold_started[env_ids] = torch.where(
                use_rsi, self._pool_pre_hold_started[snap_t], torch.zeros(n, device=self.device, dtype=torch.bool)
            )
            self._ep_hold_rel0[env_ids] = torch.where(
                um, self._pool_pre_hold_rel0[snap_t], torch.zeros((n, 3), device=self.device)
            )
            self._ep_hold_slip_max[env_ids] = torch.where(
                use_rsi, self._pool_pre_hold_slip[snap_t], torch.zeros(n, device=self.device)
            )
        else:
            t0 = torch.zeros_like(new_refs)
            obj_pose0 = self._ref_obj_init[new_refs]
            obj_vel0 = t0_zero6
            w_pose0 = t0_init_wrist
            w_vel0 = t0_zero6
            q21_canon = t0_q21
            dq21_canon = t0_zero21
            mocap_pos0 = self._ref_w_pos[new_refs, 0]
            mocap_quat0 = self._ref_w_quat[new_refs, 0]
            ctrl0 = self._ref_f_q16[new_refs, 0]

            self._ep_is_t0[env_ids] = True
            self._ep_start_phase[env_ids] = 0
            self._ep_lift_height[env_ids] = -1.0e9
            self._ep_min_lht_z[env_ids] = 1.0e9
            self._ep_lht_steps[env_ids] = 0
            self._ep_lht_contact_steps[env_ids] = 0
            self._ep_hold_started[env_ids] = False
            self._ep_hold_rel0[env_ids] = 0.0
            self._ep_hold_slip_max[env_ids] = 0.0

        self.episode_length_buf[env_ids] = t0

        self.obj_ent.data.write_root_pose(obj_pose0, env_ids=env_ids)
        self.obj_ent.data.write_root_velocity(obj_vel0, env_ids=env_ids)

        self.robot.data.write_root_pose(w_pose0, env_ids=env_ids)
        self.robot.data.write_root_velocity(w_vel0, env_ids=env_ids)

        q21_ent = q21_canon[:, self._canon_to_ent]
        dq21_ent = dq21_canon[:, self._canon_to_ent]
        self.robot.data.write_joint_state(q21_ent, dq21_ent, env_ids=env_ids)
        self.robot.data.write_ctrl(ctrl0, env_ids=env_ids)

        self.sim.data.mocap_pos[env_ids, self.mocap_id] = mocap_pos0
        self.sim.data.mocap_quat[env_ids, self.mocap_id] = mocap_quat0

        self.sim.forward()
        self.scene.update(dt=0.0)

    def reset(self) -> tuple[TensorDict, dict]:
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._reset_envs(all_ids)
        return self.get_observations(), {}

    def _compute_obs(self) -> TensorDict:
        r_idx = self._env_ref_idx
        t_curr = torch.minimum(self.episode_length_buf, self._ref_len[r_idx] - 1)
        t_next = torch.minimum(t_curr + 1, self._ref_len[r_idx] - 1)

        tf = extract_tactile_and_forces(self.scene, self.sim, self.robot, include_619=False)
        hand_q_21 = self.robot.data.joint_pos[:, self._ent_to_canon]
        hand_dq_21 = self.robot.data.joint_vel[:, self._ent_to_canon]
        r_pose = self.robot.data.root_link_pose_w
        r_vel = self.robot.data.root_link_vel_w
        tip_pos_w = self.robot.data.site_pose_w[:, self._tip_site_indices, :3]
        o_pose = self.obj_ent.data.root_link_pose_w
        o_vel = self.obj_ent.data.root_link_vel_w

        # K=4 future lookahead offsets.
        k_offsets = torch.tensor([1, 3, 6, 10], device=self.device, dtype=torch.long)
        t_fut = torch.minimum(
            t_curr.unsqueeze(1) + k_offsets.unsqueeze(0),
            (self._ref_len[r_idx] - 1).unsqueeze(1),
        )
        fut_w_pos = self._ref_w_pos[r_idx.unsqueeze(1), t_fut]
        fut_f_q = self._ref_f_q16[r_idx.unsqueeze(1), t_fut]

        # Extract hand-only qfrc_actuator (21 DOFs in canon order).
        qfrc_hand = tf["qfrc_actuator"][:, 6:][:, self._ent_to_canon]

        return build_tracking_observations(
            hand_q_21=hand_q_21,
            hand_dq_21=hand_dq_21,
            wrist_pos=r_pose[:, :3],
            wrist_quat=r_pose[:, 3:7],
            wrist_lin_vel=r_vel[:, :3],
            wrist_ang_vel=r_vel[:, 3:6],
            tip_pos_w=tip_pos_w,
            obj_pos=o_pose[:, :3],
            obj_quat=o_pose[:, 3:7],
            obj_lin_vel=o_vel[:, :3],
            obj_ang_vel=o_vel[:, 3:6],
            pad_obj_force_w=tf["tactile_pad_obj_force_w"],
            finger_obj_force_w=tf["tactile_finger_obj_force_w"],
            prev_action=self._prev_action,
            phase_id=self._ref_phase[r_idx, t_curr],
            ref_wrist_pos_curr=self._ref_w_pos[r_idx, t_curr],
            ref_wrist_quat_curr=self._ref_w_quat[r_idx, t_curr],
            ref_wrist_pos_next=self._ref_w_pos[r_idx, t_next],
            ref_wrist_quat_next=self._ref_w_quat[r_idx, t_next],
            ref_finger_q_next=self._ref_f_q16[r_idx, t_next],
            expected_obj_pos_next=self._ref_exp_obj[r_idx, t_next],
            active_16_indices=self._active_16_in_canon,
            future_wrist_pos=fut_w_pos,
            future_finger_q=fut_f_q,
            obj_mass_kg=self._ref_obj_mass[r_idx],
            obj_scale=self._ref_obj_scale[r_idx],
            qfrc_actuator_hand=qfrc_hand,
            wrist_wrench=tf["wrist_wrench_constraint"],
        )

    def get_observations(self) -> TensorDict:
        return self._compute_obs()

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        actions = actions.to(self.device)
        r_idx = self._env_ref_idx
        t_next = torch.minimum(self.episode_length_buf + 1, self._ref_len[r_idx] - 1)

        cmd_pos, cmd_quat, cmd_q16, smoothed = apply_residual_action(
            actions,
            self._smoothed_action,
            self._ref_w_pos[r_idx, t_next],
            self._ref_w_quat[r_idx, t_next],
            self._ref_f_q16[r_idx, t_next],
            self._q16_low,
            self._q16_high,
            self.action_spec,
        )
        self.sim.data.mocap_pos[:, self.mocap_id] = cmd_pos
        self.sim.data.mocap_quat[:, self.mocap_id] = cmd_quat
        self.robot.data.write_ctrl(cmd_q16)

        for _ in range(self.decimation):
            self.sim.step()
        self.scene.update(dt=self.decimation * self.physics_dt)
        self.episode_length_buf += 1
        self._global_env_steps += self.num_envs

        # Evaluate rewards, online metrics.py accumulators & terminations at t_new.
        t_new = torch.minimum(self.episode_length_buf, self._ref_len[r_idx] - 1)
        phase_new = self._ref_phase[r_idx, t_new]
        tf = extract_tactile_and_forces(self.scene, self.sim, self.robot, include_619=False)

        hand_q_21 = self.robot.data.joint_pos[:, self._ent_to_canon]
        active_q16 = hand_q_21[:, self._active_16_in_canon]
        r_pose = self.robot.data.root_link_pose_w
        r_vel = self.robot.data.root_link_vel_w
        o_pose = self.obj_ent.data.root_link_pose_w
        o_vel = self.obj_ent.data.root_link_vel_w

        ref_pos_new = self._ref_w_pos[r_idx, t_new]
        ref_quat_new = self._ref_w_quat[r_idx, t_new]
        ref_q16_new = self._ref_f_q16[r_idx, t_new]
        exp_obj_new = self._ref_exp_obj[r_idx, t_new]
        init_obj_z = self._ref_obj_init[r_idx, 2]

        wrist_pos_err = torch.norm(r_pose[:, :3] - ref_pos_new, dim=-1)
        wrist_rot_err = quat_to_rotvec(quat_mul(ref_quat_new, quat_conj(r_pose[:, 3:7]))).norm(dim=-1)
        finger_err = torch.abs(active_q16 - ref_q16_new).mean(dim=-1)

        r_wrist = 2.0 * torch.exp(-35.0 * wrist_pos_err) + 1.0 * torch.exp(-2.5 * wrist_rot_err)
        r_finger = 1.5 * torch.exp(-2.0 * finger_err)

        # 6-region object contact forces (aligned with metrics.py).
        pad_f_mag = tf["tactile_pad_obj_force_w"].norm(dim=-1)  # (B, 16)
        region_mags = [pad_f_mag[:, self._palm_pad_col]]
        for cols in self._finger_pad_cols:
            region_mags.append(tf["tactile_pad_obj_force_w"][:, cols, :].sum(dim=1).norm(dim=-1))
        region_mag_t = torch.stack(region_mags, dim=1)  # (B, 6)
        active_regions = (region_mag_t >= self._eval_cfg.contact_force_thresh_n).sum(dim=-1)
        total_pad_force = pad_f_mag.sum(dim=-1)

        is_approach = phase_new <= PHASE_TO_ID["approach"]
        is_close = phase_new == PHASE_TO_ID["close"]
        is_squeeze_lht = phase_new >= PHASE_TO_ID["squeeze"]
        is_lht = phase_new >= PHASE_TO_ID["lift"]
        is_hold = phase_new == PHASE_TO_ID["hold"]
        is_hold_trans = phase_new >= PHASE_TO_ID["hold"]

        # Update incremental metrics.py accumulators.
        at_lift_end = t_new == self._ref_lift_end_t[r_idx]
        self._ep_lift_height = torch.where(at_lift_end, o_pose[:, 2] - init_obj_z, self._ep_lift_height)
        self._ep_min_lht_z = torch.where(
            is_lht, torch.minimum(self._ep_min_lht_z, o_pose[:, 2]), self._ep_min_lht_z
        )
        self._ep_lht_steps += is_lht.long()
        self._ep_lht_contact_steps += (is_lht & (active_regions >= 2)).long()

        rel_hw = o_pose[:, :3] - r_pose[:, :3]
        first_hold = is_hold & (~self._ep_hold_started)
        self._ep_hold_rel0 = torch.where(first_hold.unsqueeze(-1), rel_hw, self._ep_hold_rel0)
        self._ep_hold_started = self._ep_hold_started | first_hold
        curr_hold_slip = torch.where(
            is_hold, torch.norm(rel_hw - self._ep_hold_rel0, dim=-1), torch.zeros_like(init_obj_z)
        )
        self._ep_hold_slip_max = torch.where(
            is_hold, torch.maximum(self._ep_hold_slip_max, curr_hold_slip), self._ep_hold_slip_max
        )

        track_scale = torch.where(phase_new >= PHASE_TO_ID["close"], 0.45, 1.0)

        obj_pos_err = torch.norm(o_pose[:, :3] - exp_obj_new, dim=-1)
        lift_gain = torch.clamp((o_pose[:, 2] - init_obj_z) / 0.12, 0.0, 1.0)
        rel_vel = torch.norm(o_vel[:, :3] - r_vel[:, :3], dim=-1)

        r_obj = is_lht.float() * (
            8.0 * torch.exp(-25.0 * obj_pos_err)
            + 4.0 * lift_gain
            + 2.5 * torch.exp(-4.0 * rel_vel)
        )
        r_slip = -4.0 * is_hold.float() * torch.clamp(curr_hold_slip - 0.01, min=0.0)

        multi_ok = (active_regions >= 2).float()
        r_contact_close = is_close.float() * (
            1.0 * (1.0 - torch.exp(-0.4 * total_pad_force)) + 1.5 * multi_ok
        )
        # Gate squeeze/LHT force reward strictly on >=2 active anatomical regions & penalize excessive force / single-region clamp.
        r_contact_grasp = is_squeeze_lht.float() * multi_ok * (
            2.5
            + 1.5 * (1.0 - torch.exp(-0.35 * total_pad_force))
            - 0.02 * torch.clamp(total_pad_force - 25.0, min=0.0)
        )
        r_single_pen = -1.5 * is_lht.float() * (active_regions < 2).float()
        r_contact = r_contact_close + r_contact_grasp + r_single_pen

        r_approach_clean = -2.0 * (is_approach & (total_pad_force > 0.20)).float()
        r_reg = (
            -0.10 * ((actions.clamp(-1.0, 1.0) - self._prev_action) ** 2).mean(dim=-1)
            - 0.02 * (actions.clamp(-1.0, 1.0) ** 2).mean(dim=-1)
        )

        rewards = (
            track_scale * (r_wrist + r_finger)
            + r_obj
            + r_slip
            + r_contact
            + r_approach_clean
            + r_reg
        ).to(dtype=torch.float32)
        self._ep_rew_sum += rewards

        self._prev_action = actions.clamp(-1.0, 1.0).clone()
        self._smoothed_action = smoothed.clone()

        # Finite-horizon true terminations (never bootstrap at trajectory terminal state).
        nan_bad = (~torch.isfinite(o_pose).all(dim=-1)) | (~torch.isfinite(r_pose).all(dim=-1))
        dropped_late = is_hold_trans & ((o_pose[:, 2] - init_obj_z < 0.02) | (obj_pos_err > 0.25))
        terminated = nan_bad | dropped_late
        reached_end = (self.episode_length_buf >= (self._ref_len[r_idx] - 1)) & (~terminated)
        dones = terminated | reached_end

        extras: dict[str, Any] = {
            "time_outs": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            "log": {
                "step/r_wrist": r_wrist.mean(),
                "step/r_obj": r_obj.mean(),
                "step/r_contact": r_contact.mean(),
                "step/obj_pos_err_m": obj_pos_err.mean(),
                "step/active_regions": active_regions.float().mean(),
            },
        }

        if torch.any(dones):
            done_ids = torch.where(dones)[0]
            lift_h = torch.where(
                self._ep_lift_height[done_ids] > -1.0e8,
                self._ep_lift_height[done_ids],
                o_pose[done_ids, 2] - init_obj_z[done_ids],
            )
            hold_slip = self._ep_hold_slip_max[done_ids]
            transfer_err = torch.norm(o_pose[done_ids, :3] - self._ref_obj_goal[r_idx[done_ids]], dim=-1)
            has_lht = self._ep_lht_steps[done_ids] > 0
            cont_ratio = torch.where(
                has_lht,
                self._ep_lht_contact_steps[done_ids].float()
                / self._ep_lht_steps[done_ids].clamp_min(1).float(),
                torch.zeros_like(lift_h),
            )
            dropped = (
                (~has_lht)
                | ((self._ep_min_lht_z[done_ids] - init_obj_z[done_ids] < 0.03) & (lift_h < 0.05))
                | (o_pose[done_ids, 2] - init_obj_z[done_ids] < 0.04)
                | (active_regions[done_ids] < 1)
            )
            lift_ok = lift_h >= self._eval_cfg.lift_min_height_m
            slip_ok = hold_slip <= self._eval_cfg.hold_max_slip_m
            transfer_ok = transfer_err <= self._eval_cfg.transfer_max_pos_err_m
            contact_ok = cont_ratio >= self._eval_cfg.min_sustained_contact_ratio
            ep_eval_succ = reached_end[done_ids] & lift_ok & slip_ok & transfer_ok & contact_ok & (~dropped)

            bonus = 30.0 * ep_eval_succ.float()
            rewards[done_ids] += bonus
            self._ep_rew_sum[done_ids] += bonus

            is_t0_done = self._ep_is_t0[done_ids].cpu().numpy()
            start_ph_done = self._ep_start_phase[done_ids].cpu().numpy()
            succ_arr = ep_eval_succ.cpu().numpy()
            for idx_k in range(len(done_ids)):
                s_val = float(succ_arr[idx_k])
                self._hist_eval_succ.append(s_val)
                if is_t0_done[idx_k]:
                    self._hist_eval_succ_t0.append(s_val)
                else:
                    self._hist_eval_succ_rsi.append(s_val)
                    p_i = int(start_ph_done[idx_k]) - 1
                    if 0 <= p_i < len(RSI_PHASE_TAGS):
                        self._hist_rsi_by_phase[RSI_PHASE_TAGS[p_i]].append(s_val)
                self._hist_lift_ok.append(float(lift_ok[idx_k].item()))
                self._hist_slip_ok.append(float(slip_ok[idx_k].item()))
                self._hist_contact_ok.append(float(contact_ok[idx_k].item()))
                self._hist_transfer_ok.append(float(transfer_ok[idx_k].item()))
                self._hist_not_dropped.append(float((~dropped[idx_k]).item()))

            def _mean(dq: deque[float]) -> float:
                return float(sum(dq) / len(dq)) if dq else 0.0

            self._last_success_rate = _mean(self._hist_eval_succ)
            extras["log"]["episode/eval_success_batch"] = float(ep_eval_succ.float().mean().item())
            extras["log"]["episode/eval_success_100"] = self._last_success_rate
            extras["log"]["episode/eval_success_t0_100"] = _mean(self._hist_eval_succ_t0)
            extras["log"]["episode/eval_success_rsi_100"] = _mean(self._hist_eval_succ_rsi)
            for tag in RSI_PHASE_TAGS:
                extras["log"][f"episode/rsi_{tag}_100"] = _mean(self._hist_rsi_by_phase[tag])
            extras["log"]["episode/lift_ok_100"] = _mean(self._hist_lift_ok)
            extras["log"]["episode/slip_ok_100"] = _mean(self._hist_slip_ok)
            extras["log"]["episode/contact_ok_100"] = _mean(self._hist_contact_ok)
            extras["log"]["episode/transfer_ok_100"] = _mean(self._hist_transfer_ok)
            extras["log"]["episode/not_dropped_100"] = _mean(self._hist_not_dropped)
            extras["log"]["episode/reward_sum"] = self._ep_rew_sum[done_ids].mean()
            extras["log"]["episode/final_obj_err_m"] = transfer_err.mean()
            self._reset_envs(done_ids)

        obs = self._compute_obs()
        return obs, rewards, dones.to(dtype=torch.long), extras
