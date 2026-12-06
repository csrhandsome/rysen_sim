"""Stage D2: Multi-object privileged RL teacher training and RLTrackingExecutor rollout backend."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
import torch

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from ..robot.apex_model import (
    ACTIVE_FINGER_JOINTS,
    ACTIVE_JOINT_LOWER,
    ACTIVE_JOINT_UPPER,
    ALL_HAND_JOINTS,
    COUPLED_FINGER_JOINTS,
    FINGER_NAMES,
    TACTILE_PAD_BODIES,
    active_to_all_21_qpos,
)
from ..robot.tactile_force import extract_tactile_and_forces, get_canonical_619_names
from ..schemas import ExecutionResult, ObjectRecord, ReferenceTrajectory
from .base import ExecutionRequest, TrajectoryExecutor
from .metrics import EvalCriteriaConfig, compute_execution_metrics
from .rl_env import (
    MultiObjectTrackingEnv,
    ResidualActionSpec,
    apply_residual_action,
    build_tracking_observations,
    compute_expected_object_trajectory,
)
from .scene_builder import build_execution_scene_and_sim


def train_rl_teacher(
    objects_by_id: dict[str, ObjectRecord],
    references: list[ReferenceTrajectory],
    out_dir: Path,
    *,
    num_envs: int = 128,
    max_iterations: int = 200,
    state_pool_dir: Path | str | None = None,
    t0_prob: float = 0.50,
    device: str = "cuda:0",
    seed: int = 42,
) -> dict[str, Any]:
    """Train a single multi-object privileged PPO teacher jointly across all references."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    num_steps_per_env = 48
    curriculum_steps = max(1, int(num_envs * num_steps_per_env * max_iterations * 0.8))
    env = MultiObjectTrackingEnv(
        objects_by_id=objects_by_id,
        references=references,
        num_envs=num_envs,
        state_pool_dir=state_pool_dir,
        t0_prob=t0_prob,
        curriculum_total_steps=curriculum_steps,
        device=device,
        seed=seed,
    )

    actor_cfg = RslRlModelCfg(
        hidden_dims=(256, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 0.10,
            "std_type": "scalar",
        },
    )
    critic_cfg = RslRlModelCfg(
        hidden_dims=(256, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg=None,
    )
    algo_cfg = RslRlPpoAlgorithmCfg(
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        entropy_coef=0.001,
        desired_kl=0.01,
        max_grad_norm=1.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
    )
    runner_cfg = RslRlOnPolicyRunnerCfg(
        seed=seed,
        num_steps_per_env=48,
        max_iterations=max_iterations,
        save_interval=max(50, max_iterations // 2),
        experiment_name="rysen_rl_teacher",
        run_name="multi_object",
        logger="tensorboard",
        obs_groups={"actor": ("actor",), "critic": ("critic",)},
        actor=actor_cfg,
        critic=critic_cfg,
        algorithm=algo_cfg,
    )
    train_cfg = asdict(runner_cfg)
    train_cfg["obs_groups"] = {k: list(v) for k, v in train_cfg["obs_groups"].items()}
    for key in ("actor", "critic"):
        for opt in ("cnn_cfg", "distribution_cfg"):
            if train_cfg[key].get(opt) is None:
                train_cfg[key].pop(opt, None)
        if train_cfg[key].get("rnn_type") is None:
            for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                train_cfg[key].pop(opt, None)

    runner = OnPolicyRunner(env, train_cfg, log_dir=str(out_dir), device=device)
    # Near-zero residual initialization so iter 0 tracks D1 open-loop baseline instead of perturbing grasps.
    actor_mod = getattr(runner.alg, "actor", None) or getattr(runner.alg, "policy", None)
    if actor_mod is not None and hasattr(actor_mod, "mlp"):
        linears = [m for m in actor_mod.mlp.modules() if isinstance(m, torch.nn.Linear)]
        if linears:
            with torch.no_grad():
                linears[-1].weight.mul_(0.01)
                if linears[-1].bias is not None:
                    linears[-1].bias.zero_()
    runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=False)

    ckpt_path = out_dir / "model_final.pt"
    runner.save(str(ckpt_path))

    sample_obs = env.get_observations()
    def _dq_mean(dq) -> float:
        return float(sum(dq) / len(dq)) if dq else 0.0

    meta = {
        "checkpoint": str(ckpt_path),
        "num_envs": num_envs,
        "max_iterations": max_iterations,
        "num_objects": len(env.variant_obj_ids),
        "num_references": len(references),
        "actor_obs_dim": int(sample_obs["actor"].shape[-1]),
        "critic_obs_dim": int(sample_obs["critic"].shape[-1]),
        "num_actions": env.num_actions,
        "actor_cfg": asdict(actor_cfg),
        "obs_groups": train_cfg["obs_groups"],
        "action_spec": asdict(env.action_spec),
        "t0_prob": float(t0_prob),
        "state_pool_summary": env._state_pool.summary if env._state_pool is not None else None,
        "eval_success_100": _dq_mean(env._hist_eval_succ),
        "eval_success_t0_100": _dq_mean(env._hist_eval_succ_t0),
        "eval_success_rsi_100": _dq_mean(env._hist_eval_succ_rsi),
        "eval_rsi_by_phase_100": {k: _dq_mean(v) for k, v in env._hist_rsi_by_phase.items()},
        "last_episode_success_rate": env._last_success_rate,
    }
    (out_dir / "rl_teacher_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


@dataclass
class RLExecConfig:
    checkpoint_path: str | None = None
    meta_path: str | None = None
    zero_residual: bool = False
    device: str = "cuda:0"
    physics_dt: float = 0.002
    table_z: float = 0.0
    max_batch_envs: int = 16
    include_619: bool = True
    criteria: EvalCriteriaConfig = field(default_factory=EvalCriteriaConfig)


class RLTrackingExecutor(TrajectoryExecutor):
    """Stage D2 executor running closed-loop trained RL teacher in full 619-taxel physics."""

    def __init__(self, cfg: RLExecConfig) -> None:
        self.cfg = cfg
        if cfg.zero_residual:
            self._meta = {}
            self._action_spec = ResidualActionSpec()
            self._actor = None
            return

        if not cfg.checkpoint_path:
            raise ValueError("RLExecConfig.checkpoint_path is required when zero_residual=False.")
        ckpt_path = Path(cfg.checkpoint_path).resolve()
        meta_path = (
            Path(cfg.meta_path).resolve()
            if cfg.meta_path is not None
            else ckpt_path.parent / "rl_teacher_meta.json"
        )
        self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._action_spec = ResidualActionSpec(**self._meta["action_spec"])

        dummy_obs = TensorDict(
            {
                "actor": torch.zeros((1, self._meta["actor_obs_dim"]), device=cfg.device),
                "critic": torch.zeros((1, self._meta["critic_obs_dim"]), device=cfg.device),
            },
            batch_size=[1],
        )
        actor_cfg = dict(self._meta["actor_cfg"])
        actor_cfg.pop("class_name", None)
        actor_cfg.pop("rnn_type", None)
        actor_cfg.pop("rnn_hidden_dim", None)
        actor_cfg.pop("rnn_num_layers", None)
        actor_cfg.pop("cnn_cfg", None)
        self._actor = MLPModel(
            dummy_obs,
            self._meta["obs_groups"],
            "actor",
            self._meta["num_actions"],
            **actor_cfg,
        ).to(cfg.device)
        loaded = torch.load(str(ckpt_path), weights_only=False, map_location=cfg.device)
        self._actor.load_state_dict(loaded["actor_state_dict"])
        self._actor.eval()

    def execute_batch(self, requests: list[ExecutionRequest]) -> list[ExecutionResult]:
        if not requests:
            return []

        results_by_ep: dict[str, ExecutionResult] = {}
        grouped: dict[str, list[ExecutionRequest]] = defaultdict(list)
        for req in requests:
            grouped[req.obj.object_id].append(req)

        for _, obj_reqs in grouped.items():
            obj = obj_reqs[0].obj
            for start in range(0, len(obj_reqs), self.cfg.max_batch_envs):
                chunk = obj_reqs[start : start + self.cfg.max_batch_envs]
                chunk_results = self._execute_object_chunk(obj, chunk)
                for res in chunk_results:
                    results_by_ep[res.episode_id] = res

        return [results_by_ep[r.episode_id] for r in requests]

    def _execute_object_chunk(
        self,
        obj: ObjectRecord,
        chunk: list[ExecutionRequest],
    ) -> list[ExecutionResult]:
        n_envs = len(chunk)
        dev = self.cfg.device
        scene, sim = build_execution_scene_and_sim(
            obj,
            num_envs=n_envs,
            device=dev,
            table_z=self.cfg.table_z,
            physics_dt=self.cfg.physics_dt,
            include_619=self.cfg.include_619,
        )
        robot = scene["robot"]
        obj_ent = scene["object"]
        mocap_id = int(sim.mj_model.body_mocapid[sim.mj_model.body("wrist_mocap").id])
        assert mocap_id >= 0

        ent_j_names = [n.split("/")[-1] for n in robot.joint_names]
        ent_to_canon = [ent_j_names.index(j) for j in ALL_HAND_JOINTS]
        canon_to_ent = [ALL_HAND_JOINTS.index(j) for j in ent_j_names]
        active_16_in_canon = [ALL_HAND_JOINTS.index(j) for j in ACTIVE_FINGER_JOINTS]
        site_names = [n.split("/")[-1] for n in robot.site_names]
        tip_site_indices = [site_names.index(f"right_{f}_tip") for f in FINGER_NAMES]
        body_names_clean = [n.split("/")[-1] for n in robot.body_names]
        taxel_619_names = (
            get_canonical_619_names(scene["tactile_619_obj"])
            if self.cfg.include_619
            else []
        )

        control_hz = float(chunk[0].reference.control_hz)
        decimation = max(1, int(round(1.0 / (control_hz * self.cfg.physics_dt))))
        lengths = [req.reference.num_states for req in chunk]
        max_s = max(lengths)
        max_t = max(0, max_s - 1)

        wrist_pos_pad = np.zeros((n_envs, max_s, 3), dtype=np.float32)
        wrist_quat_pad = np.zeros((n_envs, max_s, 4), dtype=np.float32)
        finger_q_pad = np.zeros((n_envs, max_s, 16), dtype=np.float32)
        phase_pad = np.zeros((n_envs, max_s), dtype=np.int32)
        exp_obj_pad = np.zeros((n_envs, max_s, 3), dtype=np.float32)
        obj_init_poses = np.zeros((n_envs, 7), dtype=np.float32)

        for i, req in enumerate(chunk):
            s_i = req.reference.num_states
            wrist_pos_pad[i, :s_i] = req.reference.wrist_pos_ref
            wrist_quat_pad[i, :s_i] = req.reference.wrist_quat_wxyz_ref
            finger_q_pad[i, :s_i] = req.reference.finger_qpos_ref
            phase_pad[i, :s_i] = req.reference.phase_id
            exp_i = compute_expected_object_trajectory(req.reference)
            exp_obj_pad[i, :s_i] = exp_i
            if s_i < max_s:
                wrist_pos_pad[i, s_i:] = req.reference.wrist_pos_ref[-1]
                wrist_quat_pad[i, s_i:] = req.reference.wrist_quat_wxyz_ref[-1]
                finger_q_pad[i, s_i:] = req.reference.finger_qpos_ref[-1]
                phase_pad[i, s_i:] = req.reference.phase_id[-1]
                exp_obj_pad[i, s_i:] = exp_i[-1]
            obj_init_poses[i] = req.reference.object_initial_pose.astype(np.float32)

        sim.reset()
        scene.reset()

        obj_ent.data.write_root_pose(torch.tensor(obj_init_poses, device=dev, dtype=torch.float32))
        obj_ent.data.write_root_velocity(torch.zeros((n_envs, 6), device=dev, dtype=torch.float32))

        init_wrist_pose = np.concatenate([wrist_pos_pad[:, 0, :], wrist_quat_pad[:, 0, :]], axis=-1)
        robot.data.write_root_pose(torch.tensor(init_wrist_pose, device=dev, dtype=torch.float32))
        robot.data.write_root_velocity(torch.zeros((n_envs, 6), device=dev, dtype=torch.float32))

        init_q21_canon = np.stack([active_to_all_21_qpos(finger_q_pad[i, 0]) for i in range(n_envs)], axis=0)
        init_q21_ent = torch.tensor(init_q21_canon[:, canon_to_ent], device=dev, dtype=torch.float32)
        robot.data.write_joint_state(init_q21_ent, torch.zeros_like(init_q21_ent))
        robot.data.write_ctrl(torch.tensor(finger_q_pad[:, 0, :], device=dev, dtype=torch.float32))

        sim.data.mocap_pos[:, mocap_id] = torch.tensor(wrist_pos_pad[:, 0, :], device=dev, dtype=torch.float32)
        sim.data.mocap_quat[:, mocap_id] = torch.tensor(wrist_quat_pad[:, 0, :], device=dev, dtype=torch.float32)
        sim.forward()
        scene.update(dt=0.0)

        wrist_pos_t = torch.tensor(wrist_pos_pad, device=dev, dtype=torch.float32)
        wrist_quat_t = torch.tensor(wrist_quat_pad, device=dev, dtype=torch.float32)
        finger_q_t = torch.tensor(finger_q_pad, device=dev, dtype=torch.float32)
        phase_t = torch.tensor(phase_pad, device=dev, dtype=torch.long)
        exp_obj_t = torch.tensor(exp_obj_pad, device=dev, dtype=torch.float32)
        q16_low = torch.tensor(ACTIVE_JOINT_LOWER, device=dev, dtype=torch.float32)
        q16_high = torch.tensor(ACTIVE_JOINT_UPPER, device=dev, dtype=torch.float32)
        obj_mass_t = torch.full((n_envs,), obj.mass_kg, device=dev, dtype=torch.float32)
        obj_scale_t = torch.tensor(obj.scale, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_envs, 3)

        rec_state_keys = (
            "hand_joint_pos",
            "hand_joint_vel",
            "wrist_pos",
            "wrist_quat_wxyz",
            "wrist_lin_vel",
            "wrist_ang_vel",
            "body_pos",
            "body_quat_wxyz",
            "object_pos",
            "object_quat_wxyz",
            "object_lin_vel_w",
            "object_ang_vel_w",
            "qfrc_actuator",
            "qfrc_constraint",
            "qfrc_bias",
            "qfrc_passive",
            "wrist_wrench_constraint",
            "tactile_pad_obj_force_w",
            "tactile_pad_net_force_w",
            "tactile_pad_contact_pos",
            "tactile_pad_contact_valid",
            "tactile_finger_obj_force_w",
        )
        if self.cfg.include_619:
            rec_state_keys += ("tactile_619_obj_normal", "tactile_619_net_normal")

        state_buf: dict[str, list[np.ndarray]] = {k: [] for k in rec_state_keys}
        act_buf: dict[str, list[np.ndarray]] = {
            "action_policy": [],
            "action_wrist_target_pos": [],
            "action_wrist_target_quat_wxyz": [],
            "action_finger_target_pos": [],
            "ctrl_applied": [],
            "actuator_force": [],
        }

        prev_action = torch.zeros((n_envs, 22), device=dev, dtype=torch.float32)
        smoothed_action = torch.zeros((n_envs, 22), device=dev, dtype=torch.float32)

        def _capture(k_step: int) -> TensorDict:
            tf = extract_tactile_and_forces(scene, sim, robot, include_619=self.cfg.include_619)
            h_q = robot.data.joint_pos[:, ent_to_canon]
            h_dq = robot.data.joint_vel[:, ent_to_canon]
            r_pose = robot.data.root_link_pose_w
            r_vel = robot.data.root_link_vel_w
            b_pose = robot.data.body_link_pose_w
            o_pose = obj_ent.data.root_link_pose_w
            o_vel = obj_ent.data.root_link_vel_w
            tip_pos_w = robot.data.site_pose_w[:, tip_site_indices, :3]

            state_buf["hand_joint_pos"].append(h_q.cpu().numpy().astype(np.float32))
            state_buf["hand_joint_vel"].append(h_dq.cpu().numpy().astype(np.float32))
            state_buf["wrist_pos"].append(r_pose[:, :3].cpu().numpy().astype(np.float32))
            state_buf["wrist_quat_wxyz"].append(r_pose[:, 3:7].cpu().numpy().astype(np.float32))
            state_buf["wrist_lin_vel"].append(r_vel[:, :3].cpu().numpy().astype(np.float32))
            state_buf["wrist_ang_vel"].append(r_vel[:, 3:6].cpu().numpy().astype(np.float32))
            state_buf["body_pos"].append(b_pose[:, :, :3].cpu().numpy().astype(np.float32))
            state_buf["body_quat_wxyz"].append(b_pose[:, :, 3:7].cpu().numpy().astype(np.float32))
            state_buf["object_pos"].append(o_pose[:, :3].cpu().numpy().astype(np.float32))
            state_buf["object_quat_wxyz"].append(o_pose[:, 3:7].cpu().numpy().astype(np.float32))
            state_buf["object_lin_vel_w"].append(o_vel[:, :3].cpu().numpy().astype(np.float32))
            state_buf["object_ang_vel_w"].append(o_vel[:, 3:6].cpu().numpy().astype(np.float32))

            for key in (
                "qfrc_actuator",
                "qfrc_constraint",
                "qfrc_bias",
                "qfrc_passive",
                "wrist_wrench_constraint",
                "tactile_pad_obj_force_w",
                "tactile_pad_net_force_w",
                "tactile_pad_contact_pos",
                "tactile_pad_contact_valid",
                "tactile_finger_obj_force_w",
            ):
                arr = tf[key].cpu().numpy()
                state_buf[key].append(arr if arr.dtype == np.bool_ else arr.astype(np.float32))
            if self.cfg.include_619:
                state_buf["tactile_619_obj_normal"].append(
                    tf["tactile_619_obj_normal"].cpu().numpy().astype(np.float32)
                )
                state_buf["tactile_619_net_normal"].append(
                    tf["tactile_619_net_normal"].cpu().numpy().astype(np.float32)
                )

            k_next = min(k_step + 1, max_s - 1)
            k_fut = [min(k_step + off, max_s - 1) for off in (1, 3, 6, 10)]
            qfrc_hand = tf["qfrc_actuator"][:, 6:][:, ent_to_canon]
            return build_tracking_observations(
                hand_q_21=h_q,
                hand_dq_21=h_dq,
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
                prev_action=prev_action,
                phase_id=phase_t[:, k_step],
                ref_wrist_pos_curr=wrist_pos_t[:, k_step],
                ref_wrist_quat_curr=wrist_quat_t[:, k_step],
                ref_wrist_pos_next=wrist_pos_t[:, k_next],
                ref_wrist_quat_next=wrist_quat_t[:, k_next],
                ref_finger_q_next=finger_q_t[:, k_next],
                expected_obj_pos_next=exp_obj_t[:, k_next],
                active_16_indices=active_16_in_canon,
                future_wrist_pos=wrist_pos_t[:, k_fut],
                future_finger_q=finger_q_t[:, k_fut],
                obj_mass_kg=obj_mass_t,
                obj_scale=obj_scale_t,
                qfrc_actuator_hand=qfrc_hand,
                wrist_wrench=tf["wrist_wrench_constraint"],
            )

        with torch.inference_mode():
            obs_td = _capture(0)
            for k in range(max_t):
                if self.cfg.zero_residual or self._actor is None:
                    raw_act = torch.zeros((n_envs, 22), device=dev, dtype=torch.float32)
                else:
                    raw_act = self._actor(obs_td, stochastic_output=False).clamp(-1.0, 1.0)
                cmd_pos, cmd_quat, cmd_q16, smoothed_action = apply_residual_action(
                    raw_act,
                    smoothed_action,
                    wrist_pos_t[:, k + 1],
                    wrist_quat_t[:, k + 1],
                    finger_q_t[:, k + 1],
                    q16_low,
                    q16_high,
                    self._action_spec,
                )
                prev_action = raw_act.clone()

                act_buf["action_policy"].append(raw_act.cpu().numpy().astype(np.float32))
                act_buf["action_wrist_target_pos"].append(cmd_pos.cpu().numpy().astype(np.float32))
                act_buf["action_wrist_target_quat_wxyz"].append(
                    cmd_quat.cpu().numpy().astype(np.float32)
                )
                act_buf["action_finger_target_pos"].append(cmd_q16.cpu().numpy().astype(np.float32))

                sim.data.mocap_pos[:, mocap_id] = cmd_pos
                sim.data.mocap_quat[:, mocap_id] = cmd_quat
                robot.data.write_ctrl(cmd_q16)
                for _ in range(decimation):
                    sim.step()
                scene.update(dt=decimation * self.cfg.physics_dt)

                act_buf["ctrl_applied"].append(
                    sim.data.ctrl[:, robot.indexing.ctrl_ids].cpu().numpy().astype(np.float32)
                )
                act_buf["actuator_force"].append(
                    sim.data.actuator_force[:, robot.indexing.ctrl_ids].cpu().numpy().astype(np.float32)
                )
                obs_td = _capture(k + 1)

        stacked_state = {k: np.swapaxes(np.stack(v, axis=0), 0, 1) for k, v in state_buf.items()}
        stacked_act = {k: np.swapaxes(np.stack(v, axis=0), 0, 1) for k, v in act_buf.items()}

        results: list[ExecutionResult] = []
        for i, req in enumerate(chunk):
            s_i = req.reference.num_states
            t_i = req.reference.num_actions
            ep_arrays: dict[str, np.ndarray] = {
                k: arr[i, :s_i].copy() for k, arr in stacked_state.items()
            }
            for k, arr in stacked_act.items():
                ep_arrays[k] = arr[i, :t_i].copy()

            ep_arrays["joint_pos"] = np.concatenate(
                [ep_arrays["wrist_pos"], ep_arrays["wrist_quat_wxyz"], ep_arrays["hand_joint_pos"]],
                axis=-1,
            ).astype(np.float32)
            ep_arrays["joint_vel"] = np.concatenate(
                [ep_arrays["wrist_lin_vel"], ep_arrays["wrist_ang_vel"], ep_arrays["hand_joint_vel"]],
                axis=-1,
            ).astype(np.float32)

            ep_arrays["timestamps_s"] = req.reference.timestamps_s.astype(np.float64)
            ep_arrays["reference_frame"] = np.arange(s_i, dtype=np.int64)
            ep_arrays["phase_id"] = req.reference.phase_id.astype(np.int32)
            ep_arrays["object_mass_kg"] = np.array([obj.mass_kg], dtype=np.float32)
            ep_arrays["object_scale"] = np.asarray(obj.scale, dtype=np.float32)
            ep_arrays["object_friction"] = np.asarray(obj.friction, dtype=np.float32)
            ep_arrays["joint_names"] = np.asarray(ALL_HAND_JOINTS)
            ep_arrays["active_joint_names"] = np.asarray(ACTIVE_FINGER_JOINTS)
            ep_arrays["coupled_joint_names"] = np.asarray(COUPLED_FINGER_JOINTS)
            ep_arrays["body_names"] = np.asarray(body_names_clean)
            ep_arrays["tactile_pad_names"] = np.asarray(TACTILE_PAD_BODIES)
            ep_arrays["finger_names"] = np.asarray(FINGER_NAMES)
            if taxel_619_names:
                ep_arrays["tactile_619_names"] = np.asarray(taxel_619_names)

            metrics = compute_execution_metrics(
                phase_id=ep_arrays["phase_id"],
                obj_pos=ep_arrays["object_pos"],
                obj_quat_wxyz=ep_arrays["object_quat_wxyz"],
                wrist_pos=ep_arrays["wrist_pos"],
                pad_obj_force_w=ep_arrays["tactile_pad_obj_force_w"],
                tactile_619_obj=ep_arrays.get("tactile_619_obj_normal", np.zeros((0,), dtype=np.float32)),
                actuator_force=ep_arrays["actuator_force"],
                obj_goal_pose=req.reference.object_goal_pose,
                criteria=self.cfg.criteria,
            )
            results.append(
                ExecutionResult(
                    episode_id=req.episode_id,
                    ref_id=req.reference.ref_id,
                    grasp_id=req.grasp.grasp_id,
                    object_id=obj.object_id,
                    grasp_type=req.grasp.grasp_type,
                    executor_type="rl_teacher",
                    control_hz=control_hz,
                    physics_dt=self.cfg.physics_dt,
                    metrics=metrics,
                    arrays=ep_arrays,
                    metadata={"template_id": req.grasp.template_id},
                )
            )
        del scene, sim
        gc.collect()
        return results
