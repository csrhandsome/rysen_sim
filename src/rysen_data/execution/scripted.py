"""Stage D1: Scripted physical execution baseline in mjlab + MuJoCo-Warp."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import gc
import time
from typing import Callable

import numpy as np
import torch

from ..robot.apex_model import (
    ACTIVE_FINGER_JOINTS,
    ALL_HAND_JOINTS,
    COUPLED_FINGER_JOINTS,
    FINGER_NAMES,
    TACTILE_PAD_BODIES,
    active_to_all_21_qpos,
)
from ..robot.tactile_force import extract_tactile_and_forces, get_canonical_619_names
from ..schemas import ExecutionResult
from .base import ExecutionRequest, TrajectoryExecutor
from .metrics import EvalCriteriaConfig, compute_execution_metrics
from .scene_builder import build_execution_scene_and_sim


@dataclass
class ScriptedExecConfig:
    device: str = "cuda:0"
    physics_dt: float = 0.002
    table_z: float = 0.0
    max_batch_envs: int = 16
    include_619: bool = True
    criteria: EvalCriteriaConfig = field(default_factory=EvalCriteriaConfig)


class ScriptedExecutor(TrajectoryExecutor):
    """Executes Stage C references open-loop using native APEX PD + SE(3) mocap-weld control."""

    def __init__(self, cfg: ScriptedExecConfig | None = None) -> None:
        self.cfg = cfg or ScriptedExecConfig()

    def execute_batch(
        self,
        requests: list[ExecutionRequest],
        *,
        on_chunk_complete: Callable[[list[ExecutionResult]], None] | None = None,
    ) -> list[ExecutionResult]:
        if not requests:
            return []

        results_by_ep: dict[str, ExecutionResult] = {}
        grouped: dict[str, list[ExecutionRequest]] = defaultdict(list)
        for req in requests:
            grouped[req.obj.object_id].append(req)

        t0 = time.time()
        total_objs = len(grouped)
        done_eps = 0
        for obj_i, (_obj_id, obj_reqs) in enumerate(grouped.items(), start=1):
            obj = obj_reqs[0].obj
            for start in range(0, len(obj_reqs), self.cfg.max_batch_envs):
                chunk = obj_reqs[start : start + self.cfg.max_batch_envs]
                chunk_results = self._execute_object_chunk(obj, chunk)
                done_eps += len(chunk_results)
                if on_chunk_complete is not None:
                    on_chunk_complete(chunk_results)
                else:
                    for res in chunk_results:
                        results_by_ep[res.episode_id] = res
            if obj_i == 1 or obj_i % 20 == 0 or obj_i == total_objs:
                print(
                    f"[execute-scripted] obj {obj_i}/{total_objs} | eps={done_eps}/{len(requests)} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        if on_chunk_complete is not None:
            return []
        return [results_by_ep[r.episode_id] for r in requests]

    def _execute_object_chunk(
        self,
        obj,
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
        assert mocap_id >= 0, "wrist_mocap body is not a valid mocap body"

        # Map entity joint order to canonical ALL_HAND_JOINTS order.
        ent_j_names = [n.split("/")[-1] for n in robot.joint_names]
        ent_to_canon = [ent_j_names.index(j) for j in ALL_HAND_JOINTS]
        canon_to_ent = [ALL_HAND_JOINTS.index(j) for j in ent_j_names]
        body_names_clean = [n.split("/")[-1] for n in robot.body_names]
        taxel_619_names = (
            get_canonical_619_names(scene["tactile_619_obj"])
            if self.cfg.include_619
            else []
        )

        # Pad references to max_S across the chunk.
        control_hz = float(chunk[0].reference.control_hz)
        decimation = max(1, int(round(1.0 / (control_hz * self.cfg.physics_dt))))
        lengths = [req.reference.num_states for req in chunk]
        max_s = max(lengths)
        max_t = max(0, max_s - 1)

        wrist_pos_pad = np.zeros((n_envs, max_s, 3), dtype=np.float32)
        wrist_quat_pad = np.zeros((n_envs, max_s, 4), dtype=np.float32)
        finger_q_pad = np.zeros((n_envs, max_s, 16), dtype=np.float32)
        obj_init_poses = np.zeros((n_envs, 7), dtype=np.float32)

        for i, req in enumerate(chunk):
            s_i = req.reference.num_states
            wrist_pos_pad[i, :s_i] = req.reference.wrist_pos_ref
            wrist_quat_pad[i, :s_i] = req.reference.wrist_quat_wxyz_ref
            finger_q_pad[i, :s_i] = req.reference.finger_qpos_ref
            if s_i < max_s:
                wrist_pos_pad[i, s_i:] = req.reference.wrist_pos_ref[-1]
                wrist_quat_pad[i, s_i:] = req.reference.wrist_quat_wxyz_ref[-1]
                finger_q_pad[i, s_i:] = req.reference.finger_qpos_ref[-1]
            obj_init_poses[i] = req.reference.object_initial_pose.astype(np.float32)

        # Reset simulation to valid t=0 initial states (no mid-episode teleportation).
        sim.reset()
        scene.reset()

        obj_pose_t = torch.tensor(obj_init_poses, device=dev, dtype=torch.float32)
        obj_ent.data.write_root_pose(obj_pose_t)
        obj_ent.data.write_root_velocity(torch.zeros((n_envs, 6), device=dev, dtype=torch.float32))

        init_wrist_pose = np.concatenate([wrist_pos_pad[:, 0, :], wrist_quat_pad[:, 0, :]], axis=-1)
        init_wrist_t = torch.tensor(init_wrist_pose, device=dev, dtype=torch.float32)
        robot.data.write_root_pose(init_wrist_t)
        robot.data.write_root_velocity(torch.zeros((n_envs, 6), device=dev, dtype=torch.float32))

        init_q21_canon = np.stack([active_to_all_21_qpos(finger_q_pad[i, 0]) for i in range(n_envs)], axis=0)
        init_q21_ent = torch.tensor(init_q21_canon[:, canon_to_ent], device=dev, dtype=torch.float32)
        robot.data.write_joint_state(init_q21_ent, torch.zeros_like(init_q21_ent))

        init_ctrl = torch.tensor(finger_q_pad[:, 0, :], device=dev, dtype=torch.float32)
        robot.data.write_ctrl(init_ctrl)

        sim.data.mocap_pos[:, mocap_id] = torch.tensor(wrist_pos_pad[:, 0, :], device=dev, dtype=torch.float32)
        sim.data.mocap_quat[:, mocap_id] = torch.tensor(wrist_quat_pad[:, 0, :], device=dev, dtype=torch.float32)
        sim.forward()
        scene.update(dt=0.0)

        # Per-step recording buffers.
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
            "action_wrist_target_pos": [],
            "action_wrist_target_quat_wxyz": [],
            "action_finger_target_pos": [],
            "ctrl_applied": [],
            "actuator_force": [],
        }

        def _capture_state() -> None:
            tf = extract_tactile_and_forces(scene, sim, robot, include_619=self.cfg.include_619)
            h_q = robot.data.joint_pos[:, ent_to_canon].cpu().numpy()
            h_dq = robot.data.joint_vel[:, ent_to_canon].cpu().numpy()
            r_pose = robot.data.root_link_pose_w.cpu().numpy()
            r_vel = robot.data.root_link_vel_w.cpu().numpy()
            b_pose = robot.data.body_link_pose_w.cpu().numpy()
            o_pose = obj_ent.data.root_link_pose_w.cpu().numpy()
            o_vel = obj_ent.data.root_link_vel_w.cpu().numpy()

            state_buf["hand_joint_pos"].append(h_q.astype(np.float32))
            state_buf["hand_joint_vel"].append(h_dq.astype(np.float32))
            state_buf["wrist_pos"].append(r_pose[:, :3].astype(np.float32))
            state_buf["wrist_quat_wxyz"].append(r_pose[:, 3:7].astype(np.float32))
            state_buf["wrist_lin_vel"].append(r_vel[:, :3].astype(np.float32))
            state_buf["wrist_ang_vel"].append(r_vel[:, 3:6].astype(np.float32))
            state_buf["body_pos"].append(b_pose[:, :, :3].astype(np.float32))
            state_buf["body_quat_wxyz"].append(b_pose[:, :, 3:7].astype(np.float32))
            state_buf["object_pos"].append(o_pose[:, :3].astype(np.float32))
            state_buf["object_quat_wxyz"].append(o_pose[:, 3:7].astype(np.float32))
            state_buf["object_lin_vel_w"].append(o_vel[:, :3].astype(np.float32))
            state_buf["object_ang_vel_w"].append(o_vel[:, 3:6].astype(np.float32))

            for k in (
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
                arr = tf[k].cpu().numpy()
                state_buf[k].append(arr if arr.dtype == np.bool_ else arr.astype(np.float32))
            if self.cfg.include_619:
                state_buf["tactile_619_obj_normal"].append(
                    tf["tactile_619_obj_normal"].cpu().numpy().astype(np.float32)
                )
                state_buf["tactile_619_net_normal"].append(
                    tf["tactile_619_net_normal"].cpu().numpy().astype(np.float32)
                )

        _capture_state()

        wrist_pos_t = torch.tensor(wrist_pos_pad, device=dev, dtype=torch.float32)
        wrist_quat_t = torch.tensor(wrist_quat_pad, device=dev, dtype=torch.float32)
        finger_q_t = torch.tensor(finger_q_pad, device=dev, dtype=torch.float32)

        for k in range(max_t):
            # Target command for transition state[k] -> state[k+1] is reference[k+1].
            w_p = wrist_pos_t[:, k + 1, :]
            w_q = wrist_quat_t[:, k + 1, :]
            f_q = finger_q_t[:, k + 1, :]

            act_buf["action_wrist_target_pos"].append(w_p.cpu().numpy().astype(np.float32))
            act_buf["action_wrist_target_quat_wxyz"].append(w_q.cpu().numpy().astype(np.float32))
            act_buf["action_finger_target_pos"].append(f_q.cpu().numpy().astype(np.float32))

            sim.data.mocap_pos[:, mocap_id] = w_p
            sim.data.mocap_quat[:, mocap_id] = w_q
            robot.data.write_ctrl(f_q)
            for _ in range(decimation):
                sim.step()
            scene.update(dt=decimation * self.cfg.physics_dt)

            act_buf["ctrl_applied"].append(
                sim.data.ctrl[:, robot.indexing.ctrl_ids].cpu().numpy().astype(np.float32)
            )
            act_buf["actuator_force"].append(
                sim.data.actuator_force[:, robot.indexing.ctrl_ids].cpu().numpy().astype(np.float32)
            )
            _capture_state()

        # Stack [max_S, n_envs, ...] -> transpose to [n_envs, max_S, ...] and slice to exact episode length.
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

            # Build full 27-DoF joint_pos / joint_vel = [wrist_pos(3), wrist_quat_or_vel, hand(21)]
            # Explicitly: joint_pos_28 = [wrist_pos(3), wrist_quat(4), hand_21], joint_vel_27 = [wrist_vel(6), hand_vel(21)]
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
                    executor_type="scripted",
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
