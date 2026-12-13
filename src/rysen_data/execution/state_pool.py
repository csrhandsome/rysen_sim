"""Physics-consistent multi-point Reference State Initialization (RSI) from rollouts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..schemas import PHASE_TO_ID, ReferenceTrajectory
from .metrics import compute_region_forces_from_pads


RSI_PHASE_TAGS: tuple[str, ...] = ("pregrasp", "close", "lift", "hold")
RSI_PHASE_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(RSI_PHASE_TAGS)}


@dataclass
class PhysicsStateSnapshot:
    """Physical and controller state recorded during a MuJoCo rollout."""

    ref_idx: int
    phase_tag: str
    step_t: int
    wrist_pose: np.ndarray        # (7,) [x,y,z,qw,qx,qy,qz]
    wrist_vel_w: np.ndarray       # (6,) [vx,vy,vz,wx,wy,wz] world frame
    hand_qpos_21: np.ndarray      # (21,) canonical ALL_HAND_JOINTS
    hand_qvel_21: np.ndarray      # (21,) canonical ALL_HAND_JOINTS
    obj_pose: np.ndarray          # (7,) [x,y,z,qw,qx,qy,qz]
    obj_vel_w: np.ndarray         # (6,) [vx,vy,vz,wx,wy,wz] world frame
    mocap_pos: np.ndarray         # (3,)
    mocap_quat_wxyz: np.ndarray   # (4,)
    ctrl_16: np.ndarray           # (16,) active finger actuators
    recorded_pad_force_sum_n: float
    d1_success: bool
    # Prefix accumulators over [0 .. step_t] matching metrics.py exact definitions
    prefix_lift_height_m: float
    prefix_min_lht_z: float
    prefix_lht_steps: int
    prefix_lht_contact_steps: int
    prefix_hold_started: bool
    prefix_hold_rel0: np.ndarray  # (3,)
    prefix_hold_slip_max: float
    previous_residual: np.ndarray
    smoothed_residual: np.ndarray


class PhysicsStatePool:
    """Index physical rollout snapshots by reference and phase."""

    def __init__(
        self,
        num_refs: int,
        by_ref: dict[int, dict[str, list[PhysicsStateSnapshot]]],
        summary: dict[str, Any],
    ) -> None:
        self.num_refs = int(num_refs)
        self.by_ref = by_ref
        self.summary = summary
        self.all_snapshots: list[PhysicsStateSnapshot] = []
        # Map (ref_idx, phase_idx) -> list[flat_idx]
        self.flat_indices: dict[tuple[int, int], list[int]] = {}
        for r_idx, phase_map in by_ref.items():
            for p_tag, snaps in phase_map.items():
                p_i = RSI_PHASE_TO_IDX[p_tag]
                bucket = self.flat_indices.setdefault((r_idx, p_i), [])
                for snap in snaps:
                    bucket.append(len(self.all_snapshots))
                    self.all_snapshots.append(snap)


def _compute_prefix_accumulators(
    *,
    step_t: int,
    phase_id: np.ndarray,
    obj_pos: np.ndarray,
    wrist_pos: np.ndarray,
    active_regions: np.ndarray,
    lift_end_idx: int,
) -> tuple[float, float, int, int, bool, np.ndarray, float]:
    """Compute metrics.py-consistent accumulators on states [0 .. step_t] inclusive."""
    init_obj_z = float(obj_pos[0, 2])
    sl = slice(0, step_t + 1)
    ph_pre = phase_id[sl]
    obj_pre = obj_pos[sl]
    w_pre = wrist_pos[sl]
    reg_pre = active_regions[sl]

    if step_t >= lift_end_idx:
        prefix_lift_height_m = float(obj_pos[lift_end_idx, 2] - init_obj_z)
    else:
        prefix_lift_height_m = -1.0e9

    lht_mask = ph_pre >= PHASE_TO_ID["lift"]
    if np.any(lht_mask):
        prefix_min_lht_z = float(obj_pre[lht_mask, 2].min())
        prefix_lht_steps = int(np.sum(lht_mask))
        prefix_lht_contact_steps = int(np.sum(reg_pre[lht_mask] >= 2))
    else:
        prefix_min_lht_z = 1.0e9
        prefix_lht_steps = 0
        prefix_lht_contact_steps = 0

    hold_mask = ph_pre == PHASE_TO_ID["hold"]
    if np.any(hold_mask):
        h_idx = np.where(hold_mask)[0]
        rel = obj_pre[h_idx] - w_pre[h_idx]
        prefix_hold_started = True
        prefix_hold_rel0 = rel[0].astype(np.float32)
        prefix_hold_slip_max = float(np.linalg.norm(rel - rel[0:1], axis=-1).max())
    else:
        prefix_hold_started = False
        prefix_hold_rel0 = np.zeros(3, dtype=np.float32)
        prefix_hold_slip_max = 0.0

    return (
        prefix_lift_height_m,
        prefix_min_lht_z,
        prefix_lht_steps,
        prefix_lht_contact_steps,
        prefix_hold_started,
        prefix_hold_rel0,
        prefix_hold_slip_max,
    )


def build_state_pool_from_dataset(
    dataset_dir: Path,
    references: list[ReferenceTrajectory],
    *,
    contact_force_thresh_n: float = 0.10,
    residual_ema_alpha: float = 0.60,
    successful_only: bool = False,
    filter_degraded: bool = False,
) -> PhysicsStatePool:
    """Build a multi-phase state pool from recorded execution episodes."""
    dataset_dir = Path(dataset_dir).resolve()
    manifest_success: dict[str, bool] = {}
    manifest_path = dataset_dir / "manifest.jsonl"
    if manifest_path.exists():
        import json

        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    manifest_success[row["episode_id"]] = bool(row.get("success", False))

    by_ref: dict[int, dict[str, list[PhysicsStateSnapshot]]] = {}
    phase_counts = {p: 0 for p in RSI_PHASE_TAGS}
    pass_counts = {p: 0 for p in RSI_PHASE_TAGS}
    fail_counts = {p: 0 for p in RSI_PHASE_TAGS}
    refs_covered = 0

    for r_idx, ref in enumerate(references):
        ep_id = f"ep_{ref.ref_id}"
        ep_path = dataset_dir / "episodes" / f"{ep_id}.npz"
        if not ep_path.exists():
            continue

        d1_succ = manifest_success.get(ep_id, False)
        if successful_only and not d1_succ:
            continue
        with np.load(ep_path, allow_pickle=False) as d:
            phase_id = np.asarray(d["phase_id"], dtype=np.int32)
            obj_pos = np.asarray(d["object_pos"], dtype=np.float32)
            obj_quat = np.asarray(d["object_quat_wxyz"], dtype=np.float32)
            obj_lin_v = np.asarray(d["object_lin_vel_w"], dtype=np.float32)
            obj_ang_v = np.asarray(d["object_ang_vel_w"], dtype=np.float32)
            wrist_pos = np.asarray(d["wrist_pos"], dtype=np.float32)
            wrist_quat = np.asarray(d["wrist_quat_wxyz"], dtype=np.float32)
            wrist_lin_v = np.asarray(d["wrist_lin_vel"], dtype=np.float32)
            wrist_ang_v = np.asarray(d["wrist_ang_vel"], dtype=np.float32)
            hand_q21 = np.asarray(d["hand_joint_pos"], dtype=np.float32)
            hand_dq21 = np.asarray(d["hand_joint_vel"], dtype=np.float32)
            act_w_pos = np.asarray(d["action_wrist_target_pos"], dtype=np.float32)
            act_w_quat = np.asarray(d["action_wrist_target_quat_wxyz"], dtype=np.float32)
            ctrl_applied = np.asarray(d["ctrl_applied"], dtype=np.float32)
            pad_f = np.asarray(d["tactile_pad_obj_force_w"], dtype=np.float32)
            residuals = np.asarray(d["action_policy"], dtype=np.float32) if "action_policy" in d else None

        num_s = int(phase_id.shape[0])
        if num_s < 4:
            continue

        pad_mag_sum = np.linalg.norm(pad_f, axis=-1).sum(axis=-1)
        region_forces = compute_region_forces_from_pads(pad_f)
        active_regions = (np.linalg.norm(region_forces, axis=-1) >= contact_force_thresh_n).sum(axis=-1)
        init_obj_z = float(obj_pos[0, 2])

        lift_indices = np.where(phase_id == PHASE_TO_ID["lift"])[0]
        lift_end_idx = int(lift_indices[-1]) if len(lift_indices) > 0 else (num_s - 1)

        candidates_t: list[tuple[str, int]] = []
        # 1. pregrasp start
        pg_idx = np.where(phase_id == PHASE_TO_ID["pregrasp"])[0]
        if len(pg_idx) > 0:
            t_pg = int(pg_idx[0])
            if filter_degraded:
                pg_ok = (
                    np.isfinite(obj_pos[t_pg]).all()
                    and np.linalg.norm(obj_pos[t_pg, :2] - obj_pos[0, :2]) <= 0.025
                    and obj_pos[t_pg, 2] >= init_obj_z - 0.015
                )
            else:
                pg_ok = np.isfinite(obj_pos[t_pg]).all() and obj_pos[t_pg, 2] >= init_obj_z - 0.04
            if pg_ok:
                candidates_t.append(("pregrasp", t_pg))
        # 2. ~40% into close (active grasp formation, includes recoverable failures)
        cl_idx = np.where(phase_id == PHASE_TO_ID["close"])[0]
        if len(cl_idx) > 0:
            t_cl = int(cl_idx[min(len(cl_idx) - 1, int(0.4 * len(cl_idx)))])
            if filter_degraded:
                cl_ok = (
                    np.linalg.norm(obj_pos[t_cl, :2] - obj_pos[0, :2]) <= 0.025
                    and obj_pos[t_cl, 2] >= init_obj_z - 0.015
                )
            else:
                cl_ok = obj_pos[t_cl, 2] >= init_obj_z - 0.03
            if cl_ok:
                candidates_t.append(("close", t_cl))
        # 3. ~25% into lift (object engaged and ascending)
        if len(lift_indices) > 0:
            t_lf = int(lift_indices[min(len(lift_indices) - 1, int(0.25 * len(lift_indices)))])
            if filter_degraded:
                lf_ok = d1_succ or (
                    obj_pos[t_lf, 2] >= init_obj_z + 0.003
                    and pad_mag_sum[t_lf] >= 0.10
                    and active_regions[t_lf] >= 1
                )
            else:
                lf_ok = obj_pos[t_lf, 2] >= init_obj_z - 0.01 and (active_regions[t_lf] >= 1 or d1_succ)
            if lf_ok:
                candidates_t.append(("lift", t_lf))
        # 4. hold start (stability / transfer recovery)
        ho_idx = np.where(phase_id == PHASE_TO_ID["hold"])[0]
        if len(ho_idx) > 0:
            t_ho = int(ho_idx[0])
            min_ho_dz = 0.06 if filter_degraded else 0.04
            if obj_pos[t_ho, 2] - init_obj_z >= min_ho_dz and active_regions[t_ho] >= 1:
                candidates_t.append(("hold", t_ho))

        if not candidates_t and filter_degraded and len(pg_idx) > 0:
            t_pg = int(pg_idx[0])
            if np.isfinite(obj_pos[t_pg]).all() and obj_pos[t_pg, 2] >= init_obj_z - 0.04:
                candidates_t.append(("pregrasp", t_pg))

        if not candidates_t:
            continue

        ref_buckets: dict[str, list[PhysicsStateSnapshot]] = {}
        smoothed_residual = np.zeros(22, dtype=np.float32)
        residual_step = 0
        for p_tag, t in sorted(candidates_t, key=lambda candidate: candidate[1]):
            if t >= num_s - 1:
                continue
            if t > 0:
                m_pos = act_w_pos[t - 1].astype(np.float32)
                m_quat = act_w_quat[t - 1].astype(np.float32)
                c16 = ctrl_applied[t - 1].astype(np.float32)
            else:
                m_pos = wrist_pos[0].astype(np.float32)
                m_quat = wrist_quat[0].astype(np.float32)
                c16 = ref.finger_qpos_ref[0].astype(np.float32)

            previous_residual = np.zeros_like(smoothed_residual)
            if residuals is not None and t > 0:
                for residual in residuals[residual_step:t]:
                    smoothed_residual = (
                        residual_ema_alpha * residual
                        + (1.0 - residual_ema_alpha) * smoothed_residual
                    )
                residual_step = t
                previous_residual = residuals[t - 1]

            (
                pre_lift_h,
                pre_min_lht_z,
                pre_lht_n,
                pre_lht_c,
                pre_hold_started,
                pre_hold_rel0,
                pre_hold_slip,
            ) = _compute_prefix_accumulators(
                step_t=t,
                phase_id=phase_id,
                obj_pos=obj_pos,
                wrist_pos=wrist_pos,
                active_regions=active_regions,
                lift_end_idx=lift_end_idx,
            )

            snap = PhysicsStateSnapshot(
                ref_idx=r_idx,
                phase_tag=p_tag,
                step_t=t,
                wrist_pose=np.concatenate([wrist_pos[t], wrist_quat[t]], axis=-1).astype(np.float32),
                wrist_vel_w=np.concatenate([wrist_lin_v[t], wrist_ang_v[t]], axis=-1).astype(np.float32),
                hand_qpos_21=hand_q21[t].astype(np.float32),
                hand_qvel_21=hand_dq21[t].astype(np.float32),
                obj_pose=np.concatenate([obj_pos[t], obj_quat[t]], axis=-1).astype(np.float32),
                obj_vel_w=np.concatenate([obj_lin_v[t], obj_ang_v[t]], axis=-1).astype(np.float32),
                mocap_pos=m_pos,
                mocap_quat_wxyz=m_quat,
                ctrl_16=c16,
                recorded_pad_force_sum_n=float(pad_mag_sum[t]),
                d1_success=d1_succ,
                prefix_lift_height_m=pre_lift_h,
                prefix_min_lht_z=pre_min_lht_z,
                prefix_lht_steps=pre_lht_n,
                prefix_lht_contact_steps=pre_lht_c,
                prefix_hold_started=pre_hold_started,
                prefix_hold_rel0=pre_hold_rel0,
                prefix_hold_slip_max=pre_hold_slip,
                previous_residual=previous_residual,
                smoothed_residual=smoothed_residual.copy(),
            )
            ref_buckets.setdefault(p_tag, []).append(snap)
            phase_counts[p_tag] += 1
            if d1_succ:
                pass_counts[p_tag] += 1
            else:
                fail_counts[p_tag] += 1

        if ref_buckets:
            by_ref[r_idx] = ref_buckets
            refs_covered += 1

    summary = {
        "dataset_dir": str(dataset_dir),
        "refs_total": len(references),
        "refs_covered": refs_covered,
        "total_snapshots": int(sum(phase_counts.values())),
        "phase_counts": phase_counts,
        "d1_pass_snapshots": pass_counts,
        "d1_fail_snapshots": fail_counts,
    }
    return PhysicsStatePool(len(references), by_ref, summary)


def add_successful_rollouts(
    pool: PhysicsStatePool,
    dataset_dir: Path,
    references: list[ReferenceTrajectory],
    *,
    residual_ema_alpha: float,
    filter_degraded: bool = False,
) -> PhysicsStatePool:
    extra = build_state_pool_from_dataset(
        dataset_dir,
        references,
        residual_ema_alpha=residual_ema_alpha,
        successful_only=True,
        filter_degraded=filter_degraded,
    )
    if not extra.all_snapshots:
        raise ValueError(f"No successful snapshots found in {dataset_dir}")
    by_ref = {idx: {phase: list(snaps) for phase, snaps in phases.items()} for idx, phases in pool.by_ref.items()}
    for idx, phases in extra.by_ref.items():
        for phase, snaps in phases.items():
            by_ref.setdefault(idx, {}).setdefault(phase, []).extend(snaps)
    summary = {
        **pool.summary,
        "refs_covered": len(by_ref),
        "total_snapshots": len(pool.all_snapshots) + len(extra.all_snapshots),
        "phase_counts": {
            phase: pool.summary["phase_counts"][phase] + extra.summary["phase_counts"][phase]
            for phase in RSI_PHASE_TAGS
        },
        "additional_successful_rollouts": extra.summary,
    }
    return PhysicsStatePool(pool.num_refs, by_ref, summary)


def slice_state_pool_for_references(
    full_pool: PhysicsStatePool,
    full_references: list[ReferenceTrajectory],
    sub_references: list[ReferenceTrajectory],
) -> PhysicsStatePool:
    """Subset and re-index a preloaded PhysicsStatePool to match a shard's sub_references."""
    old_idx_by_ref_id = {ref.ref_id: idx for idx, ref in enumerate(full_references)}
    sub_by_ref: dict[int, dict[str, list[PhysicsStateSnapshot]]] = {}
    phase_counts = {p: 0 for p in RSI_PHASE_TAGS}
    pass_counts = {p: 0 for p in RSI_PHASE_TAGS}
    fail_counts = {p: 0 for p in RSI_PHASE_TAGS}
    refs_covered = 0

    for new_idx, ref in enumerate(sub_references):
        old_idx = old_idx_by_ref_id.get(ref.ref_id)
        if old_idx is None:
            continue
        phase_map = full_pool.by_ref.get(old_idx)
        if not phase_map:
            continue
        ref_buckets: dict[str, list[PhysicsStateSnapshot]] = {}
        for p_tag, snaps in phase_map.items():
            remapped = [replace(snap, ref_idx=new_idx) for snap in snaps]
            if not remapped:
                continue
            ref_buckets[p_tag] = remapped
            phase_counts[p_tag] += len(remapped)
            for snap in remapped:
                if snap.d1_success:
                    pass_counts[p_tag] += 1
                else:
                    fail_counts[p_tag] += 1
        if ref_buckets:
            sub_by_ref[new_idx] = ref_buckets
            refs_covered += 1

    summary = {
        **full_pool.summary,
        "refs_total": len(sub_references),
        "refs_covered": refs_covered,
        "total_snapshots": int(sum(phase_counts.values())),
        "phase_counts": phase_counts,
        "d1_pass_snapshots": pass_counts,
        "d1_fail_snapshots": fail_counts,
    }
    return PhysicsStatePool(len(sub_references), sub_by_ref, summary)
