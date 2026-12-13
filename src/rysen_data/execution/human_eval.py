"""Adapted evaluation metrics for human-HOI trajectories (physical, tracking, tactile, throughput)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..dataset.storage import DatasetReader, load_reference_npz
from ..robot.apex_model import ACTIVE_FINGER_JOINTS, ALL_HAND_JOINTS
from ..schemas import PHASE_TO_ID
from .diagnostics import is_physical_grasp_success
from .metrics import compute_region_forces_from_pads


_ACTIVE_IN_21 = [ALL_HAND_JOINTS.index(j) for j in ACTIVE_FINGER_JOINTS]


def evaluate_human_hoi_dataset(
    dataset_dir: Path,
    run_dir: Path,
    *,
    wall_time_s: float | None = None,
    contact_thresh_n: float = 0.10,
) -> dict[str, Any]:
    """Compute adapted task success, tracking error, tactile coverage, and valid throughput."""
    reader = DatasetReader(dataset_dir)
    refs_dir = run_dir / "references"

    n_total = len(reader.manifest)
    strict_succ = 0
    phys_succ = 0
    adapted_succ = 0

    wrist_pos_errs_mm: list[float] = []
    wrist_rot_errs_deg: list[float] = []
    finger_q_errs_rad: list[float] = []
    obj_final_errs_m: list[float] = []
    lift_heights_m: list[float] = []

    tac619_active_eps = 0
    reg2_active_eps = 0
    active_taxel_counts: list[float] = []
    peak_619_list: list[float] = []
    mean_force_list: list[float] = []

    total_frames = 0
    valid_frames = 0

    for row in reader.manifest:
        ep = reader.load_episode(row.episode_id)
        ref = load_reference_npz(refs_dir / f"{row.ref_id}.npz")
        n_states = int(ep["object_pos"].shape[0])
        total_frames += n_states

        if row.success:
            strict_succ += 1
        if is_physical_grasp_success(ep, row.metrics):
            phys_succ += 1

        # Adapted human-HOI task criteria:
        ref_lift = max(0.03, float(ref.metadata.get("ref_lift_m", 0.10)))
        lift_thresh = min(0.10, max(0.05, 0.5 * ref_lift))
        obj_pos = ep["object_pos"]
        init_z = float(obj_pos[0, 2])
        max_lift = float(obj_pos[:, 2].max() - init_z)
        final_lift = float(obj_pos[-1, 2] - init_z)
        final_err = float(np.linalg.norm(obj_pos[-1] - ref.object_goal_pose[:3]))

        pad_f = ep["tactile_pad_obj_force_w"]
        reg_mag = np.linalg.norm(compute_region_forces_from_pads(pad_f), axis=-1)
        active_regs = (reg_mag >= contact_thresh_n).sum(axis=-1)

        lht_mask = (ep["phase_id"] >= PHASE_TO_ID["lift"])
        if not np.any(lht_mask):
            lht_mask = np.ones(n_states, dtype=bool)
        sustained_2reg = float(np.mean(active_regs[lht_mask] >= 2)) if np.any(lht_mask) else 0.0
        not_dropped = (final_lift >= 0.03) and (active_regs[-1] >= 1 or final_lift >= 0.04)

        is_adapted = (max_lift >= lift_thresh) and (final_err <= 0.10) and not_dropped
        if is_adapted:
            adapted_succ += 1
            valid_frames += n_states

        # Tracking errors against continuous reference
        s_cmp = min(n_states, ref.num_states)
        wp_err = np.linalg.norm(ep["wrist_pos"][:s_cmp] - ref.wrist_pos_ref[:s_cmp], axis=-1)
        wrist_pos_errs_mm.append(float(wp_err.mean() * 1000.0))

        r_act = Rotation.from_quat(ep["wrist_quat_wxyz"][:s_cmp], scalar_first=True)
        r_ref = Rotation.from_quat(ref.wrist_quat_wxyz_ref[:s_cmp], scalar_first=True)
        wrist_rot_errs_deg.append(float(np.rad2deg((r_act.inv() * r_ref).magnitude()).mean()))

        fq_act = ep["hand_joint_pos"][:s_cmp][:, _ACTIVE_IN_21]
        fq_err = np.abs(fq_act - ref.finger_qpos_ref[:s_cmp])
        finger_q_errs_rad.append(float(fq_err.mean()))

        obj_final_errs_m.append(final_err)
        lift_heights_m.append(max_lift)

        # Tactile coverage
        t619 = ep.get("tactile_619_obj_normal")
        if t619 is not None and t619.size > 0:
            pk = float(t619.max())
            peak_619_list.append(pk)
            if pk > 0.05:
                tac619_active_eps += 1
            taxels_per_step = (t619[lht_mask] > 0.01).sum(axis=-1)
            active_taxel_counts.append(float(taxels_per_step.mean()))
        if sustained_2reg >= 0.50:
            reg2_active_eps += 1
        mean_force_list.append(float(row.metrics.get("mean_object_force_n", 0.0)))

    throughput: dict[str, Any] = {
        "total_frames": total_frames,
        "valid_frames": valid_frames,
    }
    if wall_time_s is not None and wall_time_s > 0.0:
        throughput["wall_time_s"] = float(wall_time_s)
        throughput["valid_episodes_per_min"] = float(adapted_succ / wall_time_s * 60.0)
        throughput["valid_frames_per_sec"] = float(valid_frames / wall_time_s)
        throughput["total_frames_per_sec"] = float(total_frames / wall_time_s)

    return {
        "dataset_dir": str(dataset_dir),
        "num_episodes": n_total,
        "success_rates": {
            "adapted_human_hoi_success": f"{adapted_succ}/{n_total} ({(adapted_succ / max(n_total, 1)):.2%})",
            "physical_grasp_success": f"{phys_succ}/{n_total} ({(phys_succ / max(n_total, 1)):.2%})",
            "strict_dgn_success": f"{strict_succ}/{n_total} ({(strict_succ / max(n_total, 1)):.2%})",
        },
        "tracking_errors": {
            "wrist_pos_mean_mm": float(np.mean(wrist_pos_errs_mm)) if wrist_pos_errs_mm else 0.0,
            "wrist_rot_mean_deg": float(np.mean(wrist_rot_errs_deg)) if wrist_rot_errs_deg else 0.0,
            "finger_q_mae_rad": float(np.mean(finger_q_errs_rad)) if finger_q_errs_rad else 0.0,
            "object_final_pos_err_m": float(np.mean(obj_final_errs_m)) if obj_final_errs_m else 0.0,
            "max_lift_mean_m": float(np.mean(lift_heights_m)) if lift_heights_m else 0.0,
        },
        "tactile_coverage": {
            "tactile_619_gt_0.05N_eps": f"{tac619_active_eps}/{n_total} ({(tac619_active_eps / max(n_total, 1)):.2%})",
            "sustained_2region_contact_eps": f"{reg2_active_eps}/{n_total} ({(reg2_active_eps / max(n_total, 1)):.2%})",
            "mean_active_taxels_lht": float(np.mean(active_taxel_counts)) if active_taxel_counts else 0.0,
            "mean_peak_tactile_619_n": float(np.mean(peak_619_list)) if peak_619_list else 0.0,
            "mean_obj_force_n": float(np.mean(mean_force_list)) if mean_force_list else 0.0,
        },
        "throughput": throughput,
    }
