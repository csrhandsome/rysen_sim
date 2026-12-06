"""Shared Stage D physical execution evaluation metrics (D1 Scripted & D2 RL)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..robot.apex_model import FINGER_NAMES, FINGER_PAD_MAP, TACTILE_PAD_BODIES
from ..schemas import ExecutionMetrics, PHASE_TO_ID


@dataclass
class EvalCriteriaConfig:
    lift_min_height_m: float = 0.10
    hold_max_slip_m: float = 0.045
    transfer_max_pos_err_m: float = 0.075
    min_sustained_contact_ratio: float = 0.75
    contact_force_thresh_n: float = 0.10


def compute_region_forces_from_pads(pad_obj_force_w: np.ndarray) -> np.ndarray:
    """Aggregate (S, 16, 3) pad forces into 6 anatomical regions: [palm, thumb, index, middle, ring, pinky]."""
    pad_idx = {pad: idx for idx, pad in enumerate(TACTILE_PAD_BODIES)}
    regions = [pad_obj_force_w[:, pad_idx["right_palm_tactile"], :]]
    for finger in FINGER_NAMES:
        cols = [pad_idx[p] for p in FINGER_PAD_MAP[finger]]
        regions.append(pad_obj_force_w[:, cols, :].sum(axis=1))
    return np.stack(regions, axis=1)  # (S, 6, 3)


def compute_execution_metrics(
    *,
    phase_id: np.ndarray,
    obj_pos: np.ndarray,
    obj_quat_wxyz: np.ndarray,
    wrist_pos: np.ndarray,
    pad_obj_force_w: np.ndarray,
    tactile_619_obj: np.ndarray,
    actuator_force: np.ndarray,
    obj_goal_pose: np.ndarray,
    criteria: EvalCriteriaConfig | None = None,
) -> ExecutionMetrics:
    """Compute physical lift, hold-slip, transfer, and 6-region sustained contact metrics."""
    cfg = criteria or EvalCriteriaConfig()
    init_obj_z = float(obj_pos[0, 2])
    lift_mask = phase_id == PHASE_TO_ID["lift"]
    hold_mask = phase_id == PHASE_TO_ID["hold"]
    trans_mask = phase_id == PHASE_TO_ID["transfer"]
    lht_mask = lift_mask | hold_mask | trans_mask

    if np.any(lift_mask):
        lift_end_idx = int(np.where(lift_mask)[0][-1])
        lift_height_m = float(obj_pos[lift_end_idx, 2] - init_obj_z)
    else:
        lift_height_m = float(obj_pos[-1, 2] - init_obj_z)

    if np.any(hold_mask):
        hold_indices = np.where(hold_mask)[0]
        hold_min_height_m = float(obj_pos[hold_indices, 2].min() - init_obj_z)
        rel_hold = obj_pos[hold_indices] - wrist_pos[hold_indices]
        hold_slip_m = float(np.linalg.norm(rel_hold - rel_hold[0:1], axis=-1).max())
    else:
        hold_min_height_m = lift_height_m
        hold_slip_m = 0.0

    final_obj_pos = obj_pos[-1]
    final_obj_quat = obj_quat_wxyz[-1]
    transfer_pos_err_m = float(np.linalg.norm(final_obj_pos - obj_goal_pose[:3]))
    r_act = Rotation.from_quat(final_obj_quat, scalar_first=True)
    r_goal = Rotation.from_quat(obj_goal_pose[3:7], scalar_first=True)
    transfer_rot_err_deg = float(np.rad2deg((r_act.inv() * r_goal).magnitude()))

    region_forces = compute_region_forces_from_pads(pad_obj_force_w)  # (S, 6, 3)
    region_mag = np.linalg.norm(region_forces, axis=-1)  # (S, 6)
    active_regions_per_step = (region_mag >= cfg.contact_force_thresh_n).sum(axis=-1)

    if np.any(lht_mask):
        lht_contacts = active_regions_per_step[lht_mask]
        sustained_contact_ratio = float(np.mean(lht_contacts >= 2))
        min_lht_z = float(obj_pos[lht_mask, 2].min())
        dropped = (
            (min_lht_z - init_obj_z < 0.03 and lift_height_m < 0.05)
            or (float(obj_pos[-1, 2] - init_obj_z) < 0.04)
            or (active_regions_per_step[-1] < 1)
        )
    else:
        sustained_contact_ratio = 0.0
        dropped = True

    peak_619 = float(tactile_619_obj.max()) if tactile_619_obj.size > 0 else 0.0
    total_obj_f = region_mag.sum(axis=-1)
    nonzero_f = total_obj_f[total_obj_f > cfg.contact_force_thresh_n]
    mean_obj_force = float(nonzero_f.mean()) if nonzero_f.size > 0 else 0.0
    peak_tau = float(np.abs(actuator_force).max()) if actuator_force.size > 0 else 0.0

    reasons: list[str] = []
    if lift_height_m < cfg.lift_min_height_m:
        reasons.append(f"insufficient_lift({lift_height_m:.3f}m)")
    if hold_slip_m > cfg.hold_max_slip_m:
        reasons.append(f"hold_slip({hold_slip_m:.3f}m)")
    if transfer_pos_err_m > cfg.transfer_max_pos_err_m:
        reasons.append(f"transfer_err({transfer_pos_err_m:.3f}m)")
    if sustained_contact_ratio < cfg.min_sustained_contact_ratio:
        reasons.append(f"lost_contact({sustained_contact_ratio:.2f})")
    if dropped:
        reasons.append("dropped")

    return ExecutionMetrics(
        lift_height_m=lift_height_m,
        hold_min_height_m=hold_min_height_m,
        hold_slip_m=hold_slip_m,
        transfer_pos_err_m=transfer_pos_err_m,
        transfer_rot_err_deg=transfer_rot_err_deg,
        sustained_contact_ratio=sustained_contact_ratio,
        peak_tactile_619_force_n=peak_619,
        mean_object_force_n=mean_obj_force,
        peak_actuator_torque_nm=peak_tau,
        dropped=bool(dropped),
        success=bool(len(reasons) == 0),
        failure_reason="; ".join(reasons),
    )
