"""Stage-by-stage failure diagnostics, split physical/tactile metrics, and full telemetry audit."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..dataset.storage import DatasetReader
from ..schemas import PHASE_TO_ID
from .metrics import EvalCriteriaConfig, compute_region_forces_from_pads


_REQUIRED_STATE_ARRAYS: tuple[str, ...] = (
    "timestamps_s",
    "phase_id",
    "reference_frame",
    "hand_joint_pos",
    "hand_joint_vel",
    "wrist_pos",
    "wrist_quat_wxyz",
    "wrist_lin_vel",
    "wrist_ang_vel",
    "joint_pos",
    "joint_vel",
    "body_pos",
    "body_quat_wxyz",
    "object_pos",
    "object_quat_wxyz",
    "object_lin_vel_w",
    "object_ang_vel_w",
)
_REQUIRED_ACTION_ARRAYS: tuple[str, ...] = (
    "action_wrist_target_pos",
    "action_wrist_target_quat_wxyz",
    "action_finger_target_pos",
    "ctrl_applied",
)
_REQUIRED_TORQUE_ARRAYS: tuple[str, ...] = (
    "actuator_force",
    "qfrc_actuator",
    "qfrc_constraint",
    "qfrc_bias",
    "qfrc_passive",
)
_REQUIRED_FORCE_ARRAYS: tuple[str, ...] = (
    "wrist_wrench_constraint",
    "tactile_pad_obj_force_w",
    "tactile_pad_net_force_w",
    "tactile_pad_contact_pos",
    "tactile_pad_contact_valid",
    "tactile_finger_obj_force_w",
)
_REQUIRED_TACTILE_619_ARRAYS: tuple[str, ...] = (
    "tactile_619_obj_normal",
    "tactile_619_net_normal",
    "tactile_619_names",
)


def is_physical_grasp_success(
    ep: dict[str, np.ndarray],
    metrics: dict[str, Any],
    criteria: EvalCriteriaConfig | None = None,
) -> bool:
    """Pure physical grasp-lift-hold-transfer success independent of 2-region tactile pad criteria."""
    cfg = criteria or EvalCriteriaConfig()
    obj_pos = ep["object_pos"]
    init_z = float(obj_pos[0, 2])
    final_lift_m = float(obj_pos[-1, 2] - init_z)
    lift_h = float(metrics["lift_height_m"])
    hold_min_h = float(metrics["hold_min_height_m"])
    hold_slip = float(metrics["hold_slip_m"])
    transfer_err = float(metrics["transfer_pos_err_m"])
    return bool(
        lift_h >= cfg.lift_min_height_m
        and hold_min_h >= 0.04
        and final_lift_m >= 0.04
        and hold_slip <= cfg.hold_max_slip_m
        and transfer_err <= cfg.transfer_max_pos_err_m
    )


def _quat_angle_deg(q0_wxyz: np.ndarray, q1_wxyz: np.ndarray) -> np.ndarray:
    """Compute geodesic angle in degrees between reference quaternion q0 and batch q1 (N, 4)."""
    r0 = Rotation.from_quat(q0_wxyz, scalar_first=True)
    r1 = Rotation.from_quat(q1_wxyz, scalar_first=True)
    return np.rad2deg((r0.inv() * r1).magnitude())


def diagnose_dataset(
    dataset_dir: Path,
    *,
    criteria: EvalCriteriaConfig | None = None,
    max_examples_per_cat: int = 4,
) -> dict[str, Any]:
    """Analyze separated physical/tactile rates, stage-by-stage failures, and full telemetry."""
    cfg = criteria or EvalCriteriaConfig()
    reader = DatasetReader(dataset_dir)
    n_total = len(reader.manifest)

    strict_count = 0
    phys_count = 0
    tactile_2reg_count = 0
    tactile_619_nz_count = 0
    phys_and_tac2_count = 0
    phys_and_tac619_count = 0

    fail_cat_counts: Counter[str] = Counter()
    fail_cat_by_type: dict[str, Counter[str]] = defaultdict(Counter)
    fail_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Telemetry verification over strict-successful & physically-successful trajectories.
    schema_missing_keys: Counter[str] = Counter()
    schema_bad_shape_eps: list[str] = []
    schema_nonfinite_eps: list[str] = []
    succ_telemetry: dict[str, list[float]] = defaultdict(list)
    phys_succ_tactile_619_active_fracs: list[float] = []
    phys_succ_tactile_619_mean_active_cnt: list[float] = []
    squeeze_err_pass: list[float] = []
    squeeze_err_fail_squeeze: list[float] = []

    for row in reader.manifest:
        _, ep, ref, cand = reader.load_pair(row.episode_id)
        s_cnt = int(ep["timestamps_s"].shape[0])
        t_cnt = int(ep["actuator_force"].shape[0])

        # Schema completeness check
        expected_groups = (
            _REQUIRED_STATE_ARRAYS
            + _REQUIRED_ACTION_ARRAYS
            + _REQUIRED_TORQUE_ARRAYS
            + _REQUIRED_FORCE_ARRAYS
            + _REQUIRED_TACTILE_619_ARRAYS
        )
        for k in expected_groups:
            if k not in ep:
                schema_missing_keys[k] += 1
        if s_cnt != t_cnt + 1 or s_cnt != ref.num_states:
            schema_bad_shape_eps.append(row.episode_id)
        for k, arr in ep.items():
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                schema_nonfinite_eps.append(f"{row.episode_id}:{k}")
                break

        phys_ok = is_physical_grasp_success(ep, row.metrics, cfg)
        tac2_ok = float(row.metrics["sustained_contact_ratio"]) >= cfg.min_sustained_contact_ratio
        has_619 = "tactile_619_obj_normal" in ep

        phase_id = ep["phase_id"]
        pre_close_m = phase_id <= PHASE_TO_ID["pregrasp"]
        close_m = phase_id == PHASE_TO_ID["close"]
        squeeze_m = phase_id == PHASE_TO_ID["squeeze"]
        cs_m = close_m | squeeze_m
        lht_m = phase_id >= PHASE_TO_ID["lift"]

        if has_619 and np.any(lht_m):
            tac619_lht = ep["tactile_619_obj_normal"][lht_m]
            tac619_nz = bool(float(tac619_lht.max()) > 0.05)
        else:
            tac619_lht = np.zeros((0, 619), dtype=np.float32)
            tac619_nz = False

        if row.success:
            strict_count += 1
        if phys_ok:
            phys_count += 1
            if tac2_ok:
                phys_and_tac2_count += 1
            if tac619_nz:
                phys_and_tac619_count += 1
            if tac619_lht.shape[0] > 0:
                active_619_per_step = (tac619_lht > 0.01).sum(axis=-1)
                phys_succ_tactile_619_active_fracs.append(float(np.mean(active_619_per_step > 0)))
                phys_succ_tactile_619_mean_active_cnt.append(float(np.mean(active_619_per_step)))
        if tac2_ok:
            tactile_2reg_count += 1
        if tac619_nz:
            tactile_619_nz_count += 1

        obj_pos = ep["object_pos"]
        obj_quat = ep["object_quat_wxyz"]
        pad_f = ep["tactile_pad_obj_force_w"]
        region_forces = compute_region_forces_from_pads(pad_f)
        region_mag = np.linalg.norm(region_forces, axis=-1)  # (S, 6)
        active_regions = (region_mag >= cfg.contact_force_thresh_n).sum(axis=-1)
        total_pad_force = np.linalg.norm(pad_f, axis=-1).sum(axis=-1)

        # Squeeze command error (action_finger_target_pos[t] - actual hand_joint_pos[t+1, active_16])
        if np.any(squeeze_m[:-1]):
            sqz_t = np.where(squeeze_m[:-1])[0]
            # Map hand_joint_pos(21) -> active_16 by excluding coupled joints: indices of ACTIVE_FINGER_JOINTS
            # In ALL_HAND_JOINTS (21), coupled indices are 4, 8, 12, 16, 20.
            active_idx = [i for i in range(21) if i not in (4, 8, 12, 16, 20)]
            q_err_sqz = np.abs(
                ep["action_finger_target_pos"][sqz_t] - ep["hand_joint_pos"][sqz_t + 1][:, active_idx]
            ).mean()
        else:
            q_err_sqz = 0.0

        if row.success:
            squeeze_err_pass.append(float(q_err_sqz))
            succ_telemetry["max_actuator_torque_nm"].append(float(np.abs(ep["actuator_force"]).max()))
            succ_telemetry["max_qfrc_actuator_nm"].append(float(np.abs(ep["qfrc_actuator"]).max()))
            succ_telemetry["max_wrist_wrench"].append(float(np.abs(ep["wrist_wrench_constraint"]).max()))
            succ_telemetry["mean_total_pad_force_lht_n"].append(float(total_pad_force[lht_m].mean()))
            if has_619:
                succ_telemetry["peak_tactile_619_obj_n"].append(float(ep["tactile_619_obj_normal"].max()))
                succ_telemetry["mean_active_taxels_619_lht"].append(
                    float((ep["tactile_619_obj_normal"][lht_m] > 0.01).sum(axis=-1).mean())
                )
            continue

        # --- Stage-by-stage root cause attribution for failed episodes ---
        obj_disp = np.linalg.norm(obj_pos - obj_pos[0:1], axis=-1)
        obj_rot_deg = _quat_angle_deg(obj_quat[0], obj_quat)

        pre_disp = float(obj_disp[pre_close_m].max()) if np.any(pre_close_m) else 0.0
        pre_rot = float(obj_rot_deg[pre_close_m].max()) if np.any(pre_close_m) else 0.0
        pre_force = float(total_pad_force[pre_close_m].max()) if np.any(pre_close_m) else 0.0

        close_end_disp = float(obj_disp[close_m][-1]) if np.any(close_m) else pre_disp
        sqz_end_idx = int(np.where(squeeze_m)[0][-1]) if np.any(squeeze_m) else (
            int(np.where(close_m)[0][-1]) if np.any(close_m) else 0
        )
        sqz_end_disp = float(obj_disp[sqz_end_idx])
        sqz_end_reg = int(active_regions[sqz_end_idx])
        sqz_end_force = float(total_pad_force[sqz_end_idx])
        max_cs_reg = int(active_regions[cs_m].max()) if np.any(cs_m) else 0
        max_cs_force = float(total_pad_force[cs_m].max()) if np.any(cs_m) else 0.0
        max_lift_z = float((obj_pos[lht_m, 2] - obj_pos[0, 2]).max()) if np.any(lht_m) else 0.0

        cand_lift_dz = float(cand.retargeting_error.get("native_eval_lift_dz_m", 0.0)) if cand else 0.0
        cand_qp_err = float(cand.retargeting_error.get("coarse_qp_err", 0.0)) if cand else 0.0

        if phys_ok:
            cat = "criteria_false_reject"
        elif pre_disp > 0.015 or pre_rot > 15.0:
            cat = "approach_collision"
        elif max_lift_z >= 0.03 or float(row.metrics["lift_height_m"]) >= 0.03:
            cat = "lift_hold_transfer_drop"
        elif close_end_disp > 0.035 or sqz_end_disp > 0.045 or (max_cs_reg == 0 and max_cs_force < 0.10):
            cat = "close_failure"
        elif max_cs_reg >= 2 or sqz_end_reg >= 2:
            cat = "insufficient_squeeze_force"
            squeeze_err_fail_squeeze.append(float(q_err_sqz))
        else:
            cat = "poor_grasp_pose"

        fail_cat_counts[cat] += 1
        fail_cat_by_type[row.grasp_type][cat] += 1
        if len(fail_examples[cat]) < max_examples_per_cat:
            fail_examples[cat].append(
                {
                    "ref_id": row.ref_id,
                    "grasp_type": row.grasp_type,
                    "failure_reason": row.failure_reason,
                    "pre_disp_m": round(pre_disp, 4),
                    "pre_rot_deg": round(pre_rot, 2),
                    "pre_force_n": round(pre_force, 3),
                    "close_end_disp_m": round(close_end_disp, 4),
                    "sqz_end_disp_m": round(sqz_end_disp, 4),
                    "sqz_end_reg": sqz_end_reg,
                    "max_cs_reg": max_cs_reg,
                    "sqz_end_force_n": round(sqz_end_force, 2),
                    "max_lift_z_m": round(max_lift_z, 4),
                    "lift_height_m": round(float(row.metrics["lift_height_m"]), 4),
                    "hold_slip_m": round(float(row.metrics["hold_slip_m"]), 4),
                    "transfer_err_m": round(float(row.metrics["transfer_pos_err_m"]), 4),
                    "sustained_contact_ratio": round(float(row.metrics["sustained_contact_ratio"]), 3),
                    "cand_native_lift_m": round(cand_lift_dz, 4),
                    "cand_qp_err": round(cand_qp_err, 4),
                    "sqz_mean_q_err_rad": round(float(q_err_sqz), 4),
                }
            )

    return {
        "dataset_dir": str(dataset_dir),
        "num_episodes": n_total,
        "metrics_separated": {
            "physical_grasp_success": phys_count,
            "physical_grasp_success_rate": phys_count / max(n_total, 1),
            "tactile_2region_ok": tactile_2reg_count,
            "tactile_2region_rate": tactile_2reg_count / max(n_total, 1),
            "tactile_619_nonzero_lht": tactile_619_nz_count,
            "tactile_619_nonzero_rate": tactile_619_nz_count / max(n_total, 1),
            "joint_strict_success": strict_count,
            "joint_strict_success_rate": strict_count / max(n_total, 1),
            "phys_and_tac2": phys_and_tac2_count,
            "phys_and_tac619": phys_and_tac619_count,
            "phys_succ_mean_619_active_step_frac": (
                float(np.mean(phys_succ_tactile_619_active_fracs))
                if phys_succ_tactile_619_active_fracs
                else 0.0
            ),
            "phys_succ_mean_619_active_taxels": (
                float(np.mean(phys_succ_tactile_619_mean_active_cnt))
                if phys_succ_tactile_619_mean_active_cnt
                else 0.0
            ),
        },
        "failure_breakdown": {
            "total_strict_failed": n_total - strict_count,
            "counts": dict(fail_cat_counts),
            "by_grasp_type": {k: dict(v) for k, v in sorted(fail_cat_by_type.items())},
            "squeeze_q_err_mean_rad_pass": float(np.mean(squeeze_err_pass)) if squeeze_err_pass else 0.0,
            "squeeze_q_err_mean_rad_fail_squeeze": (
                float(np.mean(squeeze_err_fail_squeeze)) if squeeze_err_fail_squeeze else 0.0
            ),
            "examples": dict(fail_examples),
        },
        "telemetry_audit": {
            "missing_required_keys": dict(schema_missing_keys),
            "bad_shape_episodes": schema_bad_shape_eps,
            "nonfinite_episodes": schema_nonfinite_eps,
            "strict_success_telemetry_summary": {
                k: {
                    "min": float(np.min(v)),
                    "mean": float(np.mean(v)),
                    "max": float(np.max(v)),
                }
                for k, v in succ_telemetry.items()
                if v
            },
        },
    }
