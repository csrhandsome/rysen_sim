"""Stage C clean-room continuous SE(3) + 16-DoF finger motion planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..robot.apex_model import ACTIVE_FINGER_JOINTS, ACTIVE_JOINT_LOWER, ACTIVE_JOINT_UPPER
from ..schemas import GraspCandidate, GraspTaxonomyEntry, ObjectRecord, PHASE_TO_ID, ReferenceTrajectory
from .collision import SceneCollisionChecker


@dataclass
class MotionPlannerConfig:
    control_hz: float = 50.0
    init_hold_s: float = 0.10
    approach_s: float = 1.00
    pregrasp_s: float = 0.30
    close_s: float = 0.60
    squeeze_s: float = 0.40
    lift_s: float = 0.80
    hold_s: float = 0.50
    transfer_s: float = 1.00
    include_place_release: bool = False
    place_s: float = 0.70
    release_s: float = 0.40
    max_lin_vel: float = 0.45
    max_ang_vel: float = 2.50
    max_lin_acc: float = 1.80
    max_joint_vel: float = 3.50
    lift_height_range: tuple[float, float] = (0.15, 0.22)
    transfer_xy_range: float = 0.12
    transfer_z_delta_range: tuple[float, float] = (-0.03, 0.06)
    transfer_rot_perturb_deg: float = 20.0
    workspace_min: tuple[float, float, float] = (-0.40, -0.40, 0.035)
    workspace_max: tuple[float, float, float] = (0.40, 0.40, 0.55)
    table_z: float = 0.0
    rrt_max_iters: int = 350
    approach_mode: str = "random_init"  # "random_init" | "pregrasp_standoff"


def _min_jerk(u: np.ndarray) -> np.ndarray:
    """C2 smooth minimum-jerk time scaling s(u) in [0, 1]."""
    u = np.clip(u, 0.0, 1.0)
    return 10.0 * (u**3) - 15.0 * (u**4) + 6.0 * (u**5)


def _slerp_quats(q0_wxyz: np.ndarray, q1_wxyz: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Exact unit quaternion SLERP using scipy Slerp."""
    r0 = Rotation.from_quat(q0_wxyz, scalar_first=True)
    r1 = Rotation.from_quat(q1_wxyz, scalar_first=True)
    if float((r0.inv() * r1).magnitude()) < 1e-6:
        return np.tile(r0.as_quat(scalar_first=True), (len(s), 1)).astype(np.float32)
    key_rots = Rotation.concatenate([r0, r1])
    slerp = Slerp([0.0, 1.0], key_rots)
    return slerp(np.clip(s, 0.0, 1.0)).as_quat(scalar_first=True).astype(np.float32)


def _compute_segment_steps(
    base_duration_s: float,
    control_hz: float,
    dist_m: float,
    ang_rad: float,
    max_dq_rad: float,
    cfg: MotionPlannerConfig,
) -> int:
    # Peak velocity of minimum-jerk profile is 1.875 * delta / T; peak accel is ~5.77 * delta / T^2.
    t_vel = 1.875 * dist_m / max(cfg.max_lin_vel, 1e-4)
    t_ang = 1.875 * ang_rad / max(cfg.max_ang_vel, 1e-4)
    t_acc = np.sqrt(5.78 * dist_m / max(cfg.max_lin_acc, 1e-4))
    t_jnt = 1.875 * max_dq_rad / max(cfg.max_joint_vel, 1e-4)
    t_req = max(base_duration_s, t_vel, t_ang, t_acc, t_jnt, 2.0 / control_hz)
    return max(2, int(np.ceil(t_req * control_hz)))


def _sample_open_fingers(rng: np.random.Generator) -> np.ndarray:
    q = np.zeros(16, dtype=np.float32)
    for i, name in enumerate(ACTIVE_FINGER_JOINTS):
        if name == "right_thumb_j0":
            q[i] = float(rng.uniform(0.75, 1.35))
        elif name.endswith("_j0"):
            q[i] = float(rng.uniform(-0.08, 0.08))
        else:
            q[i] = float(rng.uniform(0.02, 0.18))
    return np.clip(q, ACTIVE_JOINT_LOWER, ACTIVE_JOINT_UPPER)


def _plan_collision_free_path(
    checker: SceneCollisionChecker,
    p_start: np.ndarray,
    q_start: np.ndarray,
    p_goal: np.ndarray,
    q_goal: np.ndarray,
    obj_top_z: float,
    cfg: MotionPlannerConfig,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Plan a collision-free SE(3) waypoint sequence from p_start to p_goal."""
    # 1. Direct path check to collision-free standoff (no endpoint skipping).
    if checker.is_segment_valid(p_start, q_start, p_goal, q_goal, allow_object_contact=False):
        return [(p_start, q_start), (p_goal, q_goal)]

    # 2. High-clearance overhead detour waypoint.
    r0 = Rotation.from_quat(q_start, scalar_first=True)
    r1 = Rotation.from_quat(q_goal, scalar_first=True)
    q_mid = (r0 * ((r0.inv() * r1) ** 0.5)).as_quat(scalar_first=True)
    for z_extra in (0.10, 0.16, 0.22):
        p_mid = 0.5 * (p_start + p_goal)
        p_mid[2] = max(p_start[2], p_goal[2], obj_top_z + z_extra)
        if p_mid[2] <= cfg.workspace_max[2]:
            if checker.is_segment_valid(
                p_start, q_start, p_mid, q_mid, allow_object_contact=False
            ) and checker.is_segment_valid(
                p_mid, q_mid, p_goal, q_goal, allow_object_contact=False
            ):
                return [(p_start, q_start), (p_mid, q_mid), (p_goal, q_goal)]

    # 3. 3D RRT-Connect fallback in position space + SLERP orientation.
    nodes_a: list[tuple[np.ndarray, int]] = [(p_start.copy(), -1)]
    nodes_b: list[tuple[np.ndarray, int]] = [(p_goal.copy(), -1)]
    step_r = 0.045
    lo = np.asarray(cfg.workspace_min, dtype=np.float64)
    hi = np.asarray(cfg.workspace_max, dtype=np.float64)
    total_d = max(float(np.linalg.norm(p_goal - p_start)), 1e-6)

    def _quat_at(pos: np.ndarray) -> np.ndarray:
        alpha = float(np.clip(np.linalg.norm(pos - p_start) / total_d, 0.0, 1.0))
        return (r0 * ((r0.inv() * r1) ** alpha)).as_quat(scalar_first=True)

    swapped = False
    for _ in range(cfg.rrt_max_iters):
        p_rand = rng.uniform(lo, hi) if rng.random() > 0.2 else (
            nodes_b[0][0] if not swapped else nodes_a[0][0]
        )
        pts_a = np.stack([n[0] for n in nodes_a], axis=0)
        near_idx = int(np.argmin(np.linalg.norm(pts_a - p_rand[None, :], axis=-1)))
        p_near = nodes_a[near_idx][0]
        diff = p_rand - p_near
        d = float(np.linalg.norm(diff))
        p_new = p_near + (diff / max(d, 1e-8)) * min(d, step_r)
        q_near = _quat_at(p_near)
        q_new = _quat_at(p_new)
        if checker.is_segment_valid(p_near, q_near, p_new, q_new, allow_object_contact=False):
            new_idx = len(nodes_a)
            nodes_a.append((p_new, near_idx))
            # Try connecting tree B toward p_new.
            pts_b = np.stack([n[0] for n in nodes_b], axis=0)
            b_idx = int(np.argmin(np.linalg.norm(pts_b - p_new[None, :], axis=-1)))
            p_b = nodes_b[b_idx][0]
            q_b = _quat_at(p_b)
            if checker.is_segment_valid(p_b, q_b, p_new, q_new, allow_object_contact=False):
                # Reconstruct full path.
                path_a: list[np.ndarray] = []
                cur = new_idx
                while cur >= 0:
                    path_a.append(nodes_a[cur][0])
                    cur = nodes_a[cur][1]
                path_a.reverse()

                path_b: list[np.ndarray] = []
                cur = b_idx
                while cur >= 0:
                    path_b.append(nodes_b[cur][0])
                    cur = nodes_b[cur][1]

                if swapped:
                    full_pos = path_b[::-1] + path_a[::-1]
                else:
                    full_pos = path_a + path_b
                # Shortcut smooth.
                wp_list = [(p, _quat_at(p)) for p in full_pos]
                wp_list[0] = (p_start, q_start)
                wp_list[-1] = (p_goal, q_goal)
                smoothed = [wp_list[0]]
                i = 0
                while i < len(wp_list) - 1:
                    j = len(wp_list) - 1
                    while j > i + 1:
                        if checker.is_segment_valid(
                            wp_list[i][0],
                            wp_list[i][1],
                            wp_list[j][0],
                            wp_list[j][1],
                            allow_object_contact=False,
                        ):
                            break
                        j -= 1
                    smoothed.append(wp_list[j])
                    i = j
                return smoothed
        nodes_a, nodes_b = nodes_b, nodes_a
        swapped = not swapped
    return None


class TrajectoryPlanner:
    """Generates smooth multi-stage SE(3) + 16-DoF reference trajectories from GraspCandidate."""

    def __init__(self, cfg: MotionPlannerConfig | None = None) -> None:
        self.cfg = cfg or MotionPlannerConfig()

    def plan(
        self,
        candidate: GraspCandidate,
        obj: ObjectRecord,
        taxonomy: GraspTaxonomyEntry,
        *,
        episode_idx: int = 0,
        rng: np.random.Generator | None = None,
    ) -> ReferenceTrajectory:
        rng = rng or np.random.default_rng()
        ref_id = f"{candidate.grasp_id}__ep{episode_idx:02d}"
        obj_init_pose = np.asarray(candidate.object_initial_pose, dtype=np.float64)
        checker = SceneCollisionChecker(
            obj,
            obj_init_pose,
            taxonomy,
            table_z=self.cfg.table_z,
        )
        obj_top_z = float(checker.obj_aabb_max[2])

        pre_pos = np.asarray(candidate.pregrasp_wrist_pose[:3], dtype=np.float64)
        pre_quat = np.asarray(candidate.pregrasp_wrist_pose[3:7], dtype=np.float64)
        pre_q = np.asarray(candidate.pregrasp_finger_qpos, dtype=np.float64)

        grp_pos = np.asarray(candidate.grasp_wrist_pose[:3], dtype=np.float64)
        grp_quat = np.asarray(candidate.grasp_wrist_pose[3:7], dtype=np.float64)
        grp_q = np.asarray(candidate.grasp_finger_qpos, dtype=np.float64)

        sqz_pos = np.asarray(candidate.squeeze_wrist_pose[:3], dtype=np.float64)
        sqz_quat = np.asarray(candidate.squeeze_wrist_pose[3:7], dtype=np.float64)
        sqz_q = np.asarray(candidate.squeeze_finger_qpos, dtype=np.float64)

        if self.cfg.approach_mode not in ("random_init", "pregrasp_standoff"):
            raise ValueError(f"Unsupported approach_mode: {self.cfg.approach_mode}")

        # Compute collision-free standoff pose behind pregrasp along approach axis (biased upward).
        backoff = pre_pos - grp_pos
        bn = float(np.linalg.norm(backoff))
        if bn < 1e-5:
            palm_rot = Rotation.from_quat(pre_quat, scalar_first=True).as_matrix()
            backoff_dir = -palm_rot[:, 0]
        else:
            backoff_dir = backoff / bn
        backoff_dir[2] = max(backoff_dir[2], 0.25)
        backoff_dir /= max(float(np.linalg.norm(backoff_dir)), 1e-8)

        d_off_candidates = (
            (0.08, 0.06, 0.10, 0.12, 0.04, 0.0)
            if self.cfg.approach_mode == "pregrasp_standoff"
            else (0.0, 0.03, 0.055, 0.085, 0.12)
        )
        standoff_pos = None
        for d_off in d_off_candidates:
            cand_s = np.clip(
                pre_pos + d_off * backoff_dir,
                self.cfg.workspace_min,
                self.cfg.workspace_max,
            )
            if checker.is_state_valid(
                cand_s, pre_quat, allow_object_contact=False, object_clearance_m=0.003
            ) and (
                d_off == 0.0
                or checker.is_segment_valid(
                    cand_s,
                    pre_quat,
                    pre_pos,
                    pre_quat,
                    allow_object_contact=False,
                    object_clearance_m=0.002,
                    skip_final_endpoint=True,
                )
            ):
                standoff_pos = cand_s
                break
        if standoff_pos is None:
            standoff_pos = np.clip(
                pre_pos + 0.08 * backoff_dir + np.array([0.0, 0.0, 0.04], dtype=np.float64),
                self.cfg.workspace_min,
                self.cfg.workspace_max,
            )

        if self.cfg.approach_mode == "pregrasp_standoff":
            init_pos = standoff_pos.copy()
            init_quat = pre_quat.copy()
            init_q = pre_q.copy()
            mid_pos = 0.5 * (standoff_pos + pre_pos)
            standoff_pos = mid_pos
            approach_wps = [(init_pos, init_quat), (standoff_pos, pre_quat)]
        else:
            # Sample random collision-free initial pose around pregrasp hemisphere.
            init_pos = None
            init_quat = None
            for _ in range(80):
                az = float(rng.uniform(-np.pi, np.pi))
                rad = float(rng.uniform(0.14, 0.26))
                p_cand = np.array(
                    [
                        obj_init_pose[0] + rad * np.cos(az),
                        obj_init_pose[1] + rad * np.sin(az),
                        float(rng.uniform(max(self.cfg.table_z + 0.14, obj_top_z + 0.04), obj_top_z + 0.24)),
                    ],
                    dtype=np.float64,
                )
                p_cand = np.clip(p_cand, self.cfg.workspace_min, self.cfg.workspace_max)
                perturb = Rotation.from_rotvec(rng.normal(0.0, 0.25, size=3))
                q_cand = (perturb * Rotation.from_quat(pre_quat, scalar_first=True)).as_quat(
                    scalar_first=True
                )
                if checker.is_state_valid(p_cand, q_cand, allow_object_contact=False, object_clearance_m=0.03):
                    init_pos = p_cand
                    init_quat = q_cand
                    break

            if init_pos is None or init_quat is None:
                return self._failed_trajectory(ref_id, candidate, obj_init_pose, "failed_random_init")

            init_q = _sample_open_fingers(rng)
            approach_wps = _plan_collision_free_path(
                checker, init_pos, init_quat, standoff_pos, pre_quat, obj_top_z, self.cfg, rng
            )
            if approach_wps is None:
                return self._failed_trajectory(ref_id, candidate, obj_init_pose, "failed_approach_rrt")

        # Assemble trajectory segments.
        pos_segs: list[np.ndarray] = []
        quat_segs: list[np.ndarray] = []
        q_segs: list[np.ndarray] = []
        phase_segs: list[np.ndarray] = []

        def _append_segment(
            phase_name: str,
            p0: np.ndarray,
            q0_rot: np.ndarray,
            j0: np.ndarray,
            p1: np.ndarray,
            q1_rot: np.ndarray,
            j1: np.ndarray,
            base_s: float,
            *,
            include_start: bool = False,
        ) -> None:
            dist = float(np.linalg.norm(p1 - p0))
            ang = float((Rotation.from_quat(q0_rot, scalar_first=True).inv() * Rotation.from_quat(q1_rot, scalar_first=True)).magnitude())
            max_dq = float(np.max(np.abs(j1 - j0)))
            n_steps = _compute_segment_steps(
                base_s, self.cfg.control_hz, dist, ang, max_dq, self.cfg
            )
            u = np.linspace(0.0 if include_start else 1.0 / n_steps, 1.0, n_steps if include_start else n_steps)
            s = _min_jerk(u)
            pos = ((1.0 - s[:, None]) * p0[None, :] + s[:, None] * p1[None, :]).astype(np.float32)
            quats = _slerp_quats(q0_rot, q1_rot, s)
            jnts = ((1.0 - s[:, None]) * j0[None, :] + s[:, None] * j1[None, :]).astype(np.float32)
            phases = np.full(len(s), PHASE_TO_ID[phase_name], dtype=np.int32)
            pos_segs.append(pos)
            quat_segs.append(quats)
            q_segs.append(jnts)
            phase_segs.append(phases)

        # Stage 1: random_init hold
        n_init = max(2, int(round(self.cfg.init_hold_s * self.cfg.control_hz)))
        pos_segs.append(np.tile(init_pos.astype(np.float32), (n_init, 1)))
        quat_segs.append(np.tile(init_quat.astype(np.float32), (n_init, 1)))
        q_segs.append(np.tile(init_q.astype(np.float32), (n_init, 1)))
        phase_segs.append(np.full(n_init, PHASE_TO_ID["random_init"], dtype=np.int32))

        # Stage 2: approach (collision-free waypoints -> pregrasp pose, keeping fingers open)
        n_legs = len(approach_wps) - 1
        leg_s = self.cfg.approach_s / max(n_legs, 1)
        for li in range(n_legs):
            p_a, q_a = approach_wps[li]
            p_b, q_b = approach_wps[li + 1]
            _append_segment("approach", p_a, q_a, init_q, p_b, q_b, init_q, leg_s)

        # Stage 3: pregrasp (smoothly move standoff -> pregrasp while preshaping fingers)
        _append_segment("pregrasp", standoff_pos, pre_quat, init_q, pre_pos, pre_quat, pre_q, self.cfg.pregrasp_s)

        # Stage 4: close (pregrasp -> grasp)
        _append_segment("close", pre_pos, pre_quat, pre_q, grp_pos, grp_quat, grp_q, self.cfg.close_s)

        # Stage 5: squeeze (grasp -> squeeze)
        _append_segment("squeeze", grp_pos, grp_quat, grp_q, sqz_pos, sqz_quat, sqz_q, self.cfg.squeeze_s)

        # Stage 6: lift
        lift_dz = float(rng.uniform(*self.cfg.lift_height_range))
        lift_pos = sqz_pos + np.array([0.0, 0.0, lift_dz], dtype=np.float64)
        lift_pos[2] = min(lift_pos[2], self.cfg.workspace_max[2])
        _append_segment("lift", sqz_pos, sqz_quat, sqz_q, lift_pos, sqz_quat, sqz_q, self.cfg.lift_s)

        # Stage 7: hold
        _append_segment("hold", lift_pos, sqz_quat, sqz_q, lift_pos, sqz_quat, sqz_q, self.cfg.hold_s)

        # Stage 8: transfer
        dx = float(rng.uniform(-self.cfg.transfer_xy_range, self.cfg.transfer_xy_range))
        dy = float(rng.uniform(-self.cfg.transfer_xy_range, self.cfg.transfer_xy_range))
        dz = float(rng.uniform(*self.cfg.transfer_z_delta_range))
        trans_pos = np.clip(
            lift_pos + np.array([dx, dy, dz], dtype=np.float64),
            [self.cfg.workspace_min[0], self.cfg.workspace_min[1], self.cfg.table_z + 0.12],
            self.cfg.workspace_max,
        )
        ang_rad = np.deg2rad(float(rng.uniform(-self.cfg.transfer_rot_perturb_deg, self.cfg.transfer_rot_perturb_deg)))
        axis = rng.normal(0.0, 1.0, size=3)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm < 1e-6:
            axis = np.array([0.0, 0.0, 1.0])
        else:
            axis /= axis_norm
        r_sqz = Rotation.from_quat(sqz_quat, scalar_first=True)
        r_trans = Rotation.from_rotvec(axis * ang_rad) * r_sqz
        trans_quat = r_trans.as_quat(scalar_first=True)
        _append_segment("transfer", lift_pos, sqz_quat, sqz_q, trans_pos, trans_quat, sqz_q, self.cfg.transfer_s)

        # Optional Stage 9 & 10: place + release
        if self.cfg.include_place_release:
            place_pos = trans_pos.copy()
            place_pos[2] = max(self.cfg.table_z + 0.05, grp_pos[2] + 0.005)
            _append_segment("place", trans_pos, trans_quat, sqz_q, place_pos, trans_quat, sqz_q, self.cfg.place_s)
            _append_segment("release", place_pos, trans_quat, sqz_q, place_pos, trans_quat, init_q, self.cfg.release_s)

        # Compute expected object goal pose from rigid wrist transfer delta.
        delta_rot = r_trans * r_sqz.inv()
        r_obj0 = Rotation.from_quat(obj_init_pose[3:7], scalar_first=True)
        obj_rel = obj_init_pose[:3] - sqz_pos
        obj_goal_pos = trans_pos + delta_rot.apply(obj_rel)
        obj_goal_quat = (delta_rot * r_obj0).as_quat(scalar_first=True)
        obj_goal_pose = np.concatenate([obj_goal_pos, obj_goal_quat]).astype(np.float64)

        wrist_pos_ref = np.concatenate(pos_segs, axis=0).astype(np.float32)
        wrist_quat_ref = np.concatenate(quat_segs, axis=0).astype(np.float32)
        finger_qpos_ref = np.concatenate(q_segs, axis=0).astype(np.float32)
        phase_id = np.concatenate(phase_segs, axis=0).astype(np.int32)
        timestamps_s = np.arange(len(phase_id), dtype=np.float64) / float(self.cfg.control_hz)

        return ReferenceTrajectory(
            ref_id=ref_id,
            grasp_id=candidate.grasp_id,
            object_id=candidate.object_id,
            grasp_type=candidate.grasp_type,
            template_id=candidate.template_id,
            control_hz=float(self.cfg.control_hz),
            object_initial_pose=obj_init_pose,
            object_goal_pose=obj_goal_pose,
            timestamps_s=timestamps_s,
            phase_id=phase_id,
            wrist_pos_ref=wrist_pos_ref,
            wrist_quat_wxyz_ref=wrist_quat_ref,
            finger_qpos_ref=finger_qpos_ref,
            planner_status="valid",
            failure_reason="",
            metadata={
                "num_approach_waypoints": len(approach_wps),
                "lift_dz_m": lift_dz,
                "transfer_delta_m": (trans_pos - lift_pos).tolist(),
            },
        )

    @staticmethod
    def _failed_trajectory(
        ref_id: str,
        candidate: GraspCandidate,
        obj_init_pose: np.ndarray,
        reason: str,
    ) -> ReferenceTrajectory:
        return ReferenceTrajectory(
            ref_id=ref_id,
            grasp_id=candidate.grasp_id,
            object_id=candidate.object_id,
            grasp_type=candidate.grasp_type,
            template_id=candidate.template_id,
            control_hz=50.0,
            object_initial_pose=obj_init_pose,
            object_goal_pose=obj_init_pose.copy(),
            timestamps_s=np.zeros((0,), dtype=np.float64),
            phase_id=np.zeros((0,), dtype=np.int32),
            wrist_pos_ref=np.zeros((0, 3), dtype=np.float32),
            wrist_quat_wxyz_ref=np.zeros((0, 4), dtype=np.float32),
            finger_qpos_ref=np.zeros((0, 16), dtype=np.float32),
            planner_status="failed",
            failure_reason=reason,
        )
