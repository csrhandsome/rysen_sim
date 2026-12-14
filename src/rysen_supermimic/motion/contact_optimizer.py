"""MuJoCo collision-clearance refinement for retargeted PenSpinReference trajectories."""

from __future__ import annotations

import mujoco as mj
import numpy as np

from ..assets.apex_mjlab import get_apex_fixed_spec
from ..assets.hand import (
    APEX_ACTIVE_JOINTS,
    APEX_ACTIVE_LOWER,
    APEX_ACTIVE_UPPER,
    APEX_ALL_JOINTS,
    APEX_HAND_LINK_NAMES,
    APEX_PAD_SITES,
    PALM_ORIGIN,
    PALM_QUAT,
    expand_active_to_21,
)
from ..assets.pen import get_tracking_pen_spec
from .reference import PenSpinReference


def refine_contacts_mujoco(
    ref: PenSpinReference,
    *,
    max_iters: int = 40,
    min_clearance_m: float = -0.0002,
    contact_thresh_m: float = 0.0035,
) -> tuple[PenSpinReference, dict[str, float]]:
    """Resolve MuJoCo finger-pen interpenetration and extract exact physical link/contact states."""
    hand = get_apex_fixed_spec(tactiles_619=False)
    palm = hand.body("right_palm_link")
    palm.pos = list(PALM_ORIGIN)
    palm.quat = list(PALM_QUAT)
    pen = get_tracking_pen_spec(mass=0.030)
    hand.attach(pen, prefix="object_", frame=hand.worldbody.add_frame())
    model = hand.compile()
    data = mj.MjData(model)

    active_jids = np.array([model.joint(n).id for n in APEX_ACTIVE_JOINTS])
    all_jids = np.array([model.joint(n).id for n in APEX_ALL_JOINTS])
    active_dofadr = model.jnt_dofadr[active_jids]
    all_qadr = model.jnt_qposadr[all_jids]
    obj_qadr = model.joint("object_cube_freejoint").qposadr.item()
    palm_id = model.body("right_palm_link").id
    link_ids = np.array([model.body(n).id for n in APEX_HAND_LINK_NAMES])
    pad_sids = np.array([model.site(n).id for n in APEX_PAD_SITES])
    pen_geoms = {
        model.geom("object_cube").id,
        model.geom("object_A_bottom").id,
        model.geom("object_A_top").id,
    }

    finger_names = ("thumb", "index", "middle", "ring", "pinky")
    finger_geoms: list[set[int]] = [set() for _ in range(5)]
    for gid in range(model.ngeom):
        gname = model.geom(gid).name
        for fi, fname in enumerate(finger_names):
            if f"right_{fname}_" in gname:
                finger_geoms[fi].add(gid)

    palm_pos_w = np.array(PALM_ORIGIN, dtype=np.float64)
    mj.mj_resetData(model, data)
    mj.mj_forward(model, data)
    palm_rot_w = data.xmat[palm_id].reshape(3, 3).copy()

    T = ref.time.shape[0]
    q16 = ref.hand_ctrl.copy()
    pen_pos_l = ref.pen_pos.copy()
    jacp = np.zeros((3, model.nv))

    penetrations_before = 0
    penetrations_after = 0
    min_dist_overall = 1.0

    def _project_frame(t: int, n_iters: int, record_before: bool) -> None:
        nonlocal penetrations_before
        Rl = np.zeros(9)
        mj.mju_quat2Mat(Rl, ref.pen_quat[t].astype(np.float64))
        R_pen_w = palm_rot_w @ Rl.reshape(3, 3)
        mj_q = np.zeros(4, dtype=np.float64)
        mj.mju_mat2Quat(mj_q, R_pen_w.reshape(9))

        for it in range(n_iters):
            p_w = palm_pos_w + palm_rot_w @ pen_pos_l[t]
            data.qpos[all_qadr] = expand_active_to_21(q16[t])
            data.qpos[obj_qadr : obj_qadr + 3] = p_w
            data.qpos[obj_qadr + 3 : obj_qadr + 7] = mj_q
            mj.mj_forward(model, data)

            worst_dist = 0.0
            finger_best: dict[int, tuple[float, int, np.ndarray, np.ndarray]] = {}
            palm_push = np.zeros(3, dtype=np.float64)
            palm_depth = 0.0
            for c_idx in range(data.ncon):
                con = data.contact[c_idx]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 in pen_geoms and g2 not in pen_geoms:
                    robot_geom = g2
                    push_dir = con.frame[:3].copy()  # points pen -> robot
                elif g2 in pen_geoms and g1 not in pen_geoms:
                    robot_geom = g1
                    push_dir = -con.frame[:3].copy()
                else:
                    continue
                if con.dist < min_clearance_m:
                    if record_before and it == 0:
                        penetrations_before += 1
                    worst_dist = min(worst_dist, float(con.dist))
                    f_idx = next((fi for fi in range(5) if robot_geom in finger_geoms[fi]), -1)
                    if f_idx >= 0:
                        prev = finger_best.get(f_idx)
                        if prev is None or con.dist < prev[0]:
                            finger_best[f_idx] = (float(con.dist), robot_geom, con.pos.copy(), push_dir)
                    else:
                        d_pen = float(min_clearance_m - con.dist)
                        if d_pen > palm_depth:
                            palm_depth = d_pen
                            palm_push = -push_dir

            if worst_dist >= min_clearance_m:
                break

            dq16 = np.zeros(16, dtype=np.float64)
            residual_push = np.zeros(3, dtype=np.float64)
            residual_depth = 0.0
            for _fi, (dist_val, r_geom, c_pos, p_dir) in finger_best.items():
                bid = int(model.geom_bodyid[r_geom])
                jacp.fill(0.0)
                mj.mj_jac(model, data, jacp, None, c_pos, bid)
                j_active = jacp[:, active_dofadr]
                depth = (min_clearance_m - dist_val) + 0.0004
                grad = j_active.T @ p_dir
                denom = float(np.dot(grad, grad)) + 1e-4
                dq_step = 0.65 * (depth / denom) * grad
                dq16 += dq_step
                # If finger joint DOF cannot move in p_dir (e.g. proximal or joint limit), push pen instead.
                q_next = np.clip(q16[t] + dq_step, APEX_ACTIVE_LOWER, APEX_ACTIVE_UPPER)
                actual_disp = float(np.dot(grad, q_next - q16[t]))
                unresolved = max(0.0, depth - actual_disp)
                if unresolved > residual_depth:
                    residual_depth = unresolved
                    residual_push = -p_dir

            q16[t] = np.clip(q16[t] + dq16, APEX_ACTIVE_LOWER, APEX_ACTIVE_UPPER)
            if palm_depth > 0.0:
                pen_pos_l[t] += (palm_rot_w.T @ (0.70 * palm_depth * palm_push)).astype(np.float32)
            elif residual_depth > 0.0 and it >= 6:
                pen_pos_l[t] += (palm_rot_w.T @ (0.55 * residual_depth * residual_push)).astype(np.float32)

    for t in range(T):
        _project_frame(t, max_iters, record_before=True)

    if T >= 5:
        smoothed = q16.copy()
        smoothed[1:-1] = 0.2 * q16[:-2] + 0.6 * q16[1:-1] + 0.2 * q16[2:]
        q16 = np.clip(smoothed, APEX_ACTIVE_LOWER, APEX_ACTIVE_UPPER).astype(np.float32)
        pen_smooth = pen_pos_l.copy()
        pen_smooth[1:-1] = 0.2 * pen_pos_l[:-2] + 0.6 * pen_pos_l[1:-1] + 0.2 * pen_pos_l[2:]
        pen_pos_l = pen_smooth.astype(np.float32)
        for t in range(T):
            _project_frame(t, 16, record_before=False)

    pen_linvel = np.gradient(pen_pos_l, ref.frame_dt, axis=0).astype(np.float32)
    q21_all = expand_active_to_21(q16)
    hand_qvel = np.gradient(q21_all, ref.frame_dt, axis=0).astype(np.float32)
    link_pos_l = np.zeros((T, len(APEX_HAND_LINK_NAMES), 3), dtype=np.float32)
    tip_pos_l = np.zeros((T, 5, 3), dtype=np.float32)
    contact_mask = np.zeros((T, 5), dtype=np.float32)

    for t in range(T):
        data.qpos[all_qadr] = q21_all[t]
        p_w = palm_pos_w + palm_rot_w @ pen_pos_l[t]
        Rl = np.zeros(9)
        mj.mju_quat2Mat(Rl, ref.pen_quat[t].astype(np.float64))
        R_pen_w = palm_rot_w @ Rl.reshape(3, 3)
        mj_q = np.zeros(4, dtype=np.float64)
        mj.mju_mat2Quat(mj_q, R_pen_w.reshape(9))
        data.qpos[obj_qadr : obj_qadr + 3] = p_w
        data.qpos[obj_qadr + 3 : obj_qadr + 7] = mj_q
        mj.mj_forward(model, data)

        link_pos_l[t] = ((data.xpos[link_ids] - palm_pos_w) @ palm_rot_w).astype(np.float32)
        tip_pos_l[t] = ((data.site_xpos[pad_sids] - palm_pos_w) @ palm_rot_w).astype(np.float32)
        for c_idx in range(data.ncon):
            con = data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in pen_geoms) == (g2 in pen_geoms):
                continue
            min_dist_overall = min(min_dist_overall, float(con.dist))
            if con.dist < min_clearance_m:
                penetrations_after += 1
            if con.dist <= contact_thresh_m:
                rg = g2 if g1 in pen_geoms else g1
                for fi in range(5):
                    if rg in finger_geoms[fi]:
                        contact_mask[t, fi] = 1.0

    merged_contacts = np.maximum(contact_mask, ref.contact_mask)
    refined = PenSpinReference(
        time=ref.time,
        phase=ref.phase,
        hand_qpos=q21_all,
        hand_qvel=hand_qvel,
        hand_ctrl=q16,
        pen_pos=pen_pos_l,
        pen_quat=ref.pen_quat,
        pen_linvel=pen_linvel,
        pen_angvel=ref.pen_angvel,
        fingertip_pos=tip_pos_l,
        contact_mask=merged_contacts,
        link_pos=link_pos_l,
        frame_dt=ref.frame_dt,
        clip_id=ref.clip_id,
        group_id=ref.group_id,
    )
    stats = {
        "penetrations_before": float(penetrations_before),
        "penetrations_after": float(penetrations_after),
        "min_dist_mm": float(min_dist_overall * 1e3),
        "mj_contact_frac": float(contact_mask.mean()),
    }
    return refined, stats
