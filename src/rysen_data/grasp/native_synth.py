"""Stage B Route B: Native Dexonomy-style grasp synthesis directly on Rysen APEX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh

from ..registry.grasp_taxonomy import DEFAULT_TAXONOMY_PATH, GraspTaxonomyRegistry, _SKELETON_BODY_PAIRS
from ..registry.object_registry import build_object_mjspec
from ..robot.apex_model import (
    ACTIVE_FINGER_JOINTS,
    ACTIVE_JOINT_LOWER,
    ACTIVE_JOINT_UPPER,
    ACTUATOR_KP,
    ALL_HAND_JOINTS,
    COUPLING_PAIRS,
    FINGER_NAMES,
    PULL_ONLY_JOINTS,
    active_to_all_21_qpos,
    all_21_to_active_16_qpos,
    load_native_apex_spec,
)
from ..schemas import GraspCandidate, GraspTaxonomyEntry, ObjectRecord
from .adapter import GraspSourceAdapter
from .qp_solver import (
    batched_force_closure_qp,
    ensure_dexonomy_warp_ready,
    solve_single_contact_qp,
)


@dataclass
class SynthConfig:
    device: str = "cuda:0"
    n_init_points: int = 512
    n_init_inplane: int = 8
    opt_steps: int = 100
    n_coarse_keep: int = 32
    table_z: float = 0.0
    min_table_clearance_m: float = 0.005
    max_coarse_dist_m: float = 0.032
    max_coarse_normal_err: float = 1.1
    max_coarse_qp_err: float = 0.75
    max_refine_qp_err: float = 0.45
    squeeze_force_scale: float = 6.0
    refine_outer_steps: int = 20
    refine_substeps: int = 10
    pregrasp_inflate_margin_m: float = 0.035
    pregrasp_inflate_steps: int = 18
    pregrasp_backoff_m: float = 0.045
    pregrasp_finger_open_rad: float = 0.28
    validate_eval_steps: int = 180
    lift_check_height_m: float = 0.14


def _body_to_region(body_name: str) -> str:
    b = body_name.removeprefix("hand/")
    if "palm" in b:
        return "palm"
    for f in FINGER_NAMES:
        if f"_{f}_" in b or b.startswith(f"right_{f}"):
            return f
    return b


def _sample_surface_inits(
    tm_obj: trimesh.Trimesh,
    n_points: int,
    n_inplane: int,
) -> tuple[np.ndarray, np.ndarray]:
    ensure_dexonomy_warp_ready()
    from dexonomy.util.torch_util import torch_normal_to_rot

    points, tri_ind = trimesh.sample.sample_surface_even(tm_obj, n_points)
    if len(points) < n_points:
        extra_p, extra_t = trimesh.sample.sample_surface(tm_obj, n_points - len(points))
        points = np.concatenate([points, extra_p], axis=0)
        tri_ind = np.concatenate([tri_ind, extra_t], axis=0)

    normals = -tm_obj.face_normals[tri_ind]
    rot_base = torch_normal_to_rot(torch.tensor(normals, dtype=torch.float32)).numpy()[None]
    angles = np.linspace(-np.pi, np.pi, n_inplane, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    delta_rot = np.zeros((n_inplane, 1, 3, 3), dtype=np.float32)
    delta_rot[:, 0, 0, 0] = 1.0
    delta_rot[:, 0, 1, 1] = ca
    delta_rot[:, 0, 1, 2] = -sa
    delta_rot[:, 0, 2, 1] = sa
    delta_rot[:, 0, 2, 2] = ca
    rot_o2c = (rot_base @ delta_rot).reshape(-1, 3, 3).astype(np.float32)
    trans_o2c = np.tile(points.astype(np.float32), (n_inplane, 1))
    return rot_o2c, trans_o2c


def _prepare_contact_frame(
    taxonomy: GraspTaxonomyEntry,
    anchor_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ensure_dexonomy_warp_ready()
    from dexonomy.util.torch_util import torch_normal_to_rot

    h_cpn_h = np.asarray(taxonomy.contact_points_palm, dtype=np.float32)
    rot_c2h = (
        torch_normal_to_rot(torch.tensor(h_cpn_h[anchor_idx, 3:].reshape(1, 3), dtype=torch.float32))
        .squeeze(0)
        .T.numpy()
        .astype(np.float32)
    )
    trans_c2h = (-rot_c2h @ h_cpn_h[anchor_idx, :3]).astype(np.float32)
    hand_cpn_c = np.concatenate(
        [
            h_cpn_h[:, :3] @ rot_c2h.T + trans_c2h,
            h_cpn_h[:, 3:] @ rot_c2h.T,
        ],
        axis=-1,
    ).astype(np.float32)
    return rot_c2h, trans_c2h, hand_cpn_c


def _build_refinement_scene(
    obj: ObjectRecord, obj_pose_w: list[float], table_z: float = 0.0
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build CPU MuJoCo refinement scene with native APEX couplings + loose mocap weld + fixed object."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.disableflags = mujoco.mjtDisableBit.mjDSBL_GRAVITY

    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        pos=[0.0, 0.0, table_z],
        condim=1,
    )

    hand_spec = load_native_apex_spec(
        with_tactile=False,
        add_freejoint=True,
        reset_options_for_scene=True,
    )
    hand_frame = spec.worldbody.add_frame()
    spec.attach(hand_spec, prefix="hand/", frame=hand_frame)

    spec.worldbody.add_body(name="wrist_mocap", mocap=True, pos=[0.0, 0.0, table_z + 0.3], quat=[1.0, 0.0, 0.0, 0.0])
    eq = spec.add_equality(
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1="wrist_mocap",
        name2="hand/right_palm_link",
    )
    # Loose mocap weld matching Dexonomy MuJoCo_OptCfg so palm adjusts smoothly during spring pull.
    eq.solimp = [0.01, 0.095, 1.0, 0.5, 2.0]
    eq.solref = [0.02, 1.0]
    eq.data[:11] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    obj_spec = build_object_mjspec(obj, static=True)
    obj_frame = spec.worldbody.add_frame(pos=list(obj_pose_w[:3]), quat=list(obj_pose_w[3:7]))
    spec.attach(obj_spec, prefix="obj/", frame=obj_frame)

    m = spec.compile()
    obj_geom_id_list = [i for i in range(m.ngeom) if m.geom(i).name.startswith("obj/")]
    hand_geom_id_list = [i for i in range(m.ngeom) if m.geom(i).name.startswith("hand/")]
    table_geom_id = m.geom("table").id
    for gid in obj_geom_id_list + hand_geom_id_list:
        m.geom_margin[gid] = 0.0
        m.geom_solimp[gid][:5] = [0.9, 0.99, 0.001, 0.5, 2.0]
        m.geom_solref[gid][:2] = [0.005, 1.0]
    m.geom_margin[table_geom_id] = 0.003

    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    act_map = {m.actuator(i).name.removeprefix("hand/"): i for i in range(m.nu)}
    body_ids = {
        m.body(i).name.removeprefix("hand/"): i
        for i in range(m.nbody)
        if m.body(i).name.startswith("hand/")
    }
    body_to_region = {name: _body_to_region(name) for name in body_ids}
    meta = {
        "palm_body_id": m.body("hand/right_palm_link").id,
        "palm_qadr": m.jnt_qposadr[m.joint("hand/right_palm_free").id],
        "hand_qadr_21": [m.jnt_qposadr[m.joint(f"hand/{j}").id] for j in ALL_HAND_JOINTS],
        "hand_vadr_21": [m.jnt_dofadr[m.joint(f"hand/{j}").id] for j in ALL_HAND_JOINTS],
        "active_qadr_16": [m.jnt_qposadr[m.joint(f"hand/{j}").id] for j in ACTIVE_FINGER_JOINTS],
        "active_vadr_16": [m.jnt_dofadr[m.joint(f"hand/{j}").id] for j in ACTIVE_FINGER_JOINTS],
        "act_ids_16": [act_map[f"act_{j}"] for j in ACTIVE_FINGER_JOINTS],
        "body_ids": body_ids,
        "body_to_region": body_to_region,
        "obj_geom_id_list": obj_geom_id_list,
        "obj_geom_ids": set(obj_geom_id_list),
        "table_geom_id": table_geom_id,
        "hand_geom_ids": set(hand_geom_id_list),
    }
    return m, d, meta


def _build_native_eval_scene(
    obj: ObjectRecord, obj_pose_w: list[float], table_z: float = 0.0
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build unmodified native APEX + dynamic object + table under real gravity (-9.81 m/s^2)."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.iterations = 100
    spec.option.ls_iterations = 50
    spec.option.gravity = [0.0, 0.0, -9.81]

    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        pos=[0.0, 0.0, table_z],
        condim=3,
        friction=[1.0, 0.01, 0.001],
    )

    hand_spec = load_native_apex_spec(
        with_tactile=False,
        add_freejoint=True,
        reset_options_for_scene=True,
    )
    hand_frame = spec.worldbody.add_frame()
    spec.attach(hand_spec, prefix="hand/", frame=hand_frame)

    spec.worldbody.add_body(name="wrist_mocap", mocap=True, pos=[0.0, 0.0, table_z + 0.3], quat=[1.0, 0.0, 0.0, 0.0])
    eq = spec.add_equality(
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1="wrist_mocap",
        name2="hand/right_palm_link",
    )
    eq.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
    eq.solref = [0.01, 1.0]
    eq.data[:11] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    obj_spec = build_object_mjspec(obj, static=False)
    obj_frame = spec.worldbody.add_frame()
    spec.attach(obj_spec, prefix="obj/", frame=obj_frame)

    m = spec.compile()
    for gid in range(m.ngeom):
        if m.geom(gid).name.startswith("hand/"):
            m.geom_friction[gid][0] = min(float(m.geom_friction[gid][0]), 0.95)
            m.geom_friction[gid][1] = min(float(m.geom_friction[gid][1]), 0.005)
            m.geom_friction[gid][2] = min(float(m.geom_friction[gid][2]), 0.0001)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    act_map = {m.actuator(i).name.removeprefix("hand/"): i for i in range(m.nu)}
    meta = {
        "palm_body_id": m.body("hand/right_palm_link").id,
        "palm_qadr": m.jnt_qposadr[m.joint("hand/right_palm_free").id],
        "obj_qadr": m.jnt_qposadr[m.joint("obj/object_free").id],
        "obj_body_id": m.body("obj/object").id,
        "hand_qadr_21": [m.jnt_qposadr[m.joint(f"hand/{j}").id] for j in ALL_HAND_JOINTS],
        "active_qadr_16": [m.jnt_qposadr[m.joint(f"hand/{j}").id] for j in ACTIVE_FINGER_JOINTS],
        "act_ids_16": [act_map[f"act_{j}"] for j in ACTIVE_FINGER_JOINTS],
        "hand_geom_ids": {i for i in range(m.ngeom) if m.geom(i).name.startswith("hand/")},
        "obj_geom_ids": {i for i in range(m.ngeom) if m.geom(i).name.startswith("obj/")},
        "table_geom_id": m.geom("table").id,
    }
    return m, d, meta


def _measure_tactile_pad_regions(
    m_eval: mujoco.MjModel,
    d_eval: mujoco.MjData,
    meta_eval: dict[str, Any],
    force_thresh_n: float = 0.12,
) -> tuple[int, int, set[str]]:
    """Count total hand-object contacts and active tactile-pad regions above force threshold."""
    total_ho_contacts = 0
    reg_forces: dict[str, float] = {}
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(d_eval.ncon):
        c = d_eval.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        in_h1 = g1 in meta_eval["hand_geom_ids"]
        in_h2 = g2 in meta_eval["hand_geom_ids"]
        in_o1 = g1 in meta_eval["obj_geom_ids"]
        in_o2 = g2 in meta_eval["obj_geom_ids"]
        if not ((in_h1 and in_o2) or (in_h2 and in_o1)):
            continue
        total_ho_contacts += 1
        hb = m_eval.body(m_eval.geom_bodyid[g1 if in_h1 else g2]).name.removeprefix("hand/")
        if "tactile" not in hb:
            continue
        mujoco.mj_contactForce(m_eval, d_eval, ci, cf)
        fn = abs(float(cf[0]))
        reg = _body_to_region(hb)
        reg_forces[reg] = reg_forces.get(reg, 0.0) + fn
    active_tactile_regions = {reg for reg, fsum in reg_forces.items() if fsum >= force_thresh_n}
    return total_ho_contacts, len(active_tactile_regions), active_tactile_regions


def _collect_opt_contacts(
    m_opt: mujoco.MjModel,
    d_opt: mujoco.MjData,
    meta_opt: dict[str, Any],
    *,
    obj_query_margin: float | None = None,
) -> tuple[dict[str, Any], float, float]:
    """Collect real hand-object contacts (normal directed hand -> obj), min hand-table dist, and min hand-hand dist."""
    prev_margins = None
    if obj_query_margin is not None:
        prev_margins = [float(m_opt.geom_margin[gid]) for gid in meta_opt["obj_geom_id_list"]]
        for gid in meta_opt["obj_geom_id_list"]:
            m_opt.geom_margin[gid] = obj_query_margin
        mujoco.mj_forward(m_opt, d_opt)

    ho_pos: list[np.ndarray] = []
    ho_nrm: list[np.ndarray] = []
    ho_dist: list[float] = []
    ho_bodies: list[str] = []
    min_ht_dist = 1.0
    min_hh_dist = 1.0

    for ci in range(d_opt.ncon):
        c = d_opt.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        in_h1 = g1 in meta_opt["hand_geom_ids"]
        in_h2 = g2 in meta_opt["hand_geom_ids"]
        in_o1 = g1 in meta_opt["obj_geom_ids"]
        in_o2 = g2 in meta_opt["obj_geom_ids"]
        if (in_h1 and in_o2) or (in_h2 and in_o1):
            # Orient normal consistently from hand -> object (pushing into object).
            if in_h1:
                nrm = c.frame[0:3].copy()
                hb = m_opt.body(m_opt.geom_bodyid[g1]).name.removeprefix("hand/")
            else:
                nrm = -c.frame[0:3].copy()
                hb = m_opt.body(m_opt.geom_bodyid[g2]).name.removeprefix("hand/")
            nrm /= max(float(np.linalg.norm(nrm)), 1e-8)
            ho_pos.append((c.pos - 0.5 * c.dist * nrm).copy())
            ho_nrm.append(nrm)
            ho_dist.append(float(c.dist))
            ho_bodies.append(hb)
        elif (in_h1 and g2 == meta_opt["table_geom_id"]) or (in_h2 and g1 == meta_opt["table_geom_id"]):
            min_ht_dist = min(min_ht_dist, float(c.dist))
        elif in_h1 and in_h2:
            min_hh_dist = min(min_hh_dist, float(c.dist))

    if prev_margins is not None:
        for gid, mv in zip(meta_opt["obj_geom_id_list"], prev_margins):
            m_opt.geom_margin[gid] = mv
        mujoco.mj_forward(m_opt, d_opt)

    ho_c = {
        "pos": np.stack(ho_pos, axis=0) if ho_pos else np.zeros((0, 3), dtype=np.float64),
        "normal": np.stack(ho_nrm, axis=0) if ho_nrm else np.zeros((0, 3), dtype=np.float64),
        "dist": np.asarray(ho_dist, dtype=np.float64),
        "bodies": ho_bodies,
    }
    return ho_c, min_ht_dist, min_hh_dist


def _compute_coupling_aware_squeeze(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    meta: dict[str, Any],
    contact_pos_w: np.ndarray,
    contact_nrm_w: np.ndarray,
    contact_bodies: list[str],
    grasp_finger_16: np.ndarray,
    obj_com_w: np.ndarray,
    obj_mass_kg: float,
    squeeze_force_scale: float = 6.0,
) -> tuple[np.ndarray, float]:
    """Compute 16-DoF squeeze targets from real contacts respecting 1:1 couplings & pull-only limits."""
    g_force = max(float(obj_mass_kg) * 9.81, 0.5)
    ext_wrench = np.array([0.0, 0.0, -g_force, 0.0, 0.0, 0.0], dtype=np.float64)
    forces_w, qp_res = solve_single_contact_qp(
        contact_pos_w,
        contact_nrm_w,
        ext_wrench,
        obj_com_w,
        mu=0.6,
        max_normal_force=6.0,
        min_total_force=1.5 * g_force,
    )
    qp_rel_err = float(qp_res / max(g_force, 1e-6))

    sqz_forces = forces_w * float(squeeze_force_scale)
    f_norms = np.linalg.norm(sqz_forces, axis=-1, keepdims=True)
    sqz_forces = np.where(f_norms > 8.0, sqz_forces * (8.0 / np.maximum(f_norms, 1e-8)), sqz_forces)

    qfrc_target = np.zeros(m.nv, dtype=np.float64)
    for i, bname in enumerate(contact_bodies):
        bid = meta["body_ids"].get(bname)
        if bid is None:
            continue
        mujoco.mj_applyFT(
            m,
            d,
            sqz_forces[i].astype(np.float64),
            np.zeros(3, dtype=np.float64),
            contact_pos_w[i].astype(np.float64),
            bid,
            qfrc_target,
        )

    tau_by_joint = {
        jname: float(qfrc_target[meta["hand_vadr_21"][idx]])
        for idx, jname in enumerate(ALL_HAND_JOINTS)
    }
    for driver, mimic in COUPLING_PAIRS:
        tau_by_joint[driver] += tau_by_joint[mimic]

    squeeze_16 = grasp_finger_16.copy()
    for i, jname in enumerate(ACTIVE_FINGER_JOINTS):
        delta = tau_by_joint[jname] / ACTUATOR_KP
        if jname in PULL_ONLY_JOINTS:
            delta = float(np.clip(max(delta, 0.04), 0.04, 0.30))
        else:
            delta = float(np.clip(delta, -0.12, 0.25))
        squeeze_16[i] = float(np.clip(squeeze_16[i] + delta, ACTIVE_JOINT_LOWER[i], ACTIVE_JOINT_UPPER[i]))
    return squeeze_16, qp_rel_err


def _eval_pose_clearance(
    m_eval: mujoco.MjModel,
    d_eval: mujoco.MjData,
    meta_eval: dict[str, Any],
    wrist_pose: np.ndarray,
    finger_16: np.ndarray,
    obj_pose_w: list[float],
) -> tuple[float, float]:
    """Measure exact (min_hand_obj_dist, min_hand_table_dist) at zero margin in eval scene."""
    q21 = active_to_all_21_qpos(finger_16)
    mujoco.mj_resetData(m_eval, d_eval)
    d_eval.qpos[meta_eval["palm_qadr"] : meta_eval["palm_qadr"] + 7] = wrist_pose
    d_eval.qpos[meta_eval["obj_qadr"] : meta_eval["obj_qadr"] + 7] = np.asarray(obj_pose_w, dtype=np.float64)
    for idx, qadr in enumerate(meta_eval["hand_qadr_21"]):
        d_eval.qpos[qadr] = float(q21[idx])
    mujoco.mj_forward(m_eval, d_eval)

    min_ho = 1.0
    min_ht = 1.0
    for ci in range(d_eval.ncon):
        c = d_eval.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        in_h1 = g1 in meta_eval["hand_geom_ids"]
        in_h2 = g2 in meta_eval["hand_geom_ids"]
        in_o1 = g1 in meta_eval["obj_geom_ids"]
        in_o2 = g2 in meta_eval["obj_geom_ids"]
        if (in_h1 and in_o2) or (in_h2 and in_o1):
            min_ho = min(min_ho, float(c.dist))
        elif (in_h1 and g2 == meta_eval["table_geom_id"]) or (in_h2 and g1 == meta_eval["table_geom_id"]):
            min_ht = min(min_ht, float(c.dist))
    return min_ho, min_ht


def _compute_collision_free_pregrasp(
    m_eval: mujoco.MjModel,
    d_eval: mujoco.MjData,
    meta_eval: dict[str, Any],
    grasp_wrist_pose: np.ndarray,
    grasp_finger_16: np.ndarray,
    obj_pose_w: list[float],
    contact_nrm_w: np.ndarray,
    cfg: SynthConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fallback geometric backoff + finger opening if margin inflation is constrained."""
    mean_inward = contact_nrm_w.mean(axis=0) if len(contact_nrm_w) > 0 else np.zeros(3)
    norm = float(np.linalg.norm(mean_inward))
    if norm < 1e-6:
        palm_rot = Rotation.from_quat(grasp_wrist_pose[3:7], scalar_first=True).as_matrix()
        backoff_dir = -palm_rot[:, 0]
    else:
        backoff_dir = -(mean_inward / norm)
    backoff_dir[2] = max(backoff_dir[2], 0.25)
    backoff_dir /= max(float(np.linalg.norm(backoff_dir)), 1e-8)

    pre_finger = grasp_finger_16.copy()
    for i, jname in enumerate(ACTIVE_FINGER_JOINTS):
        if jname.endswith("_j0"):
            continue
        pre_finger[i] = float(
            np.clip(
                pre_finger[i] - cfg.pregrasp_finger_open_rad,
                ACTIVE_JOINT_LOWER[i],
                ACTIVE_JOINT_UPPER[i],
            )
        )

    best_pose = grasp_wrist_pose.copy()
    best_clear = -1.0
    for scale in (0.6, 1.0, 1.4, 1.8):
        cand_pose = grasp_wrist_pose.copy()
        cand_pose[:3] += backoff_dir * (cfg.pregrasp_backoff_m * scale)
        cand_pose[2] = max(cand_pose[2], cfg.table_z + 0.03)
        min_ho, min_ht = _eval_pose_clearance(
            m_eval, d_eval, meta_eval, cand_pose, pre_finger, obj_pose_w
        )
        min_clear = min(min_ho, min_ht)
        if min_ho >= 0.015 and min_ht >= 0.003:
            return cand_pose, pre_finger, min_clear
        if min_clear > best_clear:
            best_clear = min_clear
            best_pose = cand_pose
    return best_pose, pre_finger, best_clear


def _compute_inflated_pregrasp(
    m_opt: mujoco.MjModel,
    d_opt: mujoco.MjData,
    meta_opt: dict[str, Any],
    m_eval: mujoco.MjModel,
    d_eval: mujoco.MjData,
    meta_eval: dict[str, Any],
    grasp_wrist_pose: np.ndarray,
    grasp_finger_16: np.ndarray,
    obj_pose_w: list[float],
    contact_nrm_w: np.ndarray,
    cfg: SynthConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Dexonomy physics-based obj_margin inflation pregrasp with clearance verification."""
    n_steps = max(2, cfg.pregrasp_inflate_steps)
    prev_margins = [float(m_opt.geom_margin[gid]) for gid in meta_opt["obj_geom_id_list"]]
    try:
        for ii in range(n_steps):
            curr_margin = cfg.pregrasp_inflate_margin_m * min((ii + 1) / (n_steps * 0.7), 1.0)
            for gid in meta_opt["obj_geom_id_list"]:
                m_opt.geom_margin[gid] = curr_margin
            d_opt.qfrc_applied[:] = 0.0
            d_opt.xfrc_applied[:] = 0.0
            for idx, qadr in enumerate(meta_opt["active_qadr_16"]):
                d_opt.ctrl[meta_opt["act_ids_16"][idx]] = float(d_opt.qpos[qadr])
            d_opt.qvel[:] = 0.0
            for _sub in range(cfg.refine_substeps):
                mujoco.mj_step(m_opt, d_opt)
            d_opt.qvel[:] = 0.0

        mujoco.mj_forward(m_opt, d_opt)
        palm_pos = d_opt.xpos[meta_opt["palm_body_id"]].copy()
        palm_rot = d_opt.xmat[meta_opt["palm_body_id"]].reshape(3, 3).copy()
        inf_wrist = np.concatenate(
            [palm_pos, Rotation.from_matrix(palm_rot).as_quat(scalar_first=True)]
        )
        inf_q21 = np.array([d_opt.qpos[q] for q in meta_opt["hand_qadr_21"]], dtype=np.float32)
        inf_q16 = np.clip(all_21_to_active_16_qpos(inf_q21), ACTIVE_JOINT_LOWER, ACTIVE_JOINT_UPPER)
    finally:
        for gid, mv in zip(meta_opt["obj_geom_id_list"], prev_margins):
            m_opt.geom_margin[gid] = mv
        mujoco.mj_forward(m_opt, d_opt)

    min_ho_inf, min_ht_inf = _eval_pose_clearance(
        m_eval, d_eval, meta_eval, inf_wrist, inf_q16, obj_pose_w
    )
    inf_clear = min(min_ho_inf, min_ht_inf)
    if min_ho_inf >= 0.015 and min_ht_inf >= 0.003:
        return inf_wrist, inf_q16, inf_clear

    # Hybrid fallback: back off gently from inflated pose or grasp pose, keeping best valid clearance.
    fb_wrist, fb_q16, fb_clear = _compute_collision_free_pregrasp(
        m_eval,
        d_eval,
        meta_eval,
        inf_wrist if min_ht_inf >= 0.0 else grasp_wrist_pose,
        inf_q16 if min_ho_inf > 0.004 else grasp_finger_16,
        obj_pose_w,
        contact_nrm_w,
        cfg,
    )
    if fb_clear > inf_clear:
        return fb_wrist, fb_q16, fb_clear
    return inf_wrist, inf_q16, inf_clear


class NativeApexGraspSynthesizer(GraspSourceAdapter):
    """Route B native synthesis: GPU Warp init -> CPU MuJoCo refinement -> native lift check."""

    def __init__(
        self,
        cfg: SynthConfig | None = None,
        taxonomy_registry: GraspTaxonomyRegistry | None = None,
    ) -> None:
        self.cfg = cfg or SynthConfig()
        self.taxonomies = taxonomy_registry or GraspTaxonomyRegistry.load(DEFAULT_TAXONOMY_PATH)

    def _coarse_match_gpu(
        self,
        tm_clean: trimesh.Trimesh,
        obj: ObjectRecord,
        obj_pose_w: list[float],
        taxonomy: GraspTaxonomyEntry,
    ) -> tuple[dict[str, np.ndarray], dict[str, int]]:
        ensure_dexonomy_warp_ready()
        import warp as wp
        import dexonomy.util.warp_util as _dex_wu
        from dexonomy.util.torch_util import (
            torch_inv_transform_points,
            torch_matrix_to_quaternion,
            torch_multiply_pose,
            torch_normalize_vector,
            torch_quaternion_to_matrix,
            torch_transform_points,
        )
        from dexonomy.util.warp_util import WarpCollisionEnv

        wp.set_module_options({"enable_backward": True}, _dex_wu)
        dev = torch.device(self.cfg.device)

        coll_env = WarpCollisionEnv(dev)
        col_plane = torch.tensor(
            [[0.0, 0.0, self.cfg.table_z, 1.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
            device=dev,
        )
        coll_env.load(col_plane, [(obj.object_id, tm_clean)])

        rot_o2c_np, trans_o2c_np = _sample_surface_inits(
            tm_clean, n_points=self.cfg.n_init_points, n_inplane=self.cfg.n_init_inplane
        )
        h_num = rot_o2c_np.shape[0]
        obj_scale = torch.tensor(obj.scale, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
        pose_w2so = torch.tensor(obj_pose_w, dtype=torch.float32, device=dev).view(1, 7)

        anchor_idx = 1 if (len(taxonomy.contact_bodies) > 1 and "palm" in taxonomy.contact_bodies[0]) else 0
        rot_c2h_np, trans_c2h_np, hand_cpn_c_np = _prepare_contact_frame(taxonomy, anchor_idx)

        opt_r_init = torch.tensor(rot_o2c_np, dtype=torch.float32, device=dev).unsqueeze(0)
        opt_q = torch_matrix_to_quaternion(opt_r_init).clone().detach().requires_grad_(True)
        opt_t = (
            torch.tensor(trans_o2c_np, dtype=torch.float32, device=dev)
            .unsqueeze(0)
            .clone()
            .detach()
            .requires_grad_(True)
        )
        h_cpn_c = torch.tensor(hand_cpn_c_np, dtype=torch.float32, device=dev).view(1, 1, -1, 6)
        optimizer = torch.optim.Adam([{"params": opt_q, "lr": 1e-2}, {"params": opt_t, "lr": 1e-2}])

        for i in range(self.cfg.opt_steps):
            optimizer.zero_grad()
            opt_r = torch_quaternion_to_matrix(torch_normalize_vector(opt_q))
            h_cpn_o = torch_transform_points(
                h_cpn_c, opt_r, opt_t.view(1, h_num, 1, 3), 1.0 / obj_scale
            )
            o_cp_o, o_cn_o = coll_env.query_point(h_cpn_o[..., :3])
            loss_dist = ((obj_scale * (o_cp_o - h_cpn_o[..., :3])) ** 2).sum(dim=-1)
            loss_normal = ((o_cn_o - h_cpn_o[..., 3:]) ** 2).sum(dim=-1)
            loss = (1000.0 * loss_dist + loss_normal).mean(dim=-1).mean(dim=-1).sum()
            if i == self.cfg.opt_steps - 1:
                break
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            quat_so2c = torch_normalize_vector(opt_q)
            rot_so2c = torch_quaternion_to_matrix(quat_so2c)
            trans_so2c = opt_t.view(1, h_num, 1, 3) * obj_scale

            rot_w2so = torch_quaternion_to_matrix(pose_w2so[..., 3:]).view(1, 1, 3, 3)
            trans_w2so = pose_w2so[..., :3].view(1, 1, 1, 3)
            rot_w2c, trans_w2c = torch_multiply_pose(rot_w2so, trans_w2so, rot_so2c, trans_so2c)

            h_cpn_w = torch_transform_points(h_cpn_o, rot_w2so, trans_w2so, obj_scale).view(h_num, -1, 6)
            o_cp_w = torch_transform_points(o_cp_o, rot_w2so, trans_w2so, obj_scale).view(h_num, -1, 3)
            o_cn_w = torch_transform_points(o_cn_o, rot_w2so).view(h_num, -1, 3)

            rot_c2h = torch.tensor(rot_c2h_np, dtype=torch.float32, device=dev).view(1, 1, 3, 3)
            trans_c2h = torch.tensor(trans_c2h_np, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
            rot_w2h, trans_w2h = torch_multiply_pose(rot_w2c, trans_w2c, rot_c2h, trans_c2h)
            quat_w2h = torch_matrix_to_quaternion(rot_w2h).view(h_num, 4)
            trans_w2h = trans_w2h.view(h_num, 3)
            rot_w2h_mat = rot_w2h.view(h_num, 3, 3)
            grasp_pose = torch.cat([trans_w2h, quat_w2h], dim=-1)

            # Filter 1: approach feasibility (palm +X not pointing sharply upward from below table).
            palm_inward_z = rot_w2h_mat[:, 2, 0]
            valid_pose = (palm_inward_z <= 0.65) & (trans_w2h[:, 2] >= self.cfg.table_z + 0.015)

            # Filter 2: contact alignment loss.
            max_dist = torch.sqrt(loss_dist.view(h_num, -1).max(dim=-1)[0])
            max_norm_err = loss_normal.view(h_num, -1).max(dim=-1)[0]
            valid_loss = (max_dist < self.cfg.max_coarse_dist_m) & (
                max_norm_err < self.cfg.max_coarse_normal_err
            )

            # Filter 3: Warp plane clearance & skeleton ray-mesh collision.
            skt_h = torch.tensor(taxonomy.skeleton_segments_palm, dtype=torch.float32, device=dev).view(1, -1, 3)
            skt_w = torch_transform_points(skt_h, rot_w2h_mat, trans_w2h.view(h_num, 1, 3))
            obj_ids = torch.zeros(h_num, dtype=torch.long, device=dev)
            valid_plane = coll_env.check_plane(skt_w, obj_ids, plane_thre=self.cfg.min_table_clearance_m)
            skt_o = torch_inv_transform_points(
                skt_w,
                rot_w2so.view(1, 3, 3).expand(h_num, 3, 3),
                trans_w2so.view(1, 1, 3),
                obj_scale.view(1, 1, 3),
            )
            valid_mesh = coll_env.check_mesh(skt_o, obj_ids)

            # Filter 4: Batched QP force closure (evaluated only on candidates passing Filters 1-3).
            pre_valid = valid_pose & valid_loss & valid_plane & valid_mesh
            pre_idx = torch.where(pre_valid)[0]
            qp_err = torch.full((h_num,), float("inf"), dtype=torch.float32, device=dev)
            if len(pre_idx) > 0:
                ext_center = (
                    torch.tensor(obj_pose_w[:3], dtype=torch.float32, device=dev)
                    .view(1, 3)
                    .expand(len(pre_idx), 3)
                )
                ext_wrench = torch.zeros((len(pre_idx), 6), dtype=torch.float32, device=dev)
                ext_wrench[:, 2] = -max(obj.mass_kg, 0.05) * 9.81
                _, qp_err_sub = batched_force_closure_qp(
                    o_cp_w[pre_idx],
                    o_cn_w[pre_idx],
                    ext_wrench,
                    ext_center,
                    miu_coef=(0.4, 0.01),
                )
                qp_err[pre_idx] = qp_err_sub
            valid_qp = qp_err < self.cfg.max_coarse_qp_err

            valid = pre_valid & valid_qp
            counters = {
                "total": h_num,
                "pass_pose": int(valid_pose.sum().item()),
                "pass_loss": int((valid_pose & valid_loss).sum().item()),
                "pass_table": int((valid_pose & valid_loss & valid_plane).sum().item()),
                "pass_mesh": int((valid_pose & valid_loss & valid_plane & valid_mesh).sum().item()),
                "pass_qp": int(valid.sum().item()),
            }

            idx = torch.where(valid)[0]
            if len(idx) == 0:
                return {"grasp_pose": np.zeros((0, 7), dtype=np.float32)}, counters

            score = max_dist[idx] * 100.0 + max_norm_err[idx] + qp_err[idx]
            order = torch.argsort(score)[: max(self.cfg.n_coarse_keep * 4, self.cfg.n_coarse_keep)]
            idx = idx[order]

            # Filter 5: FPS diversity selection.
            chosen = [idx[0]]
            cand_feat = torch.cat([trans_w2h[idx] * 10.0, rot_w2h_mat[idx, :, 0]], dim=-1)
            while len(chosen) < min(self.cfg.n_coarse_keep, len(idx)):
                chosen_t = torch.stack(chosen)
                chosen_feat = torch.cat([trans_w2h[chosen_t] * 10.0, rot_w2h_mat[chosen_t, :, 0]], dim=-1)
                dists = torch.cdist(cand_feat, chosen_feat).min(dim=-1)[0]
                next_local = int(torch.argmax(dists).item())
                if idx[next_local] in chosen:
                    break
                chosen.append(idx[next_local])
            sel = torch.stack(chosen)

            return {
                "grasp_pose": grasp_pose[sel].cpu().numpy(),
                "obj_cpn_w": torch.cat([o_cp_w[sel], o_cn_w[sel]], dim=-1).cpu().numpy(),
                "hand_cpn_w": h_cpn_w[sel].cpu().numpy(),
                "max_dist": max_dist[sel].cpu().numpy(),
                "max_norm_err": max_norm_err[sel].cpu().numpy(),
                "qp_err": qp_err[sel].cpu().numpy(),
            }, counters

    def _refine_and_validate_cpu(
        self,
        obj: ObjectRecord,
        obj_pose_w: list[float],
        taxonomy: GraspTaxonomyEntry,
        coarse: dict[str, np.ndarray],
        pose_index: int,
        max_per_pair: int,
        grasp_id_prefix: str | None = None,
    ) -> tuple[list[GraspCandidate], str]:
        m_opt, d_opt, meta_opt = _build_refinement_scene(obj, obj_pose_w, table_z=self.cfg.table_z)
        m_eval, d_eval, meta_eval = _build_native_eval_scene(obj, obj_pose_w, table_z=self.cfg.table_z)

        q21_tmpl = np.asarray(taxonomy.hand_qpos_21, dtype=np.float64)
        q16_tmpl = np.asarray(taxonomy.finger_qpos, dtype=np.float64)
        palm_cpn_h = np.asarray(taxonomy.contact_points_palm, dtype=np.float64)

        candidates: list[GraspCandidate] = []
        last_fail = "no_coarse_candidates"
        num_coarse = int(coarse["grasp_pose"].shape[0])

        for k in range(num_coarse):
            if len(candidates) >= max_per_pair:
                break
            g_pose = coarse["grasp_pose"][k].astype(np.float64)
            target_cpn_w = coarse["obj_cpn_w"][k].astype(np.float64)

            # Initialize MuJoCo refinement scene at coarse pose + template qpos.
            mujoco.mj_resetData(m_opt, d_opt)
            d_opt.qpos[meta_opt["palm_qadr"] : meta_opt["palm_qadr"] + 7] = g_pose
            for idx, qadr in enumerate(meta_opt["hand_qadr_21"]):
                d_opt.qpos[qadr] = float(q21_tmpl[idx])
            for idx, aid in enumerate(meta_opt["act_ids_16"]):
                d_opt.ctrl[aid] = float(q16_tmpl[idx])
            d_opt.mocap_pos[0] = g_pose[:3]
            d_opt.mocap_quat[0] = g_pose[3:7]
            mujoco.mj_forward(m_opt, d_opt)

            # Express each template contact point in its assigned hand body's local frame (live tracking!).
            hand_cpn_b = np.zeros((len(taxonomy.contact_bodies), 6), dtype=np.float64)
            palm_pos0 = d_opt.xpos[meta_opt["palm_body_id"]]
            palm_rot0 = d_opt.xmat[meta_opt["palm_body_id"]].reshape(3, 3)
            for ci, bname in enumerate(taxonomy.contact_bodies):
                bid = meta_opt["body_ids"][bname]
                b_pos = d_opt.xpos[bid]
                b_rot = d_opt.xmat[bid].reshape(3, 3)
                p_w0 = palm_pos0 + palm_rot0 @ palm_cpn_h[ci, :3]
                n_w0 = palm_rot0 @ palm_cpn_h[ci, 3:6]
                hand_cpn_b[ci, :3] = b_rot.T @ (p_w0 - b_pos)
                hand_cpn_b[ci, 3:6] = b_rot.T @ n_w0

            # Virtual spring pull (Dexonomy MuJoCo_OptEnv style) with live body-frame contact tracking.
            prev_diff = None
            for ii in range(self.cfg.refine_outer_steps):
                d_opt.xfrc_applied[:] = 0.0
                qfrc_pull = np.zeros(m_opt.nv, dtype=np.float64)
                curr_diff = np.zeros(len(taxonomy.contact_bodies), dtype=np.float64)
                for ci, bname in enumerate(taxonomy.contact_bodies):
                    bid = meta_opt["body_ids"][bname]
                    b_pos = d_opt.xpos[bid]
                    b_rot = d_opt.xmat[bid].reshape(3, 3)
                    h_pt_w = b_pos + b_rot @ hand_cpn_b[ci, :3]
                    delta = target_cpn_w[ci, :3] - h_pt_w
                    curr_diff[ci] = float(np.linalg.norm(delta))
                    nrm = target_cpn_w[ci, 3:6]
                    f_n = float(np.dot(delta, nrm)) * nrm
                    f_t = delta - f_n
                    f_w = 500.0 * f_n + 100.0 * f_t
                    mujoco.mj_applyFT(m_opt, d_opt, f_w, np.zeros(3), h_pt_w, bid, qfrc_pull)
                d_opt.qfrc_applied[:] = qfrc_pull
                for idx, qadr in enumerate(meta_opt["active_qadr_16"]):
                    d_opt.ctrl[meta_opt["act_ids_16"][idx]] = float(d_opt.qpos[qadr])
                for _sub in range(self.cfg.refine_substeps):
                    mujoco.mj_step(m_opt, d_opt)
                d_opt.qvel[:] = 0.0

                if prev_diff is not None and np.max(prev_diff - curr_diff) < 1e-4:
                    ho_chk, ht_chk, hh_chk = _collect_opt_contacts(m_opt, d_opt, meta_opt)
                    min_ho_chk = float(ho_chk["dist"].min()) if len(ho_chk["dist"]) > 0 else 1.0
                    if min_ho_chk >= -0.005 and ht_chk >= -0.002 and hh_chk >= -0.004 and ii >= 4:
                        break
                prev_diff = curr_diff

            d_opt.qfrc_applied[:] = 0.0
            mujoco.mj_forward(m_opt, d_opt)

            # Filter 1 & 2: Penetration + real contact coverage across required_cbody_groups.
            ho_c, min_ht_dist, min_hh_dist = _collect_opt_contacts(
                m_opt, d_opt, meta_opt, obj_query_margin=0.0025
            )
            min_ho_dist = float(ho_c["dist"].min()) if len(ho_c["dist"]) > 0 else 1.0
            if min_ho_dist < -0.005 or min_ht_dist < -0.002 or min_hh_dist < -0.004:
                last_fail = f"refine_penetration(ho={min_ho_dist:.4f},ht={min_ht_dist:.4f},hh={min_hh_dist:.4f})"
                continue

            if len(ho_c["dist"]) < 2:
                last_fail = f"refine_too_few_contacts(n={len(ho_c['dist'])})"
                continue

            contact_body_set = set(ho_c["bodies"])
            contact_region_set = {meta_opt["body_to_region"][b] for b in contact_body_set if b in meta_opt["body_to_region"]}
            if len(contact_region_set) < 2:
                last_fail = f"refine_single_region({sorted(contact_region_set)})"
                continue

            tactile_body_set = {b for b in contact_body_set if "tactile" in b}
            tactile_region_set = {
                meta_opt["body_to_region"][b]
                for b in tactile_body_set
                if b in meta_opt["body_to_region"]
            }
            if len(tactile_region_set) < 2:
                last_fail = f"refine_tactile_single_region({sorted(tactile_region_set)})"
                continue

            missing_group = False
            for rcb in taxonomy.required_cbody_groups:
                req_regions = {_body_to_region(b) for b in rcb}
                if not (contact_body_set & set(rcb)) and not (contact_region_set & req_regions):
                    missing_group = True
                    break
            if missing_group:
                last_fail = f"refine_missing_required_group(got={sorted(contact_region_set)})"
                continue

            # Extract refined grasp pose & finger qpos.
            palm_pos_r = d_opt.xpos[meta_opt["palm_body_id"]].copy()
            palm_rot_r = d_opt.xmat[meta_opt["palm_body_id"]].reshape(3, 3).copy()
            grasp_wrist = np.concatenate(
                [palm_pos_r, Rotation.from_matrix(palm_rot_r).as_quat(scalar_first=True)]
            )
            grasp_q21 = np.array([d_opt.qpos[q] for q in meta_opt["hand_qadr_21"]], dtype=np.float32)
            grasp_q16 = np.clip(all_21_to_active_16_qpos(grasp_q21), ACTIVE_JOINT_LOWER, ACTIVE_JOINT_UPPER)

            # Filter 3: Real ContactQP force-closure check + coupling-aware squeeze on REAL ho_c contacts!
            obj_com_w = np.asarray(obj_pose_w[:3], dtype=np.float64) + (
                Rotation.from_quat(obj_pose_w[3:7], scalar_first=True).as_matrix()
                @ (np.asarray(obj.unit_gravity_center) * np.asarray(obj.scale))
            )
            squeeze_q16, refine_qp_res = _compute_coupling_aware_squeeze(
                m_opt,
                d_opt,
                meta_opt,
                ho_c["pos"],
                ho_c["normal"],
                ho_c["bodies"],
                grasp_q16,
                obj_com_w,
                obj.mass_kg,
                squeeze_force_scale=self.cfg.squeeze_force_scale,
            )
            if refine_qp_res > self.cfg.max_refine_qp_err:
                last_fail = f"refine_qp_failed(err={refine_qp_res:.3f})"
                continue

            # Physics-based obj_margin inflation pregrasp (with geometric backoff fallback).
            pre_wrist, pre_q16, pre_clear = _compute_inflated_pregrasp(
                m_opt,
                d_opt,
                meta_opt,
                m_eval,
                d_eval,
                meta_eval,
                grasp_wrist,
                grasp_q16,
                obj_pose_w,
                ho_c["normal"],
                self.cfg,
            )
            if pre_clear < 0.003:
                last_fail = f"pregrasp_collision(clear={pre_clear:.4f})"
                continue

            # Stage B3: Physical lift + hold validation using UNMODIFIED native APEX under gravity.
            mujoco.mj_resetData(m_eval, d_eval)
            d_eval.qpos[meta_eval["obj_qadr"] : meta_eval["obj_qadr"] + 7] = np.asarray(obj_pose_w, dtype=np.float64)
            d_eval.qpos[meta_eval["palm_qadr"] : meta_eval["palm_qadr"] + 7] = pre_wrist
            q21_pre = active_to_all_21_qpos(pre_q16)
            for idx, qadr in enumerate(meta_eval["hand_qadr_21"]):
                d_eval.qpos[qadr] = float(q21_pre[idx])
            for idx, aid in enumerate(meta_eval["act_ids_16"]):
                d_eval.ctrl[aid] = float(pre_q16[idx])
            d_eval.mocap_pos[0] = pre_wrist[:3]
            d_eval.mocap_quat[0] = pre_wrist[3:7]
            mujoco.mj_forward(m_eval, d_eval)

            init_obj_z = float(d_eval.qpos[meta_eval["obj_qadr"] + 2])
            r_pre = Rotation.from_quat(pre_wrist[3:7], scalar_first=True)
            r_grp = Rotation.from_quat(grasp_wrist[3:7], scalar_first=True)

            n_close, n_sqz, n_lift, n_hold = 60, 60, 150, 50
            for s in range(n_close):
                a = (s + 1) / n_close
                d_eval.mocap_pos[0] = (1.0 - a) * pre_wrist[:3] + a * grasp_wrist[:3]
                d_eval.mocap_quat[0] = (r_pre * ((r_pre.inv() * r_grp) ** a)).as_quat(
                    scalar_first=True
                )
                q_cmd = (1.0 - a) * pre_q16 + a * grasp_q16
                for idx, aid in enumerate(meta_eval["act_ids_16"]):
                    d_eval.ctrl[aid] = float(q_cmd[idx])
                mujoco.mj_step(m_eval, d_eval)

            for s in range(n_sqz):
                a = (s + 1) / n_sqz
                q_cmd = (1.0 - a) * grasp_q16 + a * squeeze_q16
                for idx, aid in enumerate(meta_eval["act_ids_16"]):
                    d_eval.ctrl[aid] = float(q_cmd[idx])
                mujoco.mj_step(m_eval, d_eval)

            for s in range(n_lift):
                a = (s + 1) / n_lift
                d_eval.mocap_pos[0] = grasp_wrist[:3] + np.array([0.0, 0.0, self.cfg.lift_check_height_m * a])
                d_eval.mocap_quat[0] = grasp_wrist[3:7]
                for idx, aid in enumerate(meta_eval["act_ids_16"]):
                    d_eval.ctrl[aid] = float(squeeze_q16[idx])
                mujoco.mj_step(m_eval, d_eval)

            lift_dz = float(d_eval.qpos[meta_eval["obj_qadr"] + 2]) - init_obj_z
            palm_rot_lift = d_eval.xmat[meta_eval["palm_body_id"]].reshape(3, 3).copy()
            rel_offset_lift_palm = palm_rot_lift.T @ (
                d_eval.qpos[meta_eval["obj_qadr"] : meta_eval["obj_qadr"] + 3].copy()
                - d_eval.xpos[meta_eval["palm_body_id"]].copy()
            )

            hold_min_dz = lift_dz
            max_rel_slip_m = 0.0
            tactile_samples = 0
            tactile_hits = 0

            def _record_eval_sample() -> None:
                nonlocal hold_min_dz, max_rel_slip_m, tactile_samples, tactile_hits
                obj_pos_curr = d_eval.qpos[meta_eval["obj_qadr"] : meta_eval["obj_qadr"] + 3]
                palm_pos_curr = d_eval.xpos[meta_eval["palm_body_id"]]
                palm_rot_curr = d_eval.xmat[meta_eval["palm_body_id"]].reshape(3, 3)
                hold_min_dz = min(hold_min_dz, float(obj_pos_curr[2]) - init_obj_z)
                rel_offset_curr_palm = palm_rot_curr.T @ (obj_pos_curr - palm_pos_curr)
                rel_slip = float(np.linalg.norm(rel_offset_curr_palm - rel_offset_lift_palm))
                max_rel_slip_m = max(max_rel_slip_m, rel_slip)
                _, n_tact_reg, _ = _measure_tactile_pad_regions(m_eval, d_eval, meta_eval, force_thresh_n=0.12)
                tactile_samples += 1
                if n_tact_reg >= 2:
                    tactile_hits += 1

            step_counter = 0
            for _ in range(n_hold):
                mujoco.mj_step(m_eval, d_eval)
                step_counter += 1
                if step_counter % 5 == 0:
                    _record_eval_sample()

            n_transfer, n_transfer_hold = 60, 30
            lifted_pos = grasp_wrist[:3] + np.array([0.0, 0.0, self.cfg.lift_check_height_m])
            transfer_end_pos = lifted_pos + np.array([0.06, 0.0, 0.0])
            for s in range(n_transfer):
                a = (s + 1) / n_transfer
                d_eval.mocap_pos[0] = (1.0 - a) * lifted_pos + a * transfer_end_pos
                d_eval.mocap_quat[0] = (
                    r_grp * Rotation.from_euler("y", 15.0 * a, degrees=True)
                ).as_quat(scalar_first=True)
                for idx, aid in enumerate(meta_eval["act_ids_16"]):
                    d_eval.ctrl[aid] = float(squeeze_q16[idx])
                mujoco.mj_step(m_eval, d_eval)
                step_counter += 1
                if step_counter % 5 == 0:
                    _record_eval_sample()

            transfer_end_quat = (r_grp * Rotation.from_euler("y", 15.0, degrees=True)).as_quat(scalar_first=True)
            for _ in range(n_transfer_hold):
                d_eval.mocap_pos[0] = transfer_end_pos
                d_eval.mocap_quat[0] = transfer_end_quat
                for idx, aid in enumerate(meta_eval["act_ids_16"]):
                    d_eval.ctrl[aid] = float(squeeze_q16[idx])
                mujoco.mj_step(m_eval, d_eval)
                step_counter += 1
                if step_counter % 5 == 0:
                    _record_eval_sample()

            sustained_tactile_ratio = float(tactile_hits / max(tactile_samples, 1))
            eval_contacts, _, end_tactile_regions = _measure_tactile_pad_regions(
                m_eval, d_eval, meta_eval, force_thresh_n=0.12
            )

            if (
                lift_dz < 0.10
                or hold_min_dz < 0.08
                or max_rel_slip_m > 0.04
                or sustained_tactile_ratio < 0.75
                or len(end_tactile_regions) < 2
            ):
                last_fail = (
                    f"native_lift_failed(dz={lift_dz:.3f},hold_min={hold_min_dz:.3f},"
                    f"slip={max_rel_slip_m:.3f},tact_ratio={sustained_tactile_ratio:.2f},"
                    f"tact_reg={len(end_tactile_regions)},contacts={eval_contacts})"
                )
                continue

            if grasp_id_prefix is not None:
                grasp_id = grasp_id_prefix if max_per_pair == 1 else f"{grasp_id_prefix}_c{k}"
            else:
                grasp_id = f"{obj.object_id}__{taxonomy.grasp_type}__p{pose_index}_c{k}"
            cand = GraspCandidate(
                grasp_id=grasp_id,
                object_id=obj.object_id,
                grasp_type=taxonomy.grasp_type,
                template_id=taxonomy.template_id,
                pose_index=pose_index,
                object_initial_pose=[float(x) for x in obj_pose_w],
                object_scale=list(obj.scale),
                pregrasp_wrist_pose=[float(x) for x in pre_wrist],
                pregrasp_finger_qpos=[float(x) for x in pre_q16],
                grasp_wrist_pose=[float(x) for x in grasp_wrist],
                grasp_finger_qpos=[float(x) for x in grasp_q16],
                squeeze_wrist_pose=[float(x) for x in grasp_wrist],
                squeeze_finger_qpos=[float(x) for x in squeeze_q16],
                target_contact_positions=ho_c["pos"].tolist(),
                target_contact_normals=ho_c["normal"].tolist(),
                target_contact_bodies=list(ho_c["bodies"]),
                source_reference={
                    "route": "route_b_native_dexonomy",
                    "template_id": taxonomy.template_id,
                    "family": taxonomy.family,
                    "feix_id": taxonomy.feix_id,
                    "coarse_candidate_idx": k,
                },
                retargeting_error={
                    "coarse_max_dist_m": float(coarse["max_dist"][k]),
                    "coarse_max_normal_err": float(coarse["max_norm_err"][k]),
                    "coarse_qp_err": float(coarse["qp_err"][k]),
                    "refine_qp_err": float(refine_qp_res),
                    "refine_min_ho_dist_m": float(min_ho_dist),
                    "refine_num_regions": float(len(contact_region_set)),
                    "refine_tactile_regions": float(len(tactile_region_set)),
                    "pregrasp_clearance_m": float(pre_clear),
                    "native_eval_lift_dz_m": float(lift_dz),
                    "native_eval_hold_min_dz_m": float(hold_min_dz),
                    "native_eval_transfer_slip_m": float(max_rel_slip_m),
                    "native_eval_sustained_tactile_ratio": float(sustained_tactile_ratio),
                    "native_eval_tactile_regions": float(len(end_tactile_regions)),
                    "native_eval_regions": float(len(end_tactile_regions)),
                    "native_eval_contacts": float(eval_contacts),
                },
                validation_status="valid",
                failure_reason="",
            )
            candidates.append(cand)

        return candidates, ("" if candidates else last_fail)

    def _synthesize_single_template(
        self,
        tm_clean: trimesh.Trimesh,
        obj: ObjectRecord,
        obj_pose_w: list[float],
        taxonomy: GraspTaxonomyEntry,
        *,
        pose_index: int = 0,
        max_candidates: int = 1,
        grasp_id_prefix: str | None = None,
    ) -> tuple[list[GraspCandidate], dict[str, Any]]:
        coarse, counters = self._coarse_match_gpu(tm_clean, obj, obj_pose_w, taxonomy)
        num_coarse = int(coarse["grasp_pose"].shape[0])
        if num_coarse == 0:
            if counters["pass_pose"] == 0:
                reason = "coarse_pose_orientation"
            elif counters["pass_loss"] == 0:
                reason = "coarse_geometry_mismatch"
            elif counters["pass_table"] == 0:
                reason = "coarse_table_collision"
            elif counters["pass_mesh"] == 0:
                reason = "coarse_mesh_penetration"
            else:
                reason = "coarse_qp_infeasible"
            return [], {"counters": counters, "num_coarse": 0, "num_valid": 0, "reason": reason}

        refined, reason = self._refine_and_validate_cpu(
            obj,
            obj_pose_w,
            taxonomy,
            coarse,
            pose_index,
            max_per_pair=max_candidates,
            grasp_id_prefix=grasp_id_prefix,
        )
        return refined, {
            "counters": counters,
            "num_coarse": num_coarse,
            "num_valid": len(refined),
            "reason": "" if refined else reason,
        }

    def synthesize_for_case(
        self,
        obj: ObjectRecord,
        obj_pose_w: list[float],
        taxonomy: GraspTaxonomyEntry,
        *,
        pose_index: int = 0,
        max_candidates: int = 1,
        grasp_id_prefix: str | None = None,
    ) -> tuple[list[GraspCandidate], dict[str, Any]]:
        """Synthesize native APEX 3-state grasps for an exact (object, pose, grasp_type) case."""
        return self.synthesize_for_case_templates(
            obj,
            obj_pose_w,
            [taxonomy],
            pose_index=pose_index,
            max_candidates=max_candidates,
            grasp_id_prefix=grasp_id_prefix,
        )

    def synthesize_for_case_templates(
        self,
        obj: ObjectRecord,
        obj_pose_w: list[float],
        templates: Sequence[GraspTaxonomyEntry],
        *,
        pose_index: int = 0,
        max_candidates: int = 1,
        grasp_id_prefix: str | None = None,
    ) -> tuple[list[GraspCandidate], dict[str, Any]]:
        """Synthesize native APEX 3-state grasps trying a list of templates in order until filled."""
        tm_clean = trimesh.load(obj.simplified_mesh, force="mesh", process=False)
        tm_clean = trimesh.Trimesh(
            vertices=np.asarray(tm_clean.vertices, dtype=np.float32),
            faces=np.asarray(tm_clean.faces, dtype=np.int32),
            process=False,
        )
        _ = tm_clean.vertex_normals

        cands: list[GraspCandidate] = []
        best_dbg: dict[str, Any] = {"counters": {}, "num_coarse": 0, "num_valid": 0, "reason": "no_templates"}
        for tax in templates:
            if tax.validation_status != "valid":
                continue
            rem = max_candidates - len(cands)
            if rem <= 0:
                break
            sub_prefix = (
                grasp_id_prefix
                if (grasp_id_prefix is not None and not cands)
                else (f"{grasp_id_prefix}_t{len(cands)}" if grasp_id_prefix is not None else None)
            )
            sub_cands, dbg = self._synthesize_single_template(
                tm_clean,
                obj,
                obj_pose_w,
                tax,
                pose_index=pose_index,
                max_candidates=rem,
                grasp_id_prefix=sub_prefix,
            )
            cands.extend(sub_cands)
            if sub_cands or best_dbg.get("num_coarse", 0) == 0:
                best_dbg = dbg
            if len(cands) >= max_candidates:
                break
        best_dbg["num_valid"] = len(cands)
        if cands:
            best_dbg["reason"] = ""
        return cands[:max_candidates], best_dbg

    def generate_candidates(
        self,
        obj: ObjectRecord,
        taxonomies: Sequence[GraspTaxonomyEntry],
        *,
        pose_indices: Sequence[int] | None = None,
        max_per_pair: int = 2,
    ) -> tuple[list[GraspCandidate], dict[str, dict[str, int | str]]]:
        if not obj.stable_tabletop_poses:
            return [], {t.grasp_type: {"valid": 0, "reason": "no_tabletop_poses"} for t in taxonomies}

        tm_clean = trimesh.load(obj.simplified_mesh, force="mesh", process=False)
        tm_clean = trimesh.Trimesh(
            vertices=np.asarray(tm_clean.vertices, dtype=np.float32),
            faces=np.asarray(tm_clean.faces, dtype=np.int32),
            process=False,
        )
        _ = tm_clean.vertex_normals

        grouped: dict[str, list[GraspTaxonomyEntry]] = {}
        for tax in taxonomies:
            grouped.setdefault(tax.grasp_type, []).append(tax)

        p_indices = list(pose_indices) if pose_indices is not None else [0]
        all_candidates: list[GraspCandidate] = []
        stats_by_type: dict[str, dict[str, Any]] = {}

        for gtype, tmpls in grouped.items():
            type_cands: list[GraspCandidate] = []
            fail_reasons: list[str] = []
            coarse_total_pass = 0
            for pidx in p_indices:
                if pidx >= len(obj.stable_tabletop_poses):
                    continue
                obj_pose_w = obj.stable_tabletop_poses[pidx]
                for t_idx, tax in enumerate(tmpls):
                    if tax.validation_status != "valid":
                        continue
                    rem = max_per_pair - len(type_cands)
                    if rem <= 0:
                        break
                    coarse, counters = self._coarse_match_gpu(tm_clean, obj, obj_pose_w, tax)
                    coarse_total_pass += counters["pass_qp"]
                    if coarse["grasp_pose"].shape[0] == 0:
                        if counters["pass_pose"] == 0:
                            fail_reasons.append("coarse_pose_orientation")
                        elif counters["pass_loss"] == 0:
                            fail_reasons.append("coarse_geometry_mismatch")
                        elif counters["pass_table"] == 0:
                            fail_reasons.append("coarse_table_collision")
                        elif counters["pass_mesh"] == 0:
                            fail_reasons.append("coarse_mesh_penetration")
                        else:
                            fail_reasons.append("coarse_qp_infeasible")
                        continue

                    sub_prefix = (
                        None
                        if t_idx == 0
                        else f"{obj.object_id}__{gtype}__p{pidx}_t{t_idx}"
                    )
                    refined, reason = self._refine_and_validate_cpu(
                        obj,
                        obj_pose_w,
                        tax,
                        coarse,
                        pidx,
                        max_per_pair=rem,
                        grasp_id_prefix=sub_prefix,
                    )
                    type_cands.extend(refined)
                    if reason:
                        fail_reasons.append(reason)
                    if len(type_cands) >= max_per_pair:
                        break
                if len(type_cands) >= max_per_pair:
                    break

            all_candidates.extend(type_cands[:max_per_pair])
            stats_by_type[gtype] = {
                "valid": len(type_cands[:max_per_pair]),
                "coarse_pass_qp": coarse_total_pass,
                "reason": "" if type_cands else (fail_reasons[0] if fail_reasons else "unknown"),
            }

        return all_candidates, stats_by_type


def evolve_template_from_candidate(
    cand: GraspCandidate,
    base_taxonomy: GraspTaxonomyEntry,
    *,
    round_idx: int = 1,
    fk_model: tuple[mujoco.MjModel, mujoco.MjData] | None = None,
) -> GraspTaxonomyEntry | None:
    """Create an evolved native APEX template from a physics-verified GraspCandidate."""
    q16 = np.clip(
        np.asarray(cand.grasp_finger_qpos, dtype=np.float32),
        ACTIVE_JOINT_LOWER,
        ACTIVE_JOINT_UPPER,
    )
    q21 = active_to_all_21_qpos(q16)

    wrist_pose = np.asarray(cand.grasp_wrist_pose, dtype=np.float64)
    t_palm = wrist_pose[:3]
    R_palm = Rotation.from_quat(wrist_pose[3:7], scalar_first=True).as_matrix()

    by_pad: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for pos_w, nrm_w, bname in zip(
        cand.target_contact_positions,
        cand.target_contact_normals,
        cand.target_contact_bodies,
    ):
        clean_b = bname.removeprefix("hand/")
        if "tactile" not in clean_b:
            continue
        p_h = R_palm.T @ (np.asarray(pos_w, dtype=np.float64) - t_palm)
        n_h = R_palm.T @ np.asarray(nrm_w, dtype=np.float64)
        n_norm = float(np.linalg.norm(n_h))
        if n_norm < 1e-8:
            continue
        n_h /= n_norm
        pos_list, nrm_list = by_pad.setdefault(clean_b, ([], []))
        pos_list.append(p_h)
        nrm_list.append(n_h)

    tactile_regions = {_body_to_region(b) for b in by_pad}
    if len(tactile_regions) < 2:
        return None

    contact_bodies: list[str] = []
    cpn_palm: list[list[float]] = []
    for bname, (pos_list, nrm_list) in by_pad.items():
        p_mean = np.mean(np.stack(pos_list, axis=0), axis=0)
        n_mean = np.mean(np.stack(nrm_list, axis=0), axis=0)
        n_norm = float(np.linalg.norm(n_mean))
        n_mean = nrm_list[0] if n_norm < 1e-8 else (n_mean / n_norm)
        contact_bodies.append(bname)
        cpn_palm.append([float(x) for x in p_mean] + [float(x) for x in n_mean])

    if fk_model is None:
        spec_fk = load_native_apex_spec(
            with_tactile=False, add_freejoint=False, reset_options_for_scene=False
        )
        m_fk = spec_fk.compile()
        d_fk = mujoco.MjData(m_fk)
    else:
        m_fk, d_fk = fk_model

    joint_idx = {m_fk.joint(i).name: i for i in range(m_fk.njnt)}
    body_idx = {m_fk.body(i).name: i for i in range(m_fk.nbody)}
    palm_id = body_idx["right_palm_link"]

    mujoco.mj_resetData(m_fk, d_fk)
    for idx, jname in enumerate(ALL_HAND_JOINTS):
        d_fk.qpos[m_fk.jnt_qposadr[joint_idx[jname]]] = float(q21[idx])
    mujoco.mj_forward(m_fk, d_fk)
    palm_pos = d_fk.xpos[palm_id]
    palm_rot = d_fk.xmat[palm_id].reshape(3, 3)

    skt_palm: list[list[float]] = []
    for b0, b1 in _SKELETON_BODY_PAIRS:
        p0_w = d_fk.xpos[body_idx[b0]]
        p1_w = d_fk.xpos[body_idx[b1]]
        p0_h = palm_rot.T @ (p0_w - palm_pos)
        p1_h = palm_rot.T @ (p1_w - palm_pos)
        skt_palm.append([float(x) for x in p0_h] + [float(x) for x in p1_h])

    return GraspTaxonomyEntry(
        grasp_type=base_taxonomy.grasp_type,
        template_id=f"{base_taxonomy.template_id}__evo{round_idx}_{cand.grasp_id}",
        family=base_taxonomy.family,
        feix_id=base_taxonomy.feix_id,
        description=f"Evolved round-{round_idx} APEX template from verified grasp {cand.grasp_id}.",
        active_joint_names=list(ACTIVE_FINGER_JOINTS),
        finger_qpos=[float(x) for x in q16],
        hand_qpos_21=[float(x) for x in q21],
        contact_bodies=contact_bodies,
        contact_points_palm=cpn_palm,
        required_cbody_groups=list(base_taxonomy.required_cbody_groups),
        skeleton_segments_palm=skt_palm,
        surface_contact_error_m=0.0,
        self_collision_free=True,
        validation_status="valid",
    )
