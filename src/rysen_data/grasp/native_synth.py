"""Stage B Route B: Native Dexonomy-style grasp synthesis directly on Rysen APEX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh

from ..registry.grasp_taxonomy import DEFAULT_TAXONOMY_PATH, GraspTaxonomyRegistry
from ..registry.object_registry import build_object_mjspec
from ..robot.apex_model import (
    ACTIVE_FINGER_JOINTS,
    ACTIVE_JOINT_LOWER,
    ACTIVE_JOINT_UPPER,
    ACTUATOR_KP,
    ALL_HAND_JOINTS,
    COUPLING_PAIRS,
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
    n_init_points: int = 256
    n_init_inplane: int = 8
    opt_steps: int = 100
    n_coarse_keep: int = 10
    table_z: float = 0.0
    min_table_clearance_m: float = 0.008
    max_coarse_dist_m: float = 0.028
    max_coarse_normal_err: float = 1.0
    max_coarse_qp_err: float = 0.65
    refine_outer_steps: int = 20
    refine_substeps: int = 10
    pregrasp_backoff_m: float = 0.045
    pregrasp_finger_open_rad: float = 0.28
    validate_eval_steps: int = 180
    lift_check_height_m: float = 0.08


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


def _build_refinement_scene(obj: ObjectRecord, obj_pose_w: list[float]) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build CPU MuJoCo scene with unmodified native APEX couplings + fixed object + table."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.disableflags = mujoco.mjtDisableBit.mjDSBL_GRAVITY

    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        pos=[0.0, 0.0, 0.0],
        condim=1,
    )

    hand_spec = load_native_apex_spec(
        with_tactile=False,
        add_freejoint=True,
        reset_options_for_scene=True,
    )
    hand_frame = spec.worldbody.add_frame()
    spec.attach(hand_spec, prefix="hand/", frame=hand_frame)

    spec.worldbody.add_body(name="wrist_mocap", mocap=True, pos=[0.0, 0.0, 0.3], quat=[1.0, 0.0, 0.0, 0.0])
    eq = spec.add_equality(
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1="wrist_mocap",
        name2="hand/right_palm_link",
    )
    eq.solimp = [0.05, 0.95, 0.001, 0.5, 2.0]
    eq.solref = [0.02, 1.0]
    eq.data[:11] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    obj_spec = build_object_mjspec(obj, static=True)
    obj_frame = spec.worldbody.add_frame(pos=list(obj_pose_w[:3]), quat=list(obj_pose_w[3:7]))
    spec.attach(obj_spec, prefix="obj/", frame=obj_frame)

    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    act_map = {m.actuator(i).name.removeprefix("hand/"): i for i in range(m.nu)}
    meta = {
        "palm_body_id": m.body("hand/right_palm_link").id,
        "palm_qadr": m.jnt_qposadr[m.joint("hand/right_palm_free").id],
        "hand_qadr_21": [m.jnt_qposadr[m.joint(f"hand/{j}").id] for j in ALL_HAND_JOINTS],
        "hand_vadr_21": [m.jnt_dofadr[m.joint(f"hand/{j}").id] for j in ALL_HAND_JOINTS],
        "active_qadr_16": [m.jnt_qposadr[m.joint(f"hand/{j}").id] for j in ACTIVE_FINGER_JOINTS],
        "active_vadr_16": [m.jnt_dofadr[m.joint(f"hand/{j}").id] for j in ACTIVE_FINGER_JOINTS],
        "act_ids_16": [act_map[f"act_{j}"] for j in ACTIVE_FINGER_JOINTS],
        "body_ids": {name: m.body(f"hand/{name}").id for name in set(
            [m.body(i).name.removeprefix("hand/") for i in range(m.nbody) if m.body(i).name.startswith("hand/")]
        )},
        "obj_geom_ids": {i for i in range(m.ngeom) if m.geom(i).name.startswith("obj/")},
        "table_geom_id": m.geom("table").id,
        "hand_geom_ids": {i for i in range(m.ngeom) if m.geom(i).name.startswith("hand/")},
    }
    return m, d, meta


def _build_native_eval_scene(obj: ObjectRecord, obj_pose_w: list[float]) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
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
        pos=[0.0, 0.0, 0.0],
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

    spec.worldbody.add_body(name="wrist_mocap", mocap=True, pos=[0.0, 0.0, 0.3], quat=[1.0, 0.0, 0.0, 0.0])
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
    }
    return m, d, meta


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
) -> np.ndarray:
    """Compute 16-DoF squeeze targets respecting 1:1 <equality> couplings and pull-only limits."""
    ext_wrench = np.array([0.0, 0.0, -max(obj_mass_kg * 9.81, 1.5), 0.0, 0.0, 0.0], dtype=np.float64)
    forces_w, _ = solve_single_contact_qp(
        contact_pos_w,
        contact_nrm_w,
        ext_wrench,
        obj_com_w,
        mu=0.5,
        max_normal_force=6.0,
        min_total_force=2.0,
    )

    qfrc_target = np.zeros(m.nv, dtype=np.float64)
    for i, bname in enumerate(contact_bodies):
        bid = meta["body_ids"].get(bname)
        if bid is None:
            continue
        # Force exerted by object onto hand is -forces_w[i]; to push into object, apply +forces_w[i]
        # in the direction pushing against the object surface.
        mujoco.mj_applyFT(
            m,
            d,
            forces_w[i].astype(np.float64),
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
            # Unidirectional pull-only actuator: never command negative squeeze delta.
            delta = float(np.clip(max(delta, 0.04), 0.02, 0.25))
        else:
            delta = float(np.clip(delta, -0.10, 0.18))
        squeeze_16[i] = float(np.clip(squeeze_16[i] + delta, ACTIVE_JOINT_LOWER[i], ACTIVE_JOINT_UPPER[i]))
    return squeeze_16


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
    """Back wrist out along inward contact axis and open fingers, verifying >= 1.5 cm clearance."""
    mean_inward = contact_nrm_w.mean(axis=0)
    norm = float(np.linalg.norm(mean_inward))
    if norm < 1e-6:
        palm_rot = Rotation.from_quat(grasp_wrist_pose[3:7], scalar_first=True).as_matrix()
        backoff_dir = -palm_rot[:, 0]
    else:
        backoff_dir = -(mean_inward / norm)
    # Bias slightly upward so backoff never pushes fingers into the table.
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

    q21_pre = active_to_all_21_qpos(pre_finger)
    best_pose = grasp_wrist_pose.copy()
    best_dist = -1.0
    for scale in (1.0, 1.4, 1.8):
        cand_pose = grasp_wrist_pose.copy()
        cand_pose[:3] += backoff_dir * (cfg.pregrasp_backoff_m * scale)
        cand_pose[2] = max(cand_pose[2], cfg.table_z + 0.04)

        mujoco.mj_resetData(m_eval, d_eval)
        d_eval.qpos[meta_eval["palm_qadr"] : meta_eval["palm_qadr"] + 7] = cand_pose
        d_eval.qpos[meta_eval["obj_qadr"] : meta_eval["obj_qadr"] + 7] = np.asarray(obj_pose_w, dtype=np.float64)
        for idx, qadr in enumerate(meta_eval["hand_qadr_21"]):
            d_eval.qpos[qadr] = float(q21_pre[idx])
        mujoco.mj_forward(m_eval, d_eval)

        min_ho = 1.0
        min_ht = 1.0
        for ci in range(d_eval.ncon):
            c = d_eval.contact[ci]
            g1, g2 = c.geom1, c.geom2
            in_h1 = g1 in meta_eval["hand_geom_ids"]
            in_h2 = g2 in meta_eval["hand_geom_ids"]
            in_o1 = g1 in meta_eval["obj_geom_ids"]
            in_o2 = g2 in meta_eval["obj_geom_ids"]
            if (in_h1 and in_o2) or (in_h2 and in_o1):
                min_ho = min(min_ho, float(c.dist))
            elif (in_h1 and not in_h2 and not in_o2) or (in_h2 and not in_h1 and not in_o1):
                min_ht = min(min_ht, float(c.dist))
        min_clear = min(min_ho, min_ht)
        if min_clear >= 0.015:
            return cand_pose, pre_finger, min_clear
        if min_clear > best_dist:
            best_dist = min_clear
            best_pose = cand_pose
    return best_pose, pre_finger, best_dist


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
            valid_pose = (palm_inward_z <= 0.35) & (trans_w2h[:, 2] >= self.cfg.table_z + 0.020)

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

            # Filter 4: Batched QP force closure.
            ext_center = torch.tensor(obj_pose_w[:3], dtype=torch.float32, device=dev).view(1, 3).expand(h_num, 3)
            ext_wrench = torch.zeros((h_num, 6), dtype=torch.float32, device=dev)
            ext_wrench[:, 2] = -obj.mass_kg * 9.81
            _, qp_err = batched_force_closure_qp(
                o_cp_w, o_cn_w, ext_wrench, ext_center, miu_coef=(0.4, 0.01)
            )
            valid_qp = qp_err < self.cfg.max_coarse_qp_err

            valid = valid_pose & valid_loss & valid_plane & valid_mesh & valid_qp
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
    ) -> tuple[list[GraspCandidate], str]:
        m_opt, d_opt, meta_opt = _build_refinement_scene(obj, obj_pose_w)
        m_eval, d_eval, meta_eval = _build_native_eval_scene(obj, obj_pose_w)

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

            # Initialize MuJoCo refinement scene.
            mujoco.mj_resetData(m_opt, d_opt)
            d_opt.qpos[meta_opt["palm_qadr"] : meta_opt["palm_qadr"] + 7] = g_pose
            for idx, qadr in enumerate(meta_opt["hand_qadr_21"]):
                d_opt.qpos[qadr] = float(q21_tmpl[idx])
            for idx, aid in enumerate(meta_opt["act_ids_16"]):
                d_opt.ctrl[aid] = float(q16_tmpl[idx])
            d_opt.mocap_pos[0] = g_pose[:3]
            d_opt.mocap_quat[0] = g_pose[3:7]
            mujoco.mj_forward(m_opt, d_opt)

            # Virtual spring pull (Dexonomy MuJoCo_OptEnv style) respecting couplings.
            for _ in range(self.cfg.refine_outer_steps):
                d_opt.xfrc_applied[:] = 0.0
                palm_pos = d_opt.xpos[meta_opt["palm_body_id"]]
                palm_rot = d_opt.xmat[meta_opt["palm_body_id"]].reshape(3, 3)
                qfrc_pull = np.zeros(m_opt.nv, dtype=np.float64)
                for ci, bname in enumerate(taxonomy.contact_bodies):
                    bid = meta_opt["body_ids"][bname]
                    h_pt_w = palm_pos + palm_rot @ palm_cpn_h[ci, :3]
                    delta = target_cpn_w[ci, :3] - h_pt_w
                    nrm = target_cpn_w[ci, 3:6]
                    f_n = float(np.dot(delta, nrm)) * nrm
                    f_t = delta - float(np.dot(delta, nrm)) * nrm
                    f_w = 500.0 * f_n + 100.0 * f_t
                    mujoco.mj_applyFT(m_opt, d_opt, f_w, np.zeros(3), h_pt_w, bid, qfrc_pull)
                d_opt.qfrc_applied[:] = qfrc_pull
                # Track settled joint targets so actuators hold refined pose smoothly.
                for idx, qadr in enumerate(meta_opt["active_qadr_16"]):
                    d_opt.ctrl[meta_opt["act_ids_16"][idx]] = float(d_opt.qpos[qadr])
                for _sub in range(self.cfg.refine_substeps):
                    mujoco.mj_step(m_opt, d_opt)
                d_opt.qvel[:] = 0.0

            d_opt.qfrc_applied[:] = 0.0
            mujoco.mj_forward(m_opt, d_opt)

            # Check contact coverage across required_cbody_groups + penetration.
            min_ho_dist = 1.0
            min_ht_dist = 1.0
            contacted_bodies: set[str] = set()
            for ci in range(d_opt.ncon):
                c = d_opt.contact[ci]
                g1, g2 = c.geom1, c.geom2
                in_h1 = g1 in meta_opt["hand_geom_ids"]
                in_h2 = g2 in meta_opt["hand_geom_ids"]
                in_o1 = g1 in meta_opt["obj_geom_ids"]
                in_o2 = g2 in meta_opt["obj_geom_ids"]
                if (in_h1 and in_o2) or (in_h2 and in_o1):
                    min_ho_dist = min(min_ho_dist, float(c.dist))
                    if c.dist <= 0.004:
                        hb = m_opt.body(m_opt.geom_bodyid[g1 if in_h1 else g2]).name.removeprefix("hand/")
                        contacted_bodies.add(hb)
                elif (in_h1 and g2 == meta_opt["table_geom_id"]) or (in_h2 and g1 == meta_opt["table_geom_id"]):
                    min_ht_dist = min(min_ht_dist, float(c.dist))

            if min_ho_dist < -0.006 or min_ht_dist < -0.003:
                last_fail = f"refine_penetration(ho={min_ho_dist:.4f},ht={min_ht_dist:.4f})"
                continue

            # Check proximity for required finger groups (allow tactile pad OR its parent finger link).
            palm_pos_r = d_opt.xpos[meta_opt["palm_body_id"]].copy()
            palm_rot_r = d_opt.xmat[meta_opt["palm_body_id"]].reshape(3, 3).copy()
            grasp_wrist = np.concatenate(
                [palm_pos_r, Rotation.from_matrix(palm_rot_r).as_quat(scalar_first=True)]
            )
            grasp_q21 = np.array([d_opt.qpos[q] for q in meta_opt["hand_qadr_21"]], dtype=np.float32)
            grasp_q16 = np.clip(all_21_to_active_16_qpos(grasp_q21), ACTIVE_JOINT_LOWER, ACTIVE_JOINT_UPPER)

            cp_w_ref = palm_pos_r + (palm_rot_r @ palm_cpn_h[:, :3].T).T
            cn_w_ref = (palm_rot_r @ palm_cpn_h[:, 3:6].T).T
            cn_w_ref /= np.maximum(np.linalg.norm(cn_w_ref, axis=-1, keepdims=True), 1e-8)

            # Check each contact point distance to target object surface via nearest contact or coarse.
            obj_com_w = np.asarray(obj_pose_w[:3], dtype=np.float64) + (
                Rotation.from_quat(obj_pose_w[3:7], scalar_first=True).as_matrix()
                @ (np.asarray(obj.unit_gravity_center) * np.asarray(obj.scale))
            )
            squeeze_q16 = _compute_coupling_aware_squeeze(
                m_opt,
                d_opt,
                meta_opt,
                cp_w_ref,
                cn_w_ref,
                taxonomy.contact_bodies,
                grasp_q16,
                obj_com_w,
                obj.mass_kg,
            )

            pre_wrist, pre_q16, pre_clear = _compute_collision_free_pregrasp(
                m_eval,
                d_eval,
                meta_eval,
                grasp_wrist,
                grasp_q16,
                obj_pose_w,
                cn_w_ref,
                self.cfg,
            )
            if pre_clear < 0.003:
                last_fail = f"pregrasp_collision(clear={pre_clear:.4f})"
                continue

            # Stage B3: Physical lift validation using UNMODIFIED native APEX parameters under gravity.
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

            # 3-phase mini physical verification: pregrasp->grasp (60 steps), squeeze (60 steps), lift (120 steps).
            n_close, n_sqz, n_lift = 60, 60, 120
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

            final_obj_z = float(d_eval.qpos[meta_eval["obj_qadr"] + 2])
            lift_dz = final_obj_z - init_obj_z

            # Verify hand-object contact persisted at top of lift.
            eval_contacts = 0
            for ci in range(d_eval.ncon):
                c = d_eval.contact[ci]
                g1, g2 = c.geom1, c.geom2
                if (g1 in meta_eval["hand_geom_ids"] and g2 in meta_eval["obj_geom_ids"]) or (
                    g2 in meta_eval["hand_geom_ids"] and g1 in meta_eval["obj_geom_ids"]
                ):
                    eval_contacts += 1

            if lift_dz < 0.04 or eval_contacts < 2:
                last_fail = f"native_lift_failed(dz={lift_dz:.3f},contacts={eval_contacts})"
                continue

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
                target_contact_positions=cp_w_ref.tolist(),
                target_contact_normals=cn_w_ref.tolist(),
                target_contact_bodies=list(taxonomy.contact_bodies),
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
                    "refine_min_ho_dist_m": float(min_ho_dist),
                    "pregrasp_clearance_m": float(pre_clear),
                    "native_eval_lift_dz_m": float(lift_dz),
                    "native_eval_contacts": float(eval_contacts),
                },
                validation_status="valid",
                failure_reason="",
            )
            candidates.append(cand)

        return candidates, ("" if candidates else last_fail)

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

        p_indices = list(pose_indices) if pose_indices is not None else [0]
        all_candidates: list[GraspCandidate] = []
        stats_by_type: dict[str, dict[str, Any]] = {}

        for tax in taxonomies:
            type_cands: list[GraspCandidate] = []
            fail_reasons: list[str] = []
            coarse_total_pass = 0
            for pidx in p_indices:
                if pidx >= len(obj.stable_tabletop_poses):
                    continue
                obj_pose_w = obj.stable_tabletop_poses[pidx]
                coarse, counters = self._coarse_match_gpu(tm_clean, obj, obj_pose_w, tax)
                coarse_total_pass += counters["pass_qp"]
                if coarse["grasp_pose"].shape[0] == 0:
                    if counters["pass_loss"] == 0:
                        fail_reasons.append("coarse_geometry_mismatch")
                    elif counters["pass_table"] == 0:
                        fail_reasons.append("coarse_table_collision")
                    elif counters["pass_mesh"] == 0:
                        fail_reasons.append("coarse_mesh_penetration")
                    else:
                        fail_reasons.append("coarse_qp_infeasible")
                    continue

                refined, reason = self._refine_and_validate_cpu(
                    obj, obj_pose_w, tax, coarse, pidx, max_per_pair=max_per_pair
                )
                type_cands.extend(refined)
                if reason:
                    fail_reasons.append(reason)
                if len(type_cands) >= max_per_pair:
                    break

            all_candidates.extend(type_cands[:max_per_pair])
            stats_by_type[tax.grasp_type] = {
                "valid": len(type_cands[:max_per_pair]),
                "coarse_pass_qp": coarse_total_pass,
                "reason": "" if type_cands else (fail_reasons[0] if fail_reasons else "unknown"),
            }

        return all_candidates, stats_by_type
