"""Dexonomy-based grasp synthesis (init -> grasp/squeeze/pregrasp -> physical lift filter) for Rysen APEX."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh

from . import ensure_dexonomy_on_path

ensure_dexonomy_on_path()

from dexonomy.qp.qp_batched import get_qp_error_batched  # noqa: E402
from dexonomy.util.torch_util import (  # noqa: E402
    torch_inv_transform_points,
    torch_matrix_to_quaternion,
    torch_multiply_pose,
    torch_normal_to_rot,
    torch_normalize_vector,
    torch_quaternion_to_matrix,
    torch_transform_points,
)
from dexonomy.util.warp_util import WarpCollisionEnv  # noqa: E402
import dexonomy.util.warp_util as _dex_wu  # noqa: E402
import warp as _wp  # noqa: E402

_wp.set_module_options({"enable_backward": True}, _dex_wu)

from ..assets.apex_hand import (  # noqa: E402
    APEX_FINGER_JOINTS,
    TOPDOWN_PALM_QUAT,
    TOPDOWN_WRIST_ORIGIN,
    WRIST_JOINTS,
    get_apex_hand_spec,
)
from ..assets.objects import DGN_5K_DIR, get_object_cfg, get_table_spec  # noqa: E402
from .apex_templates import ApexTemplate, build_apex_template, list_apex_templates  # noqa: E402


_COUPLED_PASSIVE_PAIRS: tuple[tuple[str, str], ...] = (
    ("right_thumb_j3", "right_thumb_j4"),
    ("right_index_j2", "right_index_j3"),
    ("right_middle_j2", "right_middle_j3"),
    ("right_ring_j2", "right_ring_j3"),
    ("right_pinky_j2", "right_pinky_j3"),
)


def _sync_passive_qpos(model: mujoco.MjModel, data: mujoco.MjData, prefix: str = "hand_") -> None:
    """Match coupled passive distal joints to their driving joints at reset."""
    for drv, pas in _COUPLED_PASSIVE_PAIRS:
        drv_adr = model.jnt_qposadr[model.joint(f"{prefix}{drv}").id]
        pas_adr = model.jnt_qposadr[model.joint(f"{prefix}{pas}").id]
        data.qpos[pas_adr] = data.qpos[drv_adr]


@dataclass(frozen=True)
class ObjectMeshSpec:
    name: str
    mesh: trimesh.Trimesh
    scale: np.ndarray  # [3]
    pose_w: np.ndarray  # [7] (x,y,z, qw,qx,qy,qz)
    mass: float


def load_object_mesh_spec(
    object_name: str,
    *,
    scale: float = 0.10,
    pose_index: int = 0,
    mass: float = 0.12,
    half_extent: float = 0.025,
) -> ObjectMeshSpec:
    """Load an unscaled trimesh + tabletop world pose matching assets/objects.py."""
    if object_name == "cube":
        tm = trimesh.creation.box(extents=[2 * half_extent, 2 * half_extent, 2 * half_extent])
        return ObjectMeshSpec(
            name="cube",
            mesh=tm,
            scale=np.ones(3, dtype=np.float32),
            pose_w=np.array([0.0, 0.0, half_extent, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            mass=0.10,
        )
    if object_name.startswith("dgn:"):
        oid = object_name.removeprefix("dgn:")
        obj_dir = DGN_5K_DIR / "processed_data" / oid
        mesh_path = obj_dir / "mesh" / "simplified.obj"
        pose_path = obj_dir / "info" / "tabletop_pose.json"
        if not mesh_path.is_file():
            raise FileNotFoundError(f"Missing DGN_5k simplified mesh: {mesh_path}")
        tm = trimesh.load(str(mesh_path), force="mesh")
        poses = json.loads(pose_path.read_text(encoding="utf-8"))
        pose = poses[pose_index]
        pose_w = np.array(
            [pose[0] * scale, pose[1] * scale, pose[2] * scale, pose[3], pose[4], pose[5], pose[6]],
            dtype=np.float32,
        )
        return ObjectMeshSpec(
            name=object_name,
            mesh=tm,
            scale=np.array([scale, scale, scale], dtype=np.float32),
            pose_w=pose_w,
            mass=mass,
        )
    raise ValueError(f"Unsupported object_name for synthesis: {object_name}")


def _sample_surface_inits(
    tm_obj: trimesh.Trimesh,
    n_points: int = 256,
    n_inplane: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Dexonomy obj_loader.sample_init_pose: sample surface points, normals, and in-plane rolls."""
    points, tri_ind = trimesh.sample.sample_surface_even(tm_obj, n_points)
    if len(points) < n_points:
        extra_p, extra_t = trimesh.sample.sample_surface(tm_obj, n_points - len(points))
        points = np.concatenate([points, extra_p], axis=0)
        tri_ind = np.concatenate([tri_ind, extra_t], axis=0)
    normals = -tm_obj.face_normals[tri_ind]
    rot_base = torch_normal_to_rot(
        torch.tensor(normals, dtype=torch.float32)
    ).numpy()[None]  # [1, P, 3, 3]
    angles = np.linspace(-np.pi, np.pi, n_inplane, endpoint=False)
    # Inline X-axis roll around contact normal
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


def _prepare_template_contact_frame(
    tmpl: ApexTemplate,
    contact_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Express template contacts in contact_idx's normal-aligned frame (Dexonomy hand_loader)."""
    h_cpn_h = tmpl.hand_cpn_h
    rot_c2h = (
        torch_normal_to_rot(torch.tensor(h_cpn_h[contact_idx, 3:].reshape(1, 3), dtype=torch.float32))
        .squeeze(0)
        .T.numpy()
        .astype(np.float32)
    )
    trans_c2h = (-rot_c2h @ h_cpn_h[contact_idx, :3]).astype(np.float32)
    hand_cpn_c = np.concatenate(
        [
            h_cpn_h[:, :3] @ rot_c2h.T + trans_c2h,
            h_cpn_h[:, 3:] @ rot_c2h.T,
        ],
        axis=-1,
    ).astype(np.float32)
    return rot_c2h, trans_c2h, hand_cpn_c


def synthesize_init_candidates(
    obj_spec: ObjectMeshSpec,
    tmpl: ApexTemplate,
    *,
    device: str = "cuda:0",
    n_points: int = 256,
    n_inplane: int = 8,
    opt_steps: int = 100,
    n_keep: int = 12,
) -> dict[str, np.ndarray]:
    """Run Dexonomy HandObjMatcher + InitFilter (plane/mesh/QP/FPS) on GPU via Warp."""
    dev = torch.device(device)
    tm_clean = trimesh.Trimesh(
        vertices=np.asarray(obj_spec.mesh.vertices, dtype=np.float32),
        faces=np.asarray(obj_spec.mesh.faces, dtype=np.int32),
        process=False,
    )
    _ = tm_clean.vertex_normals

    coll_env = WarpCollisionEnv(dev)
    col_plane = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=dev)
    coll_env.load(col_plane, [(obj_spec.name, tm_clean)])

    rot_o2c_np, trans_o2c_np = _sample_surface_inits(tm_clean, n_points=n_points, n_inplane=n_inplane)
    h_num = rot_o2c_np.shape[0]
    obj_scale = torch.tensor(obj_spec.scale, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    pose_w2so = torch.tensor(obj_spec.pose_w, dtype=torch.float32, device=dev).view(1, 7)

    # Match using the primary opposing digit (thumb=0 or palm=0 -> pick thumb if palm present)
    anchor_idx = 1 if tmpl.hand_cbody[0] == "right_palm_link" else 0
    rot_c2h_np, trans_c2h_np, hand_cpn_c_np = _prepare_template_contact_frame(tmpl, anchor_idx)

    opt_r_init = torch.tensor(rot_o2c_np, dtype=torch.float32, device=dev).unsqueeze(0)  # [1, H, 3, 3]
    opt_q = torch_matrix_to_quaternion(opt_r_init).clone().detach().requires_grad_(True)
    opt_t = torch.tensor(trans_o2c_np, dtype=torch.float32, device=dev).unsqueeze(0).clone().detach().requires_grad_(True)
    h_cpn_c = torch.tensor(hand_cpn_c_np, dtype=torch.float32, device=dev).view(1, 1, -1, 6)

    optimizer = torch.optim.Adam([{"params": opt_q, "lr": 1e-2}, {"params": opt_t, "lr": 1e-2}])

    for i in range(opt_steps):
        optimizer.zero_grad()
        opt_r = torch_quaternion_to_matrix(torch_normalize_vector(opt_q))
        h_cpn_o = torch_transform_points(h_cpn_c, opt_r, opt_t.view(1, h_num, 1, 3), 1.0 / obj_scale)
        o_cp_o, o_cn_o = coll_env.query_point(h_cpn_o[..., :3])
        loss_dist = ((obj_scale * (o_cp_o - h_cpn_o[..., :3])) ** 2).sum(dim=-1)
        loss_normal = ((o_cn_o - h_cpn_o[..., 3:]) ** 2).sum(dim=-1)
        loss = (1000.0 * loss_dist + loss_normal).mean(dim=-1).mean(dim=-1).sum()
        if i == opt_steps - 1:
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

        # Filter 1: tabletop approach preference (palm +X points downward/oblique onto table, wrist above palm)
        palm_inward_z = rot_w2h_mat[:, 2, 0]
        valid = palm_inward_z < -0.25

        # Filter 2: surface alignment loss
        max_dist = torch.sqrt(loss_dist.view(h_num, -1).max(dim=-1)[0])
        max_norm_err = loss_normal.view(h_num, -1).max(dim=-1)[0]
        valid &= (max_dist < 0.025) & (max_norm_err < 0.9)

        # Filter 3: Warp plane clearance (>2 mm above table) + mesh ray penetration
        skt_h = torch.tensor(tmpl.hand_skt_h, dtype=torch.float32, device=dev).view(1, -1, 3)
        skt_w = torch_transform_points(skt_h, rot_w2h_mat, trans_w2h.view(h_num, 1, 3))
        obj_ids = torch.zeros(h_num, dtype=torch.long, device=dev)
        valid_plane = coll_env.check_plane(skt_w, obj_ids, plane_thre=0.002)
        if (valid_plane & (palm_inward_z < -0.25)).sum() < 4:
            valid_plane = coll_env.check_plane(skt_w, obj_ids, plane_thre=-0.010)
        skt_o = torch_inv_transform_points(
            skt_w,
            rot_w2so.view(1, 3, 3).expand(h_num, 3, 3),
            trans_w2so.view(1, 1, 3),
            obj_scale.view(1, 1, 3),
        )
        valid_mesh = coll_env.check_mesh(skt_o, obj_ids)
        valid &= valid_plane & valid_mesh

        # Filter 4: Dexonomy batched QP force-closure check against object gravity
        ext_center = torch.tensor(obj_spec.pose_w[:3], dtype=torch.float32, device=dev).view(1, 3).expand(h_num, 3)
        ext_wrench = torch.zeros((h_num, 6), dtype=torch.float32, device=dev)
        ext_wrench[:, 2] = -obj_spec.mass * 9.81
        _, qp_err = get_qp_error_batched(o_cp_w, o_cn_w, ext_wrench, ext_center, miu_coef=(0.5, 0.01))
        valid &= qp_err < 0.5

        idx = torch.where(valid)[0]
        if len(idx) == 0:
            # Relax gently to best collision-free candidates ranked by match + QP error
            fallback = valid_plane & valid_mesh & (palm_inward_z < -0.15)
            idx = torch.where(fallback)[0]
        if len(idx) == 0:
            return {"grasp_pose": np.zeros((0, 7), dtype=np.float32)}

        score = max_dist[idx] * 100.0 + max_norm_err[idx] + qp_err[idx]
        order = torch.argsort(score)[: max(n_keep * 4, n_keep)]
        idx = idx[order]

        # Diversity selection (FPS on wrist position + palm axis)
        chosen = [idx[0]]
        cand_feat = torch.cat([trans_w2h[idx] * 10.0, rot_w2h_mat[idx, :, 0]], dim=-1)
        while len(chosen) < min(n_keep, len(idx)):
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
            "qp_err": qp_err[sel].cpu().numpy(),
        }


def _build_opt_mujoco(obj_name: str, obj_kwargs: dict) -> tuple[mujoco.MjModel, mujoco.MjData, dict]:
    """Build Dexonomy MuJoCo_OptEnv-style model: fixed object + floating Rysen APEX hand + mocap."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.disableflags = mujoco.mjtDisableBit.mjDSBL_GRAVITY

    hand_spec = get_apex_hand_spec(tactiles=False, wrist_dof=False)
    for g in hand_spec.geoms:
        g.solimp[:3] = [0.5, 0.99, 0.0001]
        g.solref[:2] = [0.005, 1.0]
        g.margin = 0.0
        g.condim = 1
    hand_frame = spec.worldbody.add_frame()
    hand_root = hand_frame.attach_body(hand_spec.worldbody, "hand_", "")
    hand_root.add_freejoint(name="hand_freejoint")

    mocap = spec.worldbody.add_body(name="mocap_body", mocap=True)
    spec.add_equality(
        type=mujoco.mjtEq.mjEQ_WELD,
        name1="mocap_body",
        name2="hand_world",
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        solimp=[0.5, 0.95, 0.001, 0.5, 2.0],
        data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0],
    )

    obj_cfg = get_object_cfg(obj_name, **obj_kwargs)
    obj_spec = obj_cfg.spec_fn()
    for j in list(obj_spec.joints):
        obj_spec.delete(j)
    for b in obj_spec.worldbody.bodies:
        b.pos = [0.0, 0.0, 0.0]
        b.quat = [1.0, 0.0, 0.0, 0.0]
    for g in obj_spec.geoms:
        if g.contype != 0:
            g.margin = 0.0
            g.condim = 1
    obj_frame = spec.worldbody.add_frame(pos=list(obj_cfg.init_state.pos), quat=list(obj_cfg.init_state.rot))
    obj_frame.attach_body(obj_spec.worldbody.bodies[0], "obj_", "")

    model = spec.compile()
    data = mujoco.MjData(model)
    hand_qpos2ctrl = np.zeros((model.nu, model.nv))
    mujoco.mj_forward(model, data)
    mujoco.mju_sparse2dense(
        hand_qpos2ctrl,
        data.actuator_moment,
        data.moment_rownnz,
        data.moment_rowadr,
        data.moment_colind,
    )
    meta = {
        "finger_qadr": [model.jnt_qposadr[model.joint(f"hand_{j}").id] for j in APEX_FINGER_JOINTS],
        "finger_vadr": [model.jnt_dofadr[model.joint(f"hand_{j}").id] for j in APEX_FINGER_JOINTS],
        "finger_low": np.array([model.jnt_range[model.joint(f"hand_{j}").id, 0] for j in APEX_FINGER_JOINTS]),
        "finger_high": np.array([model.jnt_range[model.joint(f"hand_{j}").id, 1] for j in APEX_FINGER_JOINTS]),
        "palm_bid": model.body("hand_right_palm_link").id,
        "obj_geom_ids": [i for i in range(model.ngeom) if model.geom(i).name.startswith("obj_")],
        "qpos2ctrl": hand_qpos2ctrl,
    }
    return model, data, meta


def refine_grasp_squeeze_pregrasp(
    obj_name: str,
    obj_kwargs: dict,
    obj_mass: float,
    tmpl: ApexTemplate,
    candidates: dict[str, np.ndarray],
) -> list[dict[str, np.ndarray]]:
    """Dexonomy gen_grasp: spring pull to contact -> QP squeeze -> obj_margin pregrasp."""
    model, data, meta = _build_opt_mujoco(obj_name, obj_kwargs)
    finger_qadr = meta["finger_qadr"]
    finger_vadr = meta["finger_vadr"]
    q2c = meta["qpos2ctrl"]
    hand_cbody = tmpl.hand_cbody
    cb_ids = [model.body(f"hand_{b}").id for b in hand_cbody]

    # Open pose for fallback pregrasp blending
    open_fingers = np.zeros(len(APEX_FINGER_JOINTS), dtype=np.float32)
    open_fingers[0] = np.deg2rad(90.0)

    refined: list[dict[str, np.ndarray]] = []
    n_cand = len(candidates["grasp_pose"])
    for k in range(n_cand):
        init_pose = candidates["grasp_pose"][k]
        obj_cpn_w = candidates["obj_cpn_w"][k]

        mujoco.mj_resetData(model, data)
        for gid in meta["obj_geom_ids"]:
            model.geom_margin[gid] = 0.0
        data.qpos[:7] = init_pose
        data.qpos[finger_qadr] = tmpl.finger_qpos
        _sync_passive_qpos(model, data)
        data.mocap_pos[0] = init_pose[:3]
        data.mocap_quat[0] = init_pose[3:]
        mujoco.mj_forward(model, data)

        # Map world contact points to hand body local frame
        hand_cp_b = []
        for idx_c, bid in enumerate(cb_ids):
            b_r = data.xmat[bid].reshape(3, 3)
            b_t = data.xpos[bid]
            hand_cp_b.append(b_r.T @ (candidates["hand_cpn_w"][k, idx_c, :3] - b_t))
        hand_cp_b_arr = np.stack(hand_cp_b, axis=0)

        # Stage 2a: Dexonomy spring contact pull -> grasp_qpos
        for _ in range(20):
            data.qfrc_applied[:] = 0.0
            for idx_c, bid in enumerate(cb_ids):
                b_r = data.xmat[bid].reshape(3, 3)
                b_t = data.xpos[bid]
                h_cp_w = b_r @ hand_cp_b_arr[idx_c] + b_t
                o_cp_w = obj_cpn_w[idx_c, :3]
                o_cn_w = obj_cpn_w[idx_c, 3:]
                delta_n = np.sum((o_cp_w - h_cp_w) * o_cn_w) * o_cn_w
                delta_t = (o_cp_w - h_cp_w) - delta_n
                spring_force = delta_n * 500.0 + delta_t * 100.0
                mujoco.mj_applyFT(model, data, spring_force, np.zeros(3), h_cp_w, bid, data.qfrc_applied)
            data.ctrl[:] = q2c[:, 6:] @ data.qpos[7 : model.nq]
            data.qvel[:] = 0.0
            for _ in range(10):
                mujoco.mj_step(model, data)

        grasp_pose = data.qpos[:7].copy()
        grasp_fingers = np.clip(data.qpos[finger_qadr].copy(), meta["finger_low"], meta["finger_high"])

        # Collect actual hand-object contacts and enforce Dexonomy required_cbody opposition
        ho_pos, ho_norm, ho_bid, ho_bnames = [], [], [], set()
        for c in data.contact:
            b1 = model.geom(c.geom1).bodyid[0]
            b2 = model.geom(c.geom2).bodyid[0]
            n1 = model.body(b1).name
            n2 = model.body(b2).name
            if n1.startswith("hand_") and n2.startswith("obj_"):
                ho_pos.append(c.pos - c.dist * c.frame[:3])
                ho_norm.append(c.frame[:3])
                ho_bid.append(b1)
                ho_bnames.add(n1.removeprefix("hand_"))
            elif n2.startswith("hand_") and n1.startswith("obj_"):
                ho_pos.append(c.pos + c.dist * c.frame[:3])
                ho_norm.append(-c.frame[:3])
                ho_bid.append(b2)
                ho_bnames.add(n2.removeprefix("hand_"))

        # Must have opposing contact groups (thumb + at least one finger)
        has_thumb = any("thumb" in b for b in ho_bnames)
        has_finger = any(any(f in b for f in ("index", "middle", "ring", "pinky")) for b in ho_bnames)
        if len(ho_pos) < 2 or not (has_thumb and has_finger):
            continue

        # Stage 2b: QP contact force + inward normal squeeze -> get_squeeze_qpos (J^T F / k_p)
        pos_t = torch.tensor(np.array(ho_pos), dtype=torch.float32).unsqueeze(0)
        norm_t = torch.tensor(np.array(ho_norm), dtype=torch.float32).unsqueeze(0)
        # Pure force-closure inward normal weights + gravity compensation
        grav_fc = torch.zeros((1, 6), dtype=torch.float32)
        obj_center = torch.tensor(
            get_object_cfg(obj_name, **obj_kwargs).init_state.pos, dtype=torch.float32
        ).unsqueeze(0)
        wrenches_fc, _ = get_qp_error_batched(pos_t, norm_t, grav_fc, obj_center, miu_coef=(0.5, 0.01))
        # Combine QP force-closure wrench with inward contact normal push so fingers grip firmly under gravity
        inward_push = 8.0 * np.array(ho_norm, dtype=np.float32)
        wrenches = 15.0 * wrenches_fc[0, :, :3].numpy() + inward_push

        data.qfrc_applied[:] = 0.0
        for p, f_vec, bid in zip(ho_pos, wrenches, ho_bid):
            mujoco.mj_applyFT(model, data, f_vec, np.zeros(3), p, bid, data.qfrc_applied)
        delta_q = data.qfrc_applied.copy()
        gains = model.actuator_gainprm[:, 0]
        for j_i in range(6, model.nv):
            act_ids = np.where(q2c[:, j_i] != 0)[0]
            if len(act_ids) > 0:
                delta_q[j_i] /= max(1e-6, gains[act_ids[0]] * q2c[act_ids[0]].sum())
        flex_bias = np.zeros_like(grasp_fingers)
        for j_idx, jname in enumerate(APEX_FINGER_JOINTS):
            if jname in ("right_thumb_j1", "right_thumb_j3") or jname.endswith(("_j1", "_j2")):
                flex_bias[j_idx] = 0.22
        squeeze_fingers = np.clip(
            grasp_fingers + np.clip(delta_q[finger_vadr], -0.35, 0.35) + flex_bias,
            meta["finger_low"],
            meta["finger_high"],
        )

        # Stage 2c: Pregrasp = symmetric ~3cm finger opening around grasp + approach pullback
        pre_open_delta = np.zeros_like(grasp_fingers)
        for j_idx, jname in enumerate(APEX_FINGER_JOINTS):
            if jname in ("right_thumb_j1", "right_thumb_j3") or jname.endswith(("_j1", "_j2")):
                pre_open_delta[j_idx] = -0.35
        pre_fingers = np.clip(grasp_fingers + pre_open_delta, meta["finger_low"], meta["finger_high"])
        q_g = grasp_pose[3:]
        R_palm = Rotation.from_quat([q_g[1], q_g[2], q_g[3], q_g[0]]).as_matrix()
        pre_pose = grasp_pose.copy()
        pre_pose[:3] += 0.040 * (-R_palm[:, 0]) + np.array([0.0, 0.0, 0.020], dtype=np.float32)

        refined.append(
            {
                "pregrasp_pose": pre_pose.astype(np.float32),
                "pregrasp_fingers": pre_fingers.astype(np.float32),
                "grasp_pose": grasp_pose.astype(np.float32),
                "grasp_fingers": grasp_fingers.astype(np.float32),
                "squeeze_fingers": squeeze_fingers.astype(np.float32),
            }
        )
    return refined


def _wrist_pose_to_joints(
    pose_w: np.ndarray,
    wrist_origin: np.ndarray,
    R_base: np.ndarray,
) -> np.ndarray:
    """Convert palm world pose [x,y,z, qw,qx,qy,qz] to (tx,ty,tz, rx,ry,rz)."""
    trans = pose_w[:3] - wrist_origin
    q = pose_w[3:]
    # scipy uses xyzw
    R_target = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    euler = Rotation.from_matrix(R_target @ R_base.T).as_euler("XYZ", degrees=False)
    return np.concatenate([trans, euler]).astype(np.float32)


def filter_physical_playback(
    obj_name: str,
    obj_kwargs: dict,
    candidates: list[dict[str, np.ndarray]],
    *,
    lift_delta_z: float = 0.15,
    min_success_lift: float = 0.08,
) -> dict[str, np.ndarray]:
    """Dexonomy eval_data: run dynamic MuJoCo trajectory (with gravity) and keep robust grasps."""
    if not candidates:
        return {}

    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.iterations = 100
    spec.option.ls_iterations = 50

    tbl_spec = get_table_spec()
    spec.worldbody.add_frame().attach_body(tbl_spec.worldbody, "tbl_", "")

    hand_spec = get_apex_hand_spec(
        tactiles=True,
        wrist_dof=True,
        wrist_origin=TOPDOWN_WRIST_ORIGIN,
        palm_quat=TOPDOWN_PALM_QUAT,
    )
    spec.worldbody.add_frame().attach_body(hand_spec.worldbody, "hand_", "")

    obj_cfg = get_object_cfg(obj_name, **obj_kwargs)
    obj_spec = obj_cfg.spec_fn()
    for b in obj_spec.worldbody.bodies:
        b.pos = [0.0, 0.0, 0.0]
        b.quat = [1.0, 0.0, 0.0, 0.0]
    obj_frame = spec.worldbody.add_frame(pos=list(obj_cfg.init_state.pos), quat=list(obj_cfg.init_state.rot))
    obj_frame.attach_body(obj_spec.worldbody.bodies[0], "obj_", "")

    model = spec.compile()
    data = mujoco.MjData(model)

    # Match BuiltinPositionActuatorCfg from apex_hand.py
    wrist_ids = [model.joint(f"hand_{j}").id for j in WRIST_JOINTS]
    finger_ids = [model.joint(f"hand_{j}").id for j in APEX_FINGER_JOINTS]
    wrist_qadr = [model.jnt_qposadr[j] for j in wrist_ids]
    finger_qadr = [model.jnt_qposadr[j] for j in finger_ids]
    obj_jid = next(j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    obj_qadr = model.jnt_qposadr[obj_jid]

    R_base = Rotation.from_quat(
        [TOPDOWN_PALM_QUAT[1], TOPDOWN_PALM_QUAT[2], TOPDOWN_PALM_QUAT[3], TOPDOWN_PALM_QUAT[0]]
    ).as_matrix()
    wrist_origin = np.array(TOPDOWN_WRIST_ORIGIN, dtype=np.float32)

    # Build actuator gain lookup for wrist PD
    # Note: XML already has finger actuators; for wrist we apply exact PD torque in step loop
    wrist_kp = np.array([5000.0, 5000.0, 5000.0, 400.0, 400.0, 400.0], dtype=np.float32)
    wrist_kd = np.array([120.0, 120.0, 120.0, 20.0, 20.0, 20.0], dtype=np.float32)
    wrist_eff = np.array([200.0, 200.0, 200.0, 50.0, 50.0, 50.0], dtype=np.float32)
    wrist_vadr = [model.jnt_dofadr[j] for j in wrist_ids]

    # Map finger joint -> actuator ctrl index
    finger_act_ids = []
    for jid in finger_ids:
        a = np.where(model.actuator_trnid[:, 0] == jid)[0][0]
        finger_act_ids.append(int(a))

    kept = {
        "pregrasp_wrist": [],
        "grasp_wrist": [],
        "pregrasp_fingers": [],
        "grasp_fingers": [],
        "squeeze_fingers": [],
        "approach_offset_z": [],
        "lift_height_m": [],
    }

    def smooth(x: float) -> float:
        x = max(0.0, min(1.0, x))
        return x * x * (3.0 - 2.0 * x)

    # Test each candidate with nominal + small XY perturbation (5mm) to ensure physical robustness
    offsets = [(0.0, 0.0), (0.005, 0.0), (-0.005, 0.0)]
    for cand in candidates:
        pre_w = _wrist_pose_to_joints(cand["pregrasp_pose"], wrist_origin, R_base)
        grp_w = _wrist_pose_to_joints(cand["grasp_pose"], wrist_origin, R_base)
        pre_w[2] = max(pre_w[2], grp_w[2] + 0.015)
        app_w = pre_w.copy()
        app_w[2] += 0.08  # hover 8cm above pregrasp
        lift_w = grp_w.copy()
        lift_w[2] += lift_delta_z

        all_ok = True
        lifts = []
        for dx, dy in offsets:
            mujoco.mj_resetData(model, data)
            data.qpos[obj_qadr : obj_qadr + 3] = np.array(obj_cfg.init_state.pos) + np.array([dx, dy, 0.0])
            data.qpos[obj_qadr + 3 : obj_qadr + 7] = obj_cfg.init_state.rot
            data.qpos[wrist_qadr] = app_w
            data.qpos[finger_qadr] = cand["pregrasp_fingers"]
            _sync_passive_qpos(model, data)
            mujoco.mj_forward(model, data)
            z0 = float(data.qpos[obj_qadr + 2])

            # 5.5s simulation @ 50Hz control (275 steps * 10 substeps = 2750 physics steps)
            for step in range(275):
                t = step * 0.02
                if t < 0.7:
                    a = smooth(t / 0.7)
                    w_tgt = app_w + a * (pre_w - app_w)
                    f_tgt = cand["pregrasp_fingers"]
                elif t < 1.3:
                    a = smooth((t - 0.7) / 0.6)
                    w_tgt = pre_w + a * (grp_w - pre_w)
                    f_tgt = cand["pregrasp_fingers"]
                elif t < 2.1:
                    a = smooth((t - 1.3) / 0.8)
                    w_tgt = grp_w
                    f_tgt = cand["pregrasp_fingers"] + a * (cand["grasp_fingers"] - cand["pregrasp_fingers"])
                elif t < 2.6:
                    a = smooth((t - 2.1) / 0.5)
                    w_tgt = grp_w
                    f_tgt = cand["grasp_fingers"] + a * (cand["squeeze_fingers"] - cand["grasp_fingers"])
                else:
                    a = smooth((t - 2.6) / 1.8)
                    w_tgt = grp_w + a * (lift_w - grp_w)
                    f_tgt = cand["squeeze_fingers"]

                data.ctrl[finger_act_ids] = f_tgt
                for _ in range(10):
                    q_w = data.qpos[wrist_qadr]
                    qd_w = data.qvel[wrist_vadr]
                    tau_w = np.clip(wrist_kp * (w_tgt - q_w) - wrist_kd * qd_w, -wrist_eff, wrist_eff)
                    data.qfrc_applied[wrist_vadr] = tau_w
                    mujoco.mj_step(model, data)

            lift_z = float(data.qpos[obj_qadr + 2]) - z0
            lifts.append(lift_z)
            if lift_z < min_success_lift:
                all_ok = False
                break

        if all_ok:
            kept["pregrasp_wrist"].append(pre_w)
            kept["grasp_wrist"].append(grp_w)
            kept["pregrasp_fingers"].append(cand["pregrasp_fingers"])
            kept["grasp_fingers"].append(cand["grasp_fingers"])
            kept["squeeze_fingers"].append(cand["squeeze_fingers"])
            kept["approach_offset_z"].append(0.08)
            kept["lift_height_m"].append(float(np.mean(lifts)))

    if not kept["grasp_wrist"]:
        return {}
    return {k: np.stack(v, axis=0).astype(np.float32) for k, v in kept.items()}


def synthesize_object_grasps(
    object_name: str,
    output_path: Path,
    *,
    scale: float = 0.10,
    pose_index: int = 0,
    mass: float = 0.12,
    device: str = "cuda:0",
    n_keep_per_tmpl: int = 24,
) -> dict[str, np.ndarray]:
    """Run full Dexonomy synthesis + physical playback filter and save validated grasp cache."""
    obj_kwargs = {} if object_name == "cube" else {"scale": scale, "pose_index": pose_index, "mass": mass}
    mesh_spec = load_object_mesh_spec(object_name, scale=scale, pose_index=pose_index, mass=mass)

    all_candidates: list[dict[str, np.ndarray]] = []
    for tmpl_name in list_apex_templates():
        tmpl = build_apex_template(tmpl_name)
        inits = synthesize_init_candidates(
            mesh_spec, tmpl, device=device, n_keep=n_keep_per_tmpl
        )
        n_init = len(inits["grasp_pose"])
        if n_init == 0:
            print(f"  [{tmpl_name}] 0 valid init candidates")
            continue
        refined = refine_grasp_squeeze_pregrasp(object_name, obj_kwargs, mesh_spec.mass, tmpl, inits)
        print(f"  [{tmpl_name}] init={n_init} -> refined={len(refined)}")
        all_candidates.extend(refined)

    filtered = filter_physical_playback(object_name, obj_kwargs, all_candidates)
    n_succ = len(filtered.get("grasp_wrist", []))
    print(f"[SYNTH] {object_name}: {len(all_candidates)} refined -> {n_succ} passed physical playback")
    if n_succ == 0:
        raise RuntimeError(f"No grasps passed physical playback for {object_name}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: torch.from_numpy(v) for k, v in filtered.items()}, output_path)
    print(f"Saved {n_succ} validated grasps to {output_path}")
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object_name")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=0.10)
    parser.add_argument("--pose-index", type=int, default=0)
    parser.add_argument("--mass", type=float, default=0.12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-keep", type=int, default=12)
    args = parser.parse_args()
    synthesize_object_grasps(
        args.object_name,
        args.output,
        scale=args.scale,
        pose_index=args.pose_index,
        mass=args.mass,
        device=args.device,
        n_keep_per_tmpl=args.n_keep,
    )


if __name__ == "__main__":
    main()
