"""Automated Shadow Hand -> Rysen APEX seed template migration for all 33 Feix grasp types."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
import yaml

from ..grasp.dexx_retarget import ApexDiffFK, _kabsch_align_batch, _rotvec_to_mat_torch
from ..robot.apex_model import (
    ACTIVE_FINGER_JOINTS,
    ACTIVE_JOINT_LOWER,
    ACTIVE_JOINT_UPPER,
    ALL_HAND_JOINTS,
    REPO_ROOT,
    active_to_all_21_qpos,
    all_21_to_active_16_qpos,
    load_native_apex_spec,
)
from ..schemas import GraspTaxonomyEntry
from .grasp_taxonomy import (
    DEXONOMY33_TAXONOMY_PATH,
    _SKELETON_BODY_PAIRS,
    _build_pad_collision_meshes,
    _project_contact_onto_pad,
)

SHADOW_ASSET_DIR = REPO_ROOT / "third_party" / "Dexonomy" / "assets" / "hand" / "shadow"
SHADOW_XML_PATH = SHADOW_ASSET_DIR / "right.xml"
SHADOW_RAW_ANNO_DIR = SHADOW_ASSET_DIR / "raw_anno"
SHADOW_KEYPOINT_YAML = SHADOW_ASSET_DIR / "keypoint.yaml"
SHADOW_BODY_GROUP_YAML = SHADOW_ASSET_DIR / "body_group.yaml"

# Shadow body -> APEX tactile pad body mapping.
SHADOW_TO_APEX_PAD: dict[str, str] = {
    "rh_palm": "right_palm_tactile",
    "rh_lfmetacarpal": "right_palm_tactile",
    "rh_thproximal": "right_thumb_tactile0",
    "rh_thmiddle": "right_thumb_tactile1",
    "rh_thdistal": "right_thumb_tactile2",
    "rh_ffproximal": "right_index_tactile0",
    "rh_ffmiddle": "right_index_tactile1",
    "rh_ffdistal": "right_index_tactile2",
    "rh_mfproximal": "right_middle_tactile0",
    "rh_mfmiddle": "right_middle_tactile1",
    "rh_mfdistal": "right_middle_tactile2",
    "rh_rfproximal": "right_ring_tactile0",
    "rh_rfmiddle": "right_ring_tactile1",
    "rh_rfdistal": "right_ring_tactile2",
    "rh_lfproximal": "right_pinky_tactile0",
    "rh_lfmiddle": "right_pinky_tactile1",
    "rh_lfdistal": "right_pinky_tactile2",
}

APEX_PAD_TO_REGION: dict[str, str] = {
    "right_palm_tactile": "palm",
    "right_thumb_tactile0": "thumb",
    "right_thumb_tactile1": "thumb",
    "right_thumb_tactile2": "thumb",
    "right_index_tactile0": "index",
    "right_index_tactile1": "index",
    "right_index_tactile2": "index",
    "right_middle_tactile0": "middle",
    "right_middle_tactile1": "middle",
    "right_middle_tactile2": "middle",
    "right_ring_tactile0": "ring",
    "right_ring_tactile1": "ring",
    "right_ring_tactile2": "ring",
    "right_pinky_tactile0": "pinky",
    "right_pinky_tactile1": "pinky",
    "right_pinky_tactile2": "pinky",
}

REGION_TO_PAD_GROUP: dict[str, list[str]] = {
    "palm": ["right_palm_tactile"],
    "thumb": ["right_thumb_tactile0", "right_thumb_tactile1", "right_thumb_tactile2"],
    "index": ["right_index_tactile0", "right_index_tactile1", "right_index_tactile2"],
    "middle": ["right_middle_tactile0", "right_middle_tactile1", "right_middle_tactile2"],
    "ring": ["right_ring_tactile0", "right_ring_tactile1", "right_ring_tactile2"],
    "pinky": ["right_pinky_tactile0", "right_pinky_tactile1", "right_pinky_tactile2"],
}

_FEIX_FAMILY_BY_ID: dict[int, str] = {
    1: "power", 2: "power", 3: "power", 4: "power", 5: "power",
    6: "precision", 7: "precision", 8: "precision", 9: "pinch", 10: "power",
    11: "power", 12: "precision", 13: "precision", 14: "tripod", 15: "hook",
    16: "lateral", 17: "power", 18: "power", 19: "power", 20: "tripod",
    21: "tripod", 22: "precision", 23: "lateral", 24: "pinch", 25: "lateral",
    26: "power", 27: "precision", 28: "power", 29: "power", 30: "power",
    31: "power", 32: "power", 33: "pinch",
}

_SHADOW_MCP_BODIES: tuple[str, ...] = (
    "rh_thproximal",
    "rh_ffknuckle",
    "rh_mfknuckle",
    "rh_rfknuckle",
    "rh_lfknuckle",
)
_SHADOW_LINK_BODIES: tuple[str, ...] = (
    "rh_thmiddle",
    "rh_thdistal",
    "rh_ffmiddle",
    "rh_ffdistal",
    "rh_mfmiddle",
    "rh_mfdistal",
    "rh_rfmiddle",
    "rh_rfdistal",
    "rh_lfmiddle",
    "rh_lfdistal",
)
_SHADOW_TIP_SPECS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("rh_thdistal", (0.0, 0.0, 0.0275)),
    ("rh_ffdistal", (0.0, 0.0, 0.0260)),
    ("rh_mfdistal", (0.0, 0.0, 0.0260)),
    ("rh_rfdistal", (0.0, 0.0, 0.0260)),
    ("rh_lfdistal", (0.0, 0.0, 0.0260)),
)


def _compile_shadow_kinematic_model(xml_path: Path = SHADOW_XML_PATH) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile Shadow Hand XML for pure kinematics without requiring external mesh files."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for asset in root.findall("asset"):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
    for body in root.iter("body"):
        for geom in list(body.findall("geom")):
            is_mesh = geom.attrib.get("type") == "mesh" or "mesh" in geom.attrib or geom.attrib.get("class") == "plastic_visual"
            if is_mesh:
                body.remove(geom)
    xml_str = ET.tostring(root, encoding="unicode")
    m = mujoco.MjModel.from_xml_string(xml_str)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _load_shadow_keypoints(path: Path = SHADOW_KEYPOINT_YAML) -> dict[str, list[list[float]]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    resolved: dict[str, list[list[float]]] = {}
    for k, v in data.items():
        if isinstance(v, str):
            resolved[k] = data[v]
        else:
            resolved[k] = v
    return resolved


def _parse_shadow_contacts(
    anno_data: dict[str, Any],
    hand_kp: dict[str, list[list[float]]],
    m_sh: mujoco.MjModel,
    d_sh: mujoco.MjData,
    body_id_sh: dict[str, int],
) -> tuple[list[str], np.ndarray]:
    """Extract (shadow_bodies, world_cpn (M, 6)) matching Dexonomy convert_template.py."""
    raw_contacts = anno_data.get("contact") or {}
    contact_lst: list[tuple[str, Any]] = []
    for b_name, c_anno in raw_contacts.items():
        if isinstance(c_anno, list):
            if len(c_anno) == 6 and any(isinstance(c, float) for c in c_anno):
                contact_lst.append((b_name, c_anno))
            else:
                for c in c_anno:
                    contact_lst.append((b_name, c))
        else:
            contact_lst.append((b_name, c_anno))

    shadow_bodies: list[str] = []
    cpn_w: list[np.ndarray] = []
    for b_name, c_anno in contact_lst:
        bid = body_id_sh[b_name]
        b_mat = d_sh.xmat[bid].reshape(3, 3)
        b_pos = d_sh.xpos[bid]
        if isinstance(c_anno, list):
            h_cpn_w = np.asarray(c_anno, dtype=np.float64)
        else:
            h_cpn_b = np.asarray(hand_kp[b_name][int(c_anno)], dtype=np.float64)
            pos_w = b_mat @ h_cpn_b[:3] + b_pos
            nrm_w = b_mat @ h_cpn_b[3:6]
            nrm_w /= max(float(np.linalg.norm(nrm_w)), 1e-8)
            h_cpn_w = np.concatenate([pos_w, nrm_w], axis=0)
        shadow_bodies.append(b_name)
        cpn_w.append(h_cpn_w)

    if not cpn_w:
        return [], np.zeros((0, 6), dtype=np.float64)
    return shadow_bodies, np.stack(cpn_w, axis=0)


def _relax_self_collision(
    m_apex: mujoco.MjModel,
    d_apex: mujoco.MjData,
    joint_idx_by_name: dict[str, int],
    act_idx_by_name: dict[str, int],
    q16_init: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Check APEX self-collision and run short zero-gravity MuJoCo relaxation if needed."""
    def _set_q21(q21: np.ndarray) -> None:
        mujoco.mj_resetData(m_apex, d_apex)
        for idx, jname in enumerate(ALL_HAND_JOINTS):
            d_apex.qpos[m_apex.jnt_qposadr[joint_idx_by_name[jname]]] = float(q21[idx])
        mujoco.mj_forward(m_apex, d_apex)

    def _min_penetration() -> float:
        min_pen = 0.0
        for ci in range(d_apex.ncon):
            c = d_apex.contact[ci]
            g1 = m_apex.geom(c.geom1).name
            g2 = m_apex.geom(c.geom2).name
            if "_point_" in g1 or "_point_" in g2:
                continue
            min_pen = min(min_pen, float(c.dist))
        return min_pen

    q16 = np.clip(q16_init.astype(np.float32), ACTIVE_JOINT_LOWER, ACTIVE_JOINT_UPPER)
    q21 = active_to_all_21_qpos(q16)
    _set_q21(q21)
    min_pen = _min_penetration()
    if min_pen >= -0.002:
        return q16, q21, min_pen

    # Relax self-collisions via compliant actuator hold.
    for idx, jname in enumerate(ACTIVE_FINGER_JOINTS):
        d_apex.ctrl[act_idx_by_name[f"act_{jname}"]] = float(q16[idx])
    for step_i in range(80):
        mujoco.mj_step(m_apex, d_apex)
        if (step_i + 1) % 5 == 0:
            d_apex.qvel[:] = 0.0
        if (step_i + 1) % 10 == 0:
            for idx, jname in enumerate(ACTIVE_FINGER_JOINTS):
                d_apex.ctrl[act_idx_by_name[f"act_{jname}"]] = float(
                    d_apex.qpos[m_apex.jnt_qposadr[joint_idx_by_name[jname]]]
                )
    mujoco.mj_forward(m_apex, d_apex)
    q21_rel = np.array(
        [d_apex.qpos[m_apex.jnt_qposadr[joint_idx_by_name[jname]]] for jname in ALL_HAND_JOINTS],
        dtype=np.float32,
    )
    q16_rel = np.clip(all_21_to_active_16_qpos(q21_rel), ACTIVE_JOINT_LOWER, ACTIVE_JOINT_UPPER)
    q21_rel = active_to_all_21_qpos(q16_rel)
    _set_q21(q21_rel)
    return q16_rel, q21_rel, _min_penetration()


def _compute_min_normal_dot(cpn_palm: list[list[float]]) -> float:
    """Compute minimum pairwise normal dot product across contact normals."""
    if len(cpn_palm) < 2:
        return 1.0
    nrms = np.asarray([c[3:6] for c in cpn_palm], dtype=np.float64)
    nrms /= np.maximum(np.linalg.norm(nrms, axis=-1, keepdims=True), 1e-8)
    dots = nrms @ nrms.T
    iu = np.triu_indices(len(cpn_palm), k=1)
    return float(dots[iu].min())


def _compute_min_contact_dist_mm(cpn_palm: list[list[float]]) -> float:
    """Compute minimum pairwise contact distance in millimeters."""
    if len(cpn_palm) < 2:
        return 0.0
    pts = np.asarray([c[:3] for c in cpn_palm], dtype=np.float64)
    diffs = pts[:, None, :] - pts[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    iu = np.triu_indices(len(cpn_palm), k=1)
    return float(dists[iu].min() * 1000.0)


_NATIVE_APEX_OVERRIDES: dict[str, dict[str, Any]] = {
    "16_Lateral": {
        "joints": {
            "right_thumb_j0": 0.78,
            "right_thumb_j1": 0.42,
            "right_thumb_j2": 0.45,
            "right_thumb_j3": 0.55,
            "right_index_j0": 0.15,
            "right_index_j1": 0.65,
            "right_index_j2": 0.85,
            "right_middle_j0": 0.00,
            "right_middle_j1": 1.05,
            "right_middle_j2": 1.15,
            "right_ring_j0": -0.05,
            "right_ring_j1": 1.05,
            "right_ring_j2": 1.15,
            "right_pinky_j0": -0.10,
            "right_pinky_j1": 1.05,
            "right_pinky_j2": 1.15,
        },
        "pad_pair": ("right_thumb_tactile2", "right_index_tactile2"),
        "fallback_pad": "right_index_tactile1",
        "description": "Native APEX-calibrated lateral key pinch (thumb distal pad opposing radial-palmar index distal pad).",
    }
}


def _pad_surface_samples_in_palm(
    pad_mesh: Any,
    d_apex: mujoco.MjData,
    bid: int,
    palm_pos_a: np.ndarray,
    palm_rot_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample pad collision surface points and outward normals in right_palm_link frame."""
    import trimesh

    pts_s, fids = trimesh.sample.sample_surface(pad_mesh, 1024, seed=0)
    pts_l = np.concatenate([pts_s, np.asarray(pad_mesh.vertices)], axis=0)
    nrms_l = np.concatenate(
        [pad_mesh.face_normals[fids], np.asarray(pad_mesh.vertex_normals)], axis=0
    )
    b_pos = d_apex.xpos[bid]
    b_rot = d_apex.xmat[bid].reshape(3, 3)
    pts_w = b_pos[None, :] + pts_l @ b_rot.T
    nrms_w = nrms_l @ b_rot.T
    pts_h = (pts_w - palm_pos_a[None, :]) @ palm_rot_a
    nrms_h = nrms_w @ palm_rot_a
    nrms_h /= np.maximum(np.linalg.norm(nrms_h, axis=-1, keepdims=True), 1e-8)
    return pts_h.astype(np.float64), nrms_h.astype(np.float64)


def _find_opposing_pad_contacts(
    pad_meshes: dict[str, Any],
    d_apex: mujoco.MjData,
    body_idx_apex: dict[str, int],
    palm_pos_a: np.ndarray,
    palm_rot_a: np.ndarray,
    pad_a: str,
    pad_b: str,
    fallback_pad: str | None = None,
) -> tuple[list[str], list[list[float]], float]:
    """Select an opposing facing surface contact pair across two tactile pads in palm frame."""
    pts_a, nrms_a = _pad_surface_samples_in_palm(
        pad_meshes[pad_a], d_apex, body_idx_apex[pad_a], palm_pos_a, palm_rot_a
    )

    best_score = float("inf")
    best_pair: tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    candidate_b = [pad_b] + ([fallback_pad] if fallback_pad and fallback_pad != pad_b else [])

    for b_name in candidate_b:
        pts_b, nrms_b = _pad_surface_samples_in_palm(
            pad_meshes[b_name], d_apex, body_idx_apex[b_name], palm_pos_a, palm_rot_a
        )
        delta = pts_b[None, :, :] - pts_a[:, None, :]
        dists = np.linalg.norm(delta, axis=-1)
        dir_ab = delta / np.maximum(dists[..., None], 1e-8)
        dots = nrms_a @ nrms_b.T
        facing_a = np.einsum("ijk,ik->ij", dir_ab, nrms_a) > 0.35
        facing_b = np.einsum("ijk,jk->ij", -dir_ab, nrms_b) > 0.35

        mask = (dots <= -0.70) & facing_a & facing_b & (dists >= 0.008) & (dists <= 0.030)
        if not np.any(mask):
            mask = (dots <= -0.60) & facing_a & facing_b & (dists >= 0.006) & (dists <= 0.040)
        if not np.any(mask):
            mask = (dots <= -0.50) & (dists >= 0.006) & (dists <= 0.045)
        if not np.any(mask):
            continue

        score_mat = np.where(
            mask,
            np.abs(dists - 0.018) + 0.02 * (1.0 + dots),
            np.inf,
        )
        flat_idx = int(np.argmin(score_mat))
        min_sc = float(score_mat.reshape(-1)[flat_idx])
        if min_sc < best_score:
            best_score = min_sc
            ia, ib = np.unravel_index(flat_idx, score_mat.shape)
            best_pair = (b_name, pts_a[ia], nrms_a[ia], pts_b[ib], nrms_b[ib])
            if b_name == pad_b and dots[ia, ib] <= -0.70 and 0.008 <= dists[ia, ib] <= 0.030:
                break

    if best_pair is not None:
        b_name, pa, na, pb, nb = best_pair
        cpn = [
            [float(x) for x in pa] + [float(x) for x in na],
            [float(x) for x in pb] + [float(x) for x in nb],
        ]
        return [pad_a, b_name], cpn, 0.0

    # Fallback: project along centroid-to-centroid direction on each pad.
    bid_a, bid_b = body_idx_apex[pad_a], body_idx_apex[pad_b]
    pa_w, na_w_dir = d_apex.xpos[bid_a], d_apex.xpos[bid_b] - d_apex.xpos[bid_a]
    pb_w, nb_w_dir = d_apex.xpos[bid_b], -na_w_dir
    ra = d_apex.xmat[bid_a].reshape(3, 3)
    rb = d_apex.xmat[bid_b].reshape(3, 3)
    sa_l, nsa_l, err_a = _project_contact_onto_pad(pad_meshes[pad_a], np.zeros(3), ra.T @ na_w_dir)
    sb_l, nsb_l, err_b = _project_contact_onto_pad(pad_meshes[pad_b], np.zeros(3), rb.T @ nb_w_dir)
    pa_h = palm_rot_a.T @ (pa_w + ra @ sa_l - palm_pos_a)
    na_h = palm_rot_a.T @ (ra @ nsa_l)
    na_h /= max(float(np.linalg.norm(na_h)), 1e-8)
    pb_h = palm_rot_a.T @ (pb_w + rb @ sb_l - palm_pos_a)
    nb_h = palm_rot_a.T @ (rb @ nsb_l)
    nb_h /= max(float(np.linalg.norm(nb_h)), 1e-8)
    return (
        [pad_a, pad_b],
        [
            [float(x) for x in pa_h] + [float(x) for x in na_h],
            [float(x) for x in pb_h] + [float(x) for x in nb_h],
        ],
        float(max(err_a, err_b)),
    )


def _build_required_groups(regions_seen: list[str]) -> list[list[str]]:
    """Build physically grounded opposing contact-group requirements for APEX."""
    finger_regions = [r for r in ("index", "middle", "ring", "pinky") if r in regions_seen]
    if "thumb" in regions_seen and finger_regions:
        opp_group: list[str] = []
        for r in finger_regions:
            opp_group.extend(REGION_TO_PAD_GROUP[r])
        return [REGION_TO_PAD_GROUP["thumb"], opp_group]
    if len(finger_regions) >= 2:
        rest_group: list[str] = []
        for r in finger_regions[1:]:
            rest_group.extend(REGION_TO_PAD_GROUP[r])
        return [REGION_TO_PAD_GROUP[finger_regions[0]], rest_group]
    return [REGION_TO_PAD_GROUP[r] for r in regions_seen]


def migrate_shadow_templates_to_apex(
    output_json: Path = DEXONOMY33_TAXONOMY_PATH,
    *,
    device: str = "cuda:0",
    opt_steps: int = 250,
    lr: float = 0.04,
) -> dict[str, Any]:
    """Migrate all 33 numbered Feix Shadow Hand templates to native Rysen APEX templates."""
    m_sh, d_sh = _compile_shadow_kinematic_model()
    body_id_sh = {m_sh.body(i).name: i for i in range(m_sh.nbody)}
    hand_kp = _load_shadow_keypoints()

    spec_apex = load_native_apex_spec(with_tactile=True, add_freejoint=False, reset_options_for_scene=False)
    m_apex = spec_apex.compile()
    d_apex = mujoco.MjData(m_apex)
    pad_meshes = _build_pad_collision_meshes(spec_apex, m_apex)
    joint_idx_apex = {m_apex.joint(i).name: i for i in range(m_apex.njnt)}
    body_idx_apex = {m_apex.body(i).name: i for i in range(m_apex.nbody)}
    act_idx_apex = {m_apex.actuator(i).name: i for i in range(m_apex.nu)}
    palm_id_apex = body_idx_apex["right_palm_link"]

    fk = ApexDiffFK(device=device)
    dev = fk.device
    q16_low = torch.tensor(ACTIVE_JOINT_LOWER, device=dev, dtype=torch.float32)
    q16_high = torch.tensor(ACTIVE_JOINT_UPPER, device=dev, dtype=torch.float32)

    raw_files = sorted(
        p for p in SHADOW_RAW_ANNO_DIR.glob("*.yaml")
        if re.match(r"^\d+_", p.stem)
    )
    raw_files.sort(key=lambda p: int(p.stem.split("_")[0]))

    entries: list[GraspTaxonomyEntry] = []
    report_rows: list[dict[str, Any]] = []

    for yaml_path in raw_files:
        grasp_type = yaml_path.stem
        feix_id = int(grasp_type.split("_")[0])
        family = _FEIX_FAMILY_BY_ID.get(feix_id, "power")
        override = _NATIVE_APEX_OVERRIDES.get(grasp_type)

        if override is not None:
            jmap = override["joints"]
            q16_opt = np.array([jmap[name] for name in ACTIVE_FINGER_JOINTS], dtype=np.float32)
            tip_err_mm = 0.0
            link_err_mm = 0.0
            mcp_err_mm = 0.0
            description = override["description"]
        else:
            anno_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            qpos_sh = np.asarray(anno_data["qpos"], dtype=np.float64)

            mujoco.mj_resetData(m_sh, d_sh)
            d_sh.qpos[: len(qpos_sh)] = qpos_sh
            mujoco.mj_forward(m_sh, d_sh)

            sh_mcps = np.stack([d_sh.xpos[body_id_sh[b]] for b in _SHADOW_MCP_BODIES], axis=0).astype(np.float32)
            sh_links = np.stack([d_sh.xpos[body_id_sh[b]] for b in _SHADOW_LINK_BODIES], axis=0).astype(np.float32)
            sh_tips = np.stack(
                [
                    d_sh.xpos[body_id_sh[b]] + d_sh.xmat[body_id_sh[b]].reshape(3, 3) @ np.asarray(off, dtype=np.float64)
                    for b, off in _SHADOW_TIP_SPECS
                ],
                axis=0,
            ).astype(np.float32)

            sh_cbodies, sh_cpn_w = _parse_shadow_contacts(anno_data, hand_kp, m_sh, d_sh, body_id_sh)

            # Initialize APEX wrist pose via Kabsch SVD on 5 MCPs.
            init_pos_np, init_rv_np = _kabsch_align_batch(fk.mcp_open_palm, sh_mcps[None, None, :, :])
            wrist_pos = torch.tensor(init_pos_np[0, 0], device=dev, dtype=torch.float32, requires_grad=True)
            wrist_rv = torch.tensor(init_rv_np[0, 0], device=dev, dtype=torch.float32, requires_grad=True)
            q_init = torch.full((16,), -0.5, device=dev, dtype=torch.float32)
            q_init[0] = 0.3
            q_logits = q_init.clone().detach().requires_grad_(True)

            tgt_mcps = torch.tensor(sh_mcps, device=dev, dtype=torch.float32)
            tgt_links = torch.tensor(sh_links, device=dev, dtype=torch.float32)
            tgt_tips = torch.tensor(sh_tips, device=dev, dtype=torch.float32)

            optimizer = torch.optim.Adam([wrist_pos, wrist_rv, q_logits], lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt_steps, eta_min=lr * 0.1)
            for _ in range(opt_steps):
                optimizer.zero_grad()
                q16 = q16_low + torch.sigmoid(q_logits) * (q16_high - q16_low)
                pred = fk.forward_world(wrist_pos, wrist_rv, q16)
                loss_mcp = ((pred["mcps"] - tgt_mcps) ** 2).mean()
                loss_link = ((pred["links"] - tgt_links) ** 2).mean()
                loss_tip = ((pred["tips"] - tgt_tips) ** 2).mean()
                loss_reg = (q16 ** 2).mean()
                loss = 1.0 * loss_mcp + 2.0 * loss_link + 5.0 * loss_tip + 0.01 * loss_reg
                loss.backward()
                optimizer.step()
                scheduler.step()

            with torch.no_grad():
                q16_opt = (q16_low + torch.sigmoid(q_logits) * (q16_high - q16_low)).cpu().numpy()
                pred_fin = fk.forward_world(wrist_pos, wrist_rv, torch.tensor(q16_opt, device=dev))
                tip_err_mm = float(torch.norm(pred_fin["tips"] - tgt_tips, dim=-1).mean().item() * 1000.0)
                link_err_mm = float(torch.norm(pred_fin["links"] - tgt_links, dim=-1).mean().item() * 1000.0)
                mcp_err_mm = float(torch.norm(pred_fin["mcps"] - tgt_mcps, dim=-1).mean().item() * 1000.0)
                R_w2apex = _rotvec_to_mat_torch(wrist_rv).cpu().numpy().astype(np.float64)
                t_w2apex = wrist_pos.cpu().numpy().astype(np.float64)
            description = f"Migrated from Dexonomy Shadow template {grasp_type} onto native Rysen APEX."

        q16_fin, q21_fin, min_pen = _relax_self_collision(
            m_apex, d_apex, joint_idx_apex, act_idx_apex, q16_opt
        )
        self_collision_free = min_pen >= -0.002

        # Pose APEX with relaxed q21_fin (palm at origin) and compute tactile pad contacts.
        mujoco.mj_resetData(m_apex, d_apex)
        for idx, jname in enumerate(ALL_HAND_JOINTS):
            d_apex.qpos[m_apex.jnt_qposadr[joint_idx_apex[jname]]] = float(q21_fin[idx])
        mujoco.mj_forward(m_apex, d_apex)
        palm_pos_a = d_apex.xpos[palm_id_apex].copy()
        palm_rot_a = d_apex.xmat[palm_id_apex].reshape(3, 3).copy()

        cpn_palm: list[list[float]] = []
        contact_bodies: list[str] = []
        max_surf_err = 0.0
        regions_seen: list[str] = []

        if override is not None:
            pad_a, pad_b = override["pad_pair"]
            contact_bodies, cpn_palm, max_surf_err = _find_opposing_pad_contacts(
                pad_meshes,
                d_apex,
                body_idx_apex,
                palm_pos_a,
                palm_rot_a,
                pad_a,
                pad_b,
                fallback_pad=override.get("fallback_pad"),
            )
            for apex_pad in contact_bodies:
                reg_name = APEX_PAD_TO_REGION[apex_pad]
                if reg_name not in regions_seen:
                    regions_seen.append(reg_name)
        else:
            for sh_b, sh_cpn in zip(sh_cbodies, sh_cpn_w):
                apex_pad = SHADOW_TO_APEX_PAD.get(sh_b)
                if apex_pad is None or apex_pad not in pad_meshes:
                    continue
                # Transform Shadow world-frame contact -> APEX palm-local frame.
                p_palm = R_w2apex.T @ (sh_cpn[:3] - t_w2apex)
                n_palm = R_w2apex.T @ sh_cpn[3:6]
                n_palm /= max(float(np.linalg.norm(n_palm)), 1e-8)

                # Transform APEX palm-local -> world -> pad body-local (note: right_palm_link is at origin).
                p_aw = palm_rot_a @ p_palm + palm_pos_a
                n_aw = palm_rot_a @ n_palm
                bid = body_idx_apex[apex_pad]
                b_pos = d_apex.xpos[bid]
                b_rot = d_apex.xmat[bid].reshape(3, 3)
                hint_pos_l = b_rot.T @ (p_aw - b_pos)
                hint_dir_l = b_rot.T @ n_aw

                surf_pos_l, surf_nrm_l, err = _project_contact_onto_pad(
                    pad_meshes[apex_pad], hint_pos_l, hint_dir_l
                )
                max_surf_err = max(max_surf_err, err)

                pos_w = b_pos + b_rot @ surf_pos_l
                nrm_w = b_rot @ surf_nrm_l
                pos_h = palm_rot_a.T @ (pos_w - palm_pos_a)
                nrm_h = palm_rot_a.T @ nrm_w
                nrm_h /= max(float(np.linalg.norm(nrm_h)), 1e-8)

                cpn_palm.append([float(x) for x in pos_h] + [float(x) for x in nrm_h])
                contact_bodies.append(apex_pad)
                reg_name = APEX_PAD_TO_REGION[apex_pad]
                if reg_name not in regions_seen:
                    regions_seen.append(reg_name)

        required_cbody_groups = _build_required_groups(regions_seen)

        skt_palm: list[list[float]] = []
        for b0, b1 in _SKELETON_BODY_PAIRS:
            p0_w = d_apex.xpos[body_idx_apex[b0]]
            p1_w = d_apex.xpos[body_idx_apex[b1]]
            p0_h = palm_rot_a.T @ (p0_w - palm_pos_a)
            p1_h = palm_rot_a.T @ (p1_w - palm_pos_a)
            skt_palm.append([float(x) for x in p0_h] + [float(x) for x in p1_h])

        min_normal_dot = _compute_min_normal_dot(cpn_palm)
        min_contact_dist_mm = _compute_min_contact_dist_mm(cpn_palm)
        is_valid = self_collision_free and max_surf_err <= 0.002 and len(contact_bodies) >= 2
        status = "valid" if is_valid else "invalid"

        entries.append(
            GraspTaxonomyEntry(
                grasp_type=grasp_type,
                template_id=f"apex_dexonomy_{grasp_type}",
                family=family,
                feix_id=feix_id,
                description=description,
                active_joint_names=list(ACTIVE_FINGER_JOINTS),
                finger_qpos=[float(x) for x in q16_fin],
                hand_qpos_21=[float(x) for x in q21_fin],
                contact_bodies=contact_bodies,
                contact_points_palm=cpn_palm,
                required_cbody_groups=required_cbody_groups,
                skeleton_segments_palm=skt_palm,
                surface_contact_error_m=float(max_surf_err),
                self_collision_free=bool(self_collision_free),
                validation_status=status,
            )
        )
        report_rows.append(
            {
                "grasp_type": grasp_type,
                "feix_id": feix_id,
                "family": family,
                "status": status,
                "num_contacts": len(contact_bodies),
                "num_regions": len(regions_seen),
                "min_normal_dot": round(min_normal_dot, 3),
                "min_contact_dist_mm": round(min_contact_dist_mm, 2),
                "tip_err_mm": round(tip_err_mm, 2),
                "link_err_mm": round(link_err_mm, 2),
                "mcp_err_mm": round(mcp_err_mm, 2),
                "min_penetration_m": round(min_pen, 5),
                "surface_contact_error_m": round(max_surf_err, 5),
            }
        )

    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps([e.to_dict() for e in entries], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    valid_rows = [r for r in report_rows if r["status"] == "valid"]
    return {
        "output_json": str(output_json),
        "num_templates": len(entries),
        "num_valid": len(valid_rows),
        "num_invalid": len(entries) - len(valid_rows),
        "mean_tip_err_mm": round(float(np.mean([r["tip_err_mm"] for r in report_rows])), 2) if report_rows else 0.0,
        "all_self_collision_free": all(e.self_collision_free for e in entries),
        "max_surface_contact_error_m": max((e.surface_contact_error_m for e in entries), default=0.0),
        "templates": report_rows,
    }
