"""Sharpa -> Rysen APEX continuous trajectory retargeter for DexX-Force DexYCB & SPIDER retarget_full."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
import tarfile
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import trimesh

from ..dataset.storage import save_reference_npz
from ..robot.apex_model import ACTIVE_FINGER_JOINTS, ACTIVE_JOINT_LOWER, ACTIVE_JOINT_UPPER
from ..schemas import (
    GraspCandidate,
    ObjectRecord,
    PHASE_TO_ID,
    ReferenceTrajectory,
    write_jsonl,
)
from .dexx_retarget import (
    ApexDiffFK,
    DexxRetargetConfig,
    retarget_keypoints_batch,
)


# Exact 21-slot anatomical correspondence: Sharpa body names -> ApexDiffFK keypoint slots.
_SHARPA_21_BODY_SLOTS: tuple[str, ...] = (
    "right_hand_C_MC",
    # Thumb (slots 1..4): MC -> PP -> DP -> fingertip
    "right_thumb_MC",
    "right_thumb_PP",
    "right_thumb_DP",
    "right_thumb_fingertip",
    # Index (slots 5..8): MCP_VL -> MP -> DP -> fingertip
    "right_index_MCP_VL",
    "right_index_MP",
    "right_index_DP",
    "right_index_fingertip",
    # Middle (slots 9..12)
    "right_middle_MCP_VL",
    "right_middle_MP",
    "right_middle_DP",
    "right_middle_fingertip",
    # Ring (slots 13..16)
    "right_ring_MCP_VL",
    "right_ring_MP",
    "right_ring_DP",
    "right_ring_fingertip",
    # Pinky (slots 17..20)
    "right_pinky_MCP_VL",
    "right_pinky_MP",
    "right_pinky_DP",
    "right_pinky_fingertip",
)


def _sharpa_bodies_to_21_keypoints(
    body_names: list[str] | np.ndarray,
    body_pos_w: np.ndarray,
) -> np.ndarray:
    """Map Sharpa world-frame body/site positions (T, B, 3) to (T, 21, 3) keypoint array."""
    name_to_idx = {str(n): i for i, n in enumerate(body_names)}
    indices = []
    for slot in _SHARPA_21_BODY_SLOTS:
        if slot in name_to_idx:
            indices.append(name_to_idx[slot])
        elif slot.endswith("_fingertip"):
            alt = slot.replace("_fingertip", "_tip")
            indices.append(name_to_idx[alt])
        else:
            raise KeyError(slot)
    return np.asarray(body_pos_w[:, indices, :], dtype=np.float32)


def _strip_meshes_from_spider_xml(xml_text: str) -> str:
    """Strip external mesh assets/geoms from SPIDER scene.xml for fast pure-kinematic FK."""
    root = ET.fromstring(xml_text)
    for asset in root.findall("asset"):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
        for tex in list(asset.findall("texture")):
            asset.remove(tex)
        for mat in list(asset.findall("material")):
            asset.remove(mat)

    def _clean_body(el: ET.Element) -> None:
        for geom in list(el.findall("geom")):
            if geom.attrib.get("type") == "mesh" or "mesh" in geom.attrib:
                el.remove(geom)
            else:
                geom.attrib.pop("material", None)
        for child in el.findall("body"):
            _clean_body(child)

    wb = root.find("worldbody")
    if wb is not None:
        for geom in list(wb.findall("geom")):
            wb.remove(geom)
        for body in list(wb.findall("body")):
            if "object" in body.attrib.get("name", ""):
                wb.remove(body)
            else:
                _clean_body(body)

    for contact in list(root.findall("contact")):
        root.remove(contact)
    for actuator in list(root.findall("actuator")):
        root.remove(actuator)
    for equality in list(root.findall("equality")):
        root.remove(equality)
    return ET.tostring(root, encoding="unicode")


def _sharpa_fk_from_scene_xml(
    xml_text: str,
    qpos_hand: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    """Run MuJoCo mj_kinematics on Sharpa 28-DoF qpos (T, 28) -> (body_names, body_pos_w)."""
    clean_xml = _strip_meshes_from_spider_xml(xml_text)
    model = mujoco.MjModel.from_xml_string(clean_xml)
    data = mujoco.MjData(model)

    body_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}"
        for i in range(model.nbody)
    ]
    site_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) or f"site_{i}"
        for i in range(model.nsite)
    ]
    all_names = body_names + site_names
    t_cnt = qpos_hand.shape[0]
    nq_hand = min(qpos_hand.shape[1], model.nq)
    pos_out = np.zeros((t_cnt, model.nbody + model.nsite, 3), dtype=np.float32)
    for t in range(t_cnt):
        data.qpos[:nq_hand] = qpos_hand[t, :nq_hand]
        mujoco.mj_kinematics(model, data)
        pos_out[t, : model.nbody] = data.xpos
        if model.nsite > 0:
            pos_out[t, model.nbody :] = data.site_xpos
    return all_names, pos_out


def _infer_continuous_phases(obj_traj_50hz: np.ndarray) -> np.ndarray:
    """Label continuous trajectory frames with approach/close/lift/hold phases without altering motion."""
    n_steps = len(obj_traj_50hz)
    z = obj_traj_50hz[:, 2]
    dz = z - z[0]
    max_dz = float(dz.max())

    phase_out = np.full(n_steps, PHASE_TO_ID["hold"], dtype=np.int32)
    if max_dz < 0.015:
        # Low-lift or tabletop interaction: split into approach -> close -> hold.
        c0 = max(1, n_steps // 4)
        c1 = max(c0 + 1, (3 * n_steps) // 4)
        phase_out[:c0] = PHASE_TO_ID["approach"]
        phase_out[c0:c1] = PHASE_TO_ID["close"]
        phase_out[c1:] = PHASE_TO_ID["hold"]
        return phase_out

    lift_thresh = min(0.015, 0.25 * max_dz)
    lift_candidates = np.where(dz >= lift_thresh)[0]
    lift_start = int(lift_candidates[0]) if len(lift_candidates) > 0 else max(1, n_steps // 2)
    lift_start = max(2, min(lift_start, n_steps - 6))

    peak_thresh = 0.85 * max_dz
    peak_candidates = np.where(dz[lift_start:] >= peak_thresh)[0]
    lift_peak = lift_start + (int(peak_candidates[0]) if len(peak_candidates) > 0 else max(1, (n_steps - lift_start) // 2))
    lift_peak = max(lift_start + 1, min(lift_peak, n_steps - 5))

    close_start = max(1, lift_start // 2)
    phase_out[:close_start] = PHASE_TO_ID["approach"]
    phase_out[close_start:lift_start] = PHASE_TO_ID["close"]
    phase_out[lift_start:lift_peak] = PHASE_TO_ID["lift"]
    phase_out[lift_peak:] = PHASE_TO_ID["hold"]
    return phase_out


def _resample_continuous_to_hz(
    timestamps_in: np.ndarray,
    wrist_pos: np.ndarray,
    wrist_quat_wxyz: np.ndarray,
    finger_q16: np.ndarray,
    obj_traj: np.ndarray,
    target_hz: float,
    squeeze_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample continuous wrist, finger, and object trajectories to target_hz with SLERP."""
    ts = np.asarray(timestamps_in, dtype=np.float64) - float(timestamps_in[0])
    # Ensure strictly increasing timestamps.
    for i in range(1, len(ts)):
        if ts[i] <= ts[i - 1]:
            ts[i] = ts[i - 1] + 1e-4

    t_end = float(ts[-1])
    n_out = max(10, int(round(t_end * target_hz)) + 1)
    t_out = np.linspace(0.0, t_end, n_out, dtype=np.float64)

    pos_out = np.stack([np.interp(t_out, ts, wrist_pos[:, i]) for i in range(3)], axis=-1).astype(np.float32)
    q16_out = np.stack([np.interp(t_out, ts, finger_q16[:, i]) for i in range(16)], axis=-1).astype(np.float32)
    obj_pos_out = np.stack([np.interp(t_out, ts, obj_traj[:, i]) for i in range(3)], axis=-1).astype(np.float64)

    w_rots = Rotation.from_quat(wrist_quat_wxyz, scalar_first=True)
    w_quat_out = Slerp(ts, w_rots)(np.clip(t_out, ts[0], ts[-1])).as_quat(scalar_first=True).astype(np.float32)

    o_rots = Rotation.from_quat(obj_traj[:, 3:7], scalar_first=True)
    o_quat_out = Slerp(ts, o_rots)(np.clip(t_out, ts[0], ts[-1])).as_quat(scalar_first=True).astype(np.float64)
    obj_out = np.concatenate([obj_pos_out, o_quat_out], axis=-1)

    phase_out = _infer_continuous_phases(obj_out)
    if squeeze_rad > 0.0:
        flex_mask = np.array([not j.endswith("_j0") for j in ACTIVE_FINGER_JOINTS], dtype=bool)
        active_sqz = phase_out >= PHASE_TO_ID["close"]
        q16_out[np.ix_(active_sqz, flex_mask)] = np.clip(
            q16_out[np.ix_(active_sqz, flex_mask)] + squeeze_rad,
            ACTIVE_JOINT_LOWER[flex_mask],
            ACTIVE_JOINT_UPPER[flex_mask],
        )

    return t_out, pos_out, w_quat_out, q16_out, obj_out, phase_out


def _build_dexycb_object_record(
    *,
    object_id: str,
    category: str,
    obj_asset_dir: Path,
    init_pose: list[float],
    mass_kg: float,
    asset_source: str,
    license_str: str,
) -> ObjectRecord:
    """Create coacd.xml + validated ObjectRecord from a DexYCB visual.obj + convex/*.obj dir."""
    visual_obj = obj_asset_dir / "visual.obj"
    if not visual_obj.is_file():
        alt = obj_asset_dir / "object.obj"
        if alt.is_file():
            visual_obj = alt
        else:
            raise FileNotFoundError(f"Missing visual.obj in {obj_asset_dir}")

    convex_dir = obj_asset_dir / "convex"
    hull_files = sorted(convex_dir.glob("*.obj")) if convex_dir.is_dir() else []
    if not hull_files:
        hull_files = [visual_obj]

    coacd_xml = obj_asset_dir / "coacd.xml"
    mesh_lines = [f'    <mesh name="visual" file="{visual_obj.name}"/>']
    geom_lines = ['      <geom type="mesh" mesh="visual" contype="0" conaffinity="0" group="1"/>']
    for idx, hf in enumerate(hull_files):
        rel = hf.relative_to(obj_asset_dir).as_posix()
        mesh_lines.append(f'    <mesh name="col_{idx}" file="{rel}"/>')
        geom_lines.append(f'      <geom type="mesh" mesh="col_{idx}" contype="1" conaffinity="1" group="0"/>')

    xml_str = (
        '<mujoco model="dexycb_object">\n'
        "  <asset>\n"
        + "\n".join(mesh_lines)
        + "\n  </asset>\n"
        "  <worldbody>\n"
        '    <body name="object">\n'
        + "\n".join(geom_lines)
        + "\n    </body>\n"
        "  </worldbody>\n"
        "</mujoco>\n"
    )
    coacd_xml.write_text(xml_str, encoding="utf-8")

    tm = trimesh.load(visual_obj, force="mesh", process=False)
    bounds = np.asarray(tm.bounds, dtype=np.float64)
    extents = np.maximum(bounds[1] - bounds[0], 1e-3)
    vol = float(abs(tm.volume)) if tm.is_volume and abs(tm.volume) > 1e-7 else float(np.prod(extents) * 0.55)
    com = np.asarray(tm.center_mass if tm.is_volume else tm.centroid, dtype=np.float64)
    mass_clamped = float(np.clip(mass_kg, 0.05, 1.50))
    density = float(mass_clamped / max(vol, 1e-7))
    sx, sy, sz = extents.tolist()
    inertia = [
        float(mass_clamped * (sy**2 + sz**2) / 12.0),
        float(mass_clamped * (sx**2 + sz**2) / 12.0),
        float(mass_clamped * (sx**2 + sy**2) / 12.0),
    ]

    return ObjectRecord(
        object_id=object_id,
        category=category,
        asset_source=asset_source,
        license=license_str,
        split="train",
        visual_mesh=str(visual_obj.resolve()),
        collision_xml=str(coacd_xml.resolve()),
        simplified_mesh=str(visual_obj.resolve()),
        info_json="",
        tabletop_pose_json="",
        scale=[1.0, 1.0, 1.0],
        available_scales=[1.0],
        unit_volume=vol,
        unit_obb=[float(sx), float(sy), float(sz)],
        unit_gravity_center=[float(com[0]), float(com[1]), float(com[2])],
        mass_kg=mass_clamped,
        density_kg_m3=density,
        inertia_diag=inertia,
        friction=[0.8, 0.02, 0.002],
        num_convex_hulls=len(hull_files),
        stable_tabletop_poses=[init_pose],
        validation_status="valid_dexycb_hoi",
        failure_reason="",
    )


def _extract_ycb_category(task_name: str) -> str:
    """Extract YCB category from task like dexycb_01_right_003_cracker_box_20200709_142211_00."""
    parts = task_name.split("_")
    if len(parts) >= 7:
        return "_".join(parts[3:-3])
    return "ycb_object"


def _save_retargeted_batch(
    fk: ApexDiffFK,
    pending_items: list[dict[str, Any]],
    *,
    cfg: DexxRetargetConfig,
    refs_dir: Path,
    custom_objects: dict[str, ObjectRecord],
    candidates: list[GraspCandidate],
    ref_index_rows: list[dict[str, Any]],
    tip_means: list[float],
    tip_p95s: list[float],
    link_means: list[float],
    mcp_means: list[float],
) -> None:
    """Run batched ApexDiffFK retargeting, resample continuously to target_hz, and write outputs."""
    if not pending_items:
        return
    rets = retarget_keypoints_batch(fk, [it["kp_w"] for it in pending_items], cfg=cfg)
    for it, ret in zip(pending_items, rets):
        t_out, pos_out, quat_out, q16_out, obj_out, phase_out = _resample_continuous_to_hz(
            it["ts_in"],
            ret["wrist_pos"],
            ret["wrist_quat_wxyz"],
            ret["finger_q16"],
            it["obj_traj"],
            cfg.target_hz,
            squeeze_rad=cfg.squeeze_rad,
        )
        ref_id = it["ref_id"]
        obj_id = it["object_id"]
        grasp_type = it["grasp_type"]

        close_idx = (
            int(np.where(phase_out >= PHASE_TO_ID["close"])[0][0])
            if np.any(phase_out >= PHASE_TO_ID["close"])
            else 0
        )
        lift_idx = (
            int(np.where(phase_out >= PHASE_TO_ID["lift"])[0][0])
            if np.any(phase_out >= PHASE_TO_ID["lift"])
            else len(phase_out) - 1
        )

        cand = GraspCandidate(
            grasp_id=ref_id,
            object_id=obj_id,
            grasp_type=grasp_type,
            template_id=it["template_id"],
            pose_index=0,
            object_initial_pose=obj_out[0].tolist(),
            object_scale=[1.0, 1.0, 1.0],
            pregrasp_wrist_pose=np.concatenate([pos_out[close_idx], quat_out[close_idx]]).tolist(),
            pregrasp_finger_qpos=q16_out[close_idx].tolist(),
            grasp_wrist_pose=np.concatenate([pos_out[lift_idx], quat_out[lift_idx]]).tolist(),
            grasp_finger_qpos=q16_out[lift_idx].tolist(),
            squeeze_wrist_pose=np.concatenate([pos_out[lift_idx], quat_out[lift_idx]]).tolist(),
            squeeze_finger_qpos=q16_out[lift_idx].tolist(),
            target_contact_positions=[],
            target_contact_normals=[],
            target_contact_bodies=[],
            source_reference=it["provenance"],
            retargeting_error={
                "tip_err_mean_mm": ret["tip_err_mean_mm"],
                "tip_err_p95_mm": ret["tip_err_p95_mm"],
                "link_err_mean_mm": ret["link_err_mean_mm"],
                "mcp_err_mean_mm": ret["mcp_err_mean_mm"],
            },
            validation_status="valid",
            failure_reason="",
        )
        candidates.append(cand)

        ref_obj = ReferenceTrajectory(
            ref_id=ref_id,
            grasp_id=ref_id,
            object_id=obj_id,
            grasp_type=grasp_type,
            template_id=it["template_id"],
            control_hz=cfg.target_hz,
            object_initial_pose=obj_out[0].astype(np.float64),
            object_goal_pose=obj_out[-1].astype(np.float64),
            timestamps_s=t_out,
            phase_id=phase_out,
            wrist_pos_ref=pos_out,
            wrist_quat_wxyz_ref=quat_out,
            finger_qpos_ref=q16_out,
            planner_status="valid",
            failure_reason="",
            metadata={
                "source": it["source_tag"],
                "task": it["task"],
                "ref_lift_m": float(obj_out[:, 2].max() - obj_out[0, 2]),
                **it["provenance"],
            },
        )
        save_reference_npz(ref_obj, refs_dir / f"{ref_id}.npz")

        if obj_id not in custom_objects:
            custom_objects[obj_id] = _build_dexycb_object_record(
                object_id=obj_id,
                category=_extract_ycb_category(it["task"]),
                obj_asset_dir=it["obj_asset_dir"],
                init_pose=obj_out[0].tolist(),
                mass_kg=it["mass_kg"],
                asset_source=it["source_tag"],
                license_str="CC-BY-NC-4.0 (DexYCB/SPIDER); YCB CC-BY-4.0",
            )

        ref_index_rows.append(
            {
                "ref_id": ref_id,
                "grasp_id": ref_id,
                "object_id": obj_id,
                "grasp_type": grasp_type,
                "num_states": ref_obj.num_states,
                "planner_status": "valid",
                "tip_err_mean_mm": ret["tip_err_mean_mm"],
                "ref_lift_m": float(obj_out[:, 2].max() - obj_out[0, 2]),
            }
        )
        tip_means.append(ret["tip_err_mean_mm"])
        tip_p95s.append(ret["tip_err_p95_mm"])
        link_means.append(ret["link_err_mean_mm"])
        mcp_means.append(ret["mcp_err_mean_mm"])


def import_dexx_dexycb_references(
    dexx_root: Path,
    object_assets_root: Path,
    out_dir: Path,
    *,
    max_refs: int | None = None,
    cfg: DexxRetargetConfig | None = None,
) -> dict[str, Any]:
    """Import the 82 DexX-Force DexYCB references from context/0008.tar onto Rysen APEX."""
    c = cfg or DexxRetargetConfig()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = out_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)

    fk = ApexDiffFK(device=c.device)
    tar_path = dexx_root / "context" / "0008.tar"
    if not tar_path.is_file():
        raise FileNotFoundError(f"Missing DexYCB shard: {tar_path}")

    custom_objects: dict[str, ObjectRecord] = {}
    candidates: list[GraspCandidate] = []
    ref_index_rows: list[dict[str, Any]] = []
    tip_means, tip_p95s, link_means, mcp_means = [], [], [], []
    skipped: list[str] = []
    pending_items: list[dict[str, Any]] = []

    with tarfile.open(tar_path, "r") as tf:
        members = {m.name: m for m in tf.getmembers() if m.name.startswith("references/dexycb/")}
        ref_dirs = sorted({"/".join(name.split("/")[:3]) for name in members if len(name.split("/")) >= 3})
        for rdir in ref_dirs:
            if max_refs is not None and len(ref_index_rows) + len(pending_items) >= max_refs:
                break
            task = rdir.split("/")[-1]
            obj_asset_dir = object_assets_root / task
            if not obj_asset_dir.is_dir():
                skipped.append(f"{task}: missing object asset dir {obj_asset_dir}")
                continue

            try:
                summary_meta = json.loads(tf.extractfile(members[f"{rdir}/summary.json"]).read())
                inv_meta = json.loads(tf.extractfile(members[f"{rdir}/source_inventory.json"]).read())
                with np.load(
                    io.BytesIO(tf.extractfile(members[f"{rdir}/teacher_reference.npz"]).read()),
                    allow_pickle=False,
                ) as tr:
                    body_names = [str(x) for x in tr["body_names"]]
                    body_pos_w = np.asarray(tr["body_pos_w"], dtype=np.float32)
                    obj_traj = np.asarray(tr["object_pose"], dtype=np.float64)
                    ts_in = np.asarray(tr["timestamps_s"], dtype=np.float64)
            except Exception as exc:
                skipped.append(f"{task}: {exc}")
                continue

            table_z = float(summary_meta.get("table_z", 0.415))
            # Shift FR3 tabletop frame (centered around x=0.45, y=0.0, z=table_z) to Rysen table_z=0.0.
            shift = np.array([0.45, 0.0, table_z], dtype=np.float64)
            kp_w = _sharpa_bodies_to_21_keypoints(body_names, body_pos_w) - shift[None, None, :].astype(np.float32)
            obj_shifted = obj_traj.copy()
            obj_shifted[:, :3] -= shift[None, :]

            mass_kg = float(inv_meta.get("metadata", {}).get("mass_kg", 0.25))
            pending_items.append(
                {
                    "kp_w": kp_w,
                    "ts_in": ts_in,
                    "obj_traj": obj_shifted,
                    "grasp_type": "human_hoi_dexycb",
                    "template_id": "dexx_dexycb_sharpa",
                    "ref_id": f"dexx_dexycb__{task}",
                    "object_id": f"dexycb__{task}",
                    "task": task,
                    "obj_asset_dir": obj_asset_dir,
                    "mass_kg": mass_kg,
                    "source_tag": "dexx_force_dexycb",
                    "provenance": {
                        "route": "dexx_dexycb_sharpa_retarget",
                        "upstream_dataset": "Ruoqu/DexX-Force (from facebookresearch/spider dexycb_lifted)",
                        "upstream_license": "CC-BY-NC-4.0 (DexYCB/SPIDER); YCB CC-BY-4.0",
                        "tar_shard": "context/0008.tar",
                        "table_z_removed_m": table_z,
                    },
                }
            )
            if len(pending_items) >= c.batch_size:
                _save_retargeted_batch(
                    fk,
                    pending_items,
                    cfg=c,
                    refs_dir=refs_dir,
                    custom_objects=custom_objects,
                    candidates=candidates,
                    ref_index_rows=ref_index_rows,
                    tip_means=tip_means,
                    tip_p95s=tip_p95s,
                    link_means=link_means,
                    mcp_means=mcp_means,
                )
                pending_items.clear()

    _save_retargeted_batch(
        fk,
        pending_items,
        cfg=c,
        refs_dir=refs_dir,
        custom_objects=custom_objects,
        candidates=candidates,
        ref_index_rows=ref_index_rows,
        tip_means=tip_means,
        tip_p95s=tip_p95s,
        link_means=link_means,
        mcp_means=mcp_means,
    )

    write_jsonl(out_dir / "object_registry_dexycb.jsonl", [o.to_dict() for o in custom_objects.values()])
    write_jsonl(out_dir / "candidates.jsonl", [cand.to_dict() for cand in candidates])
    write_jsonl(out_dir / "reference_index.jsonl", ref_index_rows)

    summary = {
        "source": "dexx_force_dexycb",
        "out_dir": str(out_dir),
        "num_imported_references": len(ref_index_rows),
        "num_unique_objects": len(custom_objects),
        "skipped_count": len(skipped),
        "skipped": skipped[:20],
        "retargeting_errors_mm": {
            "tip_mean": float(np.mean(tip_means)) if tip_means else 0.0,
            "tip_p95": float(np.mean(tip_p95s)) if tip_p95s else 0.0,
            "link_mean": float(np.mean(link_means)) if link_means else 0.0,
            "mcp_mean": float(np.mean(mcp_means)) if mcp_means else 0.0,
        },
    }
    (out_dir / "import_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def import_spider_sharpa_references(
    spider_root: Path,
    out_dir: Path,
    *,
    dataset_name: str = "dexycb_lifted",
    exclude_tasks: set[str] | None = None,
    max_refs: int | None = None,
    use_mjwp: bool = True,
    cfg: DexxRetargetConfig | None = None,
) -> dict[str, Any]:
    """Import SPIDER retarget_full Sharpa continuous trajectories onto Rysen APEX."""
    c = cfg or DexxRetargetConfig()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = out_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)

    fk = ApexDiffFK(device=c.device)
    sharpa_root = spider_root / "processed" / dataset_name / "sharpa" / "right"
    obj_assets_root = spider_root / "processed" / dataset_name / "assets" / "objects"
    if not sharpa_root.is_dir():
        raise FileNotFoundError(f"Missing SPIDER sharpa dir: {sharpa_root}")

    custom_objects: dict[str, ObjectRecord] = {}
    candidates: list[GraspCandidate] = []
    ref_index_rows: list[dict[str, Any]] = []
    tip_means, tip_p95s, link_means, mcp_means = [], [], [], []
    skipped: list[str] = []
    pending_items: list[dict[str, Any]] = []

    task_dirs = sorted(p for p in sharpa_root.iterdir() if p.is_dir())
    for task_dir in task_dirs:
        if max_refs is not None and len(ref_index_rows) + len(pending_items) >= max_refs:
            break
        task = task_dir.name
        if exclude_tasks and task in exclude_tasks:
            continue

        seed_dirs = sorted(p for p in task_dir.iterdir() if p.is_dir() and p.name.isdigit())
        if not seed_dirs:
            skipped.append(f"{task}: no seed subdir")
            continue
        seed_dir = seed_dirs[0]
        scene_xml_path = task_dir / "scene.xml"
        obj_asset_dir = obj_assets_root / task
        if not scene_xml_path.is_file() or not obj_asset_dir.is_dir():
            skipped.append(f"{task}: missing scene.xml or object assets")
            continue

        try:
            xml_text = scene_xml_path.read_text(encoding="utf-8")
            mjwp_path = seed_dir / "trajectory_mjwp.npz"
            kin_path = seed_dir / "trajectory_kinematic.npz"
            if use_mjwp and mjwp_path.is_file():
                with np.load(mjwp_path, allow_pickle=False) as d:
                    qpos_all = np.asarray(d["qpos"], dtype=np.float64).reshape(-1, 35)
                    ts_in = np.asarray(d["time"], dtype=np.float64).reshape(-1)
                # Subsample 100 Hz -> 50 Hz before Adam IK for fast convergence.
                qpos_sub = qpos_all[::2]
                ts_in = ts_in[::2]
                traj_kind = "trajectory_mjwp"
            else:
                with np.load(kin_path, allow_pickle=False) as d:
                    qpos_sub = np.asarray(d["qpos"], dtype=np.float64)
                    ts_in = np.arange(len(qpos_sub), dtype=np.float64) * 0.08
                traj_kind = "trajectory_kinematic"

            body_names, body_pos_w = _sharpa_fk_from_scene_xml(xml_text, qpos_sub[:, :28])
            kp_w = _sharpa_bodies_to_21_keypoints(body_names, body_pos_w)
            obj_traj = qpos_sub[:, 28:35].copy()
            # SPIDER scene.xml floor is at z=-0.001; shift +0.001 m to align with Rysen table_z=0.0.
            kp_w[:, :, 2] += 0.001
            obj_traj[:, 2] += 0.001
        except Exception as exc:
            skipped.append(f"{task}: {exc}")
            continue

        pending_items.append(
            {
                "kp_w": kp_w,
                "ts_in": ts_in,
                "obj_traj": obj_traj,
                "grasp_type": f"human_hoi_{dataset_name}",
                "template_id": f"spider_{dataset_name}_sharpa",
                "ref_id": f"spider_{dataset_name}__{task}",
                "object_id": f"dexycb__{task}",
                "task": task,
                "obj_asset_dir": obj_asset_dir,
                "mass_kg": 0.25,
                "source_tag": f"spider_{dataset_name}",
                "provenance": {
                    "route": "spider_sharpa_retarget",
                    "upstream_dataset": f"retarget/retarget_full ({dataset_name}/sharpa/right)",
                    "upstream_license": "CC-BY-NC-4.0 (DexYCB/SPIDER); YCB CC-BY-4.0; Sharpa Apache-2.0",
                    "seed": seed_dir.name,
                    "trajectory_file": traj_kind,
                },
            }
        )
        if len(pending_items) >= c.batch_size:
            _save_retargeted_batch(
                fk,
                pending_items,
                cfg=c,
                refs_dir=refs_dir,
                custom_objects=custom_objects,
                candidates=candidates,
                ref_index_rows=ref_index_rows,
                tip_means=tip_means,
                tip_p95s=tip_p95s,
                link_means=link_means,
                mcp_means=mcp_means,
            )
            pending_items.clear()

    _save_retargeted_batch(
        fk,
        pending_items,
        cfg=c,
        refs_dir=refs_dir,
        custom_objects=custom_objects,
        candidates=candidates,
        ref_index_rows=ref_index_rows,
        tip_means=tip_means,
        tip_p95s=tip_p95s,
        link_means=link_means,
        mcp_means=mcp_means,
    )

    write_jsonl(out_dir / "object_registry_spider.jsonl", [o.to_dict() for o in custom_objects.values()])
    write_jsonl(out_dir / "candidates.jsonl", [cand.to_dict() for cand in candidates])
    write_jsonl(out_dir / "reference_index.jsonl", ref_index_rows)

    summary = {
        "source": f"spider_{dataset_name}",
        "out_dir": str(out_dir),
        "num_imported_references": len(ref_index_rows),
        "num_unique_objects": len(custom_objects),
        "skipped_count": len(skipped),
        "skipped": skipped[:20],
        "retargeting_errors_mm": {
            "tip_mean": float(np.mean(tip_means)) if tip_means else 0.0,
            "tip_p95": float(np.mean(tip_p95s)) if tip_p95s else 0.0,
            "link_mean": float(np.mean(link_means)) if link_means else 0.0,
            "mcp_mean": float(np.mean(mcp_means)) if mcp_means else 0.0,
        },
    }
    (out_dir / "import_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
