"""DexX-Force (2,954 Dexonomy trajectories) importer and batched PyTorch Rysen APEX retargeter."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
import tarfile
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from ..dataset.storage import save_reference_npz
from ..registry.object_registry import ObjectRegistry
from ..robot.apex_model import (
    ACTIVE_FINGER_JOINTS,
    ACTIVE_JOINT_LOWER,
    ACTIVE_JOINT_UPPER,
    APEX_RIGHT_CONVEX_TACTILE_XML,
    COUPLING_PAIRS,
)
from ..schemas import (
    GraspCandidate,
    ObjectRecord,
    PHASE_TO_ID,
    ReferenceTrajectory,
    write_jsonl,
)


_APEX_MCP_BODIES: tuple[str, ...] = (
    "right_thumb_link2",
    "right_index_link1",
    "right_middle_link1",
    "right_ring_link1",
    "right_pinky_link1",
)
_DEXX_MCP_INDICES: tuple[int, ...] = (1, 5, 9, 13, 17)

_APEX_LINK_BODIES: tuple[str, ...] = (
    "right_thumb_link3",
    "right_thumb_link4",
    "right_index_link2",
    "right_index_link3",
    "right_middle_link2",
    "right_middle_link3",
    "right_ring_link2",
    "right_ring_link3",
    "right_pinky_link2",
    "right_pinky_link3",
)
_DEXX_LINK_INDICES: tuple[int, ...] = (2, 3, 6, 7, 10, 11, 14, 15, 18, 19)

_APEX_TIP_SITES: tuple[str, ...] = (
    "right_thumb_tip",
    "right_index_tip",
    "right_middle_tip",
    "right_ring_tip",
    "right_pinky_tip",
)
_DEXX_TIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)


def _quat_wxyz_to_mat_np(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _bmm33(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Broadcast 3x3 matrix multiply avoiding Triton bmm_outer_product JIT."""
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(dim=-2)


def _bmv3(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Broadcast 3x3 matrix-vector multiply."""
    return (R * v.unsqueeze(-2)).sum(dim=-1)


def _rotvec_to_mat_torch(rv: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula: (..., 3) -> (..., 3, 3)."""
    angle = torch.linalg.norm(rv, dim=-1, keepdim=True)
    small = angle < 1e-6
    axis = rv / angle.clamp_min(1e-8)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=rv.device, dtype=rv.dtype).expand(*rv.shape[:-1], 3, 3)
    sin_a = torch.sin(angle)[..., None]
    cos_a = torch.cos(angle)[..., None]
    R = eye + sin_a * K + (1.0 - cos_a) * _bmm33(K, K)
    K_raw = torch.stack(
        [
            torch.stack([zero, -rv[..., 2], rv[..., 1]], dim=-1),
            torch.stack([rv[..., 2], zero, -rv[..., 0]], dim=-1),
            torch.stack([-rv[..., 1], rv[..., 0], zero], dim=-1),
        ],
        dim=-2,
    )
    return torch.where(small[..., None], eye + K_raw, R)


def _rz_mat_torch(theta: torch.Tensor) -> torch.Tensor:
    """Batch z-axis rotation: (...) -> (..., 3, 3)."""
    c = torch.cos(theta)
    s = torch.sin(theta)
    z = torch.zeros_like(theta)
    o = torch.ones_like(theta)
    return torch.stack(
        [
            torch.stack([c, -s, z], dim=-1),
            torch.stack([s, c, z], dim=-1),
            torch.stack([z, z, o], dim=-1),
        ],
        dim=-2,
    )


def _mat_to_quat_wxyz_np(R: np.ndarray) -> np.ndarray:
    """Convert (..., 3, 3) rotation matrices to unit wxyz quaternions."""
    orig_shape = R.shape[:-2]
    quats_xyzw = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()
    quats_wxyz = np.concatenate([quats_xyzw[:, 3:4], quats_xyzw[:, :3]], axis=-1).astype(np.float32)
    return quats_wxyz.reshape(*orig_shape, 4)


class ApexDiffFK:
    """Exact differentiable PyTorch batched FK for Rysen APEX right hand matching MuJoCo XML."""

    def __init__(self, device: str = "cuda:0") -> None:
        self.device = torch.device(device)
        tree = ET.parse(APEX_RIGHT_CONVEX_TACTILE_XML)
        root = tree.getroot()
        palm = root.find(".//body[@name='right_palm_link']")
        assert palm is not None

        self._chains: list[list[dict[str, Any]]] = []
        for fbody in palm.findall("body"):
            if fbody.attrib.get("name") == "right_palm_tactile":
                continue
            chain: list[dict[str, Any]] = []
            cur = fbody
            while cur is not None:
                pos = np.fromstring(cur.attrib.get("pos", "0 0 0"), sep=" ", dtype=np.float32)
                quat = np.fromstring(cur.attrib.get("quat", "1 0 0 0"), sep=" ", dtype=np.float32)
                mat = _quat_wxyz_to_mat_np(quat).astype(np.float32)
                j_el = cur.find("joint")
                j_name = j_el.attrib["name"] if j_el is not None else None
                sites: dict[str, np.ndarray] = {}
                for s_el in cur.findall("site"):
                    s_pos = np.fromstring(s_el.attrib.get("pos", "0 0 0"), sep=" ", dtype=np.float32)
                    sites[s_el.attrib["name"]] = s_pos
                for sub_b in cur.findall("body"):
                    if sub_b.attrib.get("name", "").endswith("tactile2"):
                        for s_el in sub_b.findall("site"):
                            s_pos = np.fromstring(s_el.attrib.get("pos", "0 0 0"), sep=" ", dtype=np.float32)
                            sites[s_el.attrib["name"]] = s_pos
                chain.append(
                    {
                        "body": cur.attrib["name"],
                        "pos": torch.tensor(pos, device=self.device),
                        "mat": torch.tensor(mat, device=self.device),
                        "joint": j_name,
                        "sites": {k: torch.tensor(v, device=self.device) for k, v in sites.items()},
                    }
                )
                next_bodies = [b for b in cur.findall("body") if "tactile" not in b.attrib.get("name", "")]
                cur = next_bodies[0] if next_bodies else None
            self._chains.append(chain)

        self._active_idx = {n: i for i, n in enumerate(ACTIVE_FINGER_JOINTS)}
        self._coupling_driver = {mimic: driver for driver, mimic in COUPLING_PAIRS}

        with torch.no_grad():
            pts0 = self.forward_palm(torch.zeros((1, 16), device=self.device))
            self.mcp_open_palm = pts0["mcps"][0].cpu().numpy()

    def forward_palm(self, q16: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute body/site positions in right_palm_link local frame for arbitrary leading dims (..., 16)."""
        lead = q16.shape[:-1]
        eye3 = torch.eye(3, device=self.device, dtype=torch.float32).expand(*lead, 3, 3)
        zero3 = torch.zeros((*lead, 3), device=self.device, dtype=torch.float32)

        bodies: dict[str, torch.Tensor] = {}
        sites: dict[str, torch.Tensor] = {}
        for chain in self._chains:
            R_cur = eye3
            p_cur = zero3
            for node in chain:
                p_cur = p_cur + _bmv3(R_cur, node["pos"].expand(*lead, 3))
                R_cur = _bmm33(R_cur, node["mat"].expand(*lead, 3, 3))
                jn = node["joint"]
                if jn is not None:
                    src_j = self._coupling_driver.get(jn, jn)
                    theta = q16[..., self._active_idx[src_j]]
                    R_cur = _bmm33(R_cur, _rz_mat_torch(theta))
                bodies[node["body"]] = p_cur
                for s_name, s_pos in node["sites"].items():
                    sites[s_name] = p_cur + _bmv3(R_cur, s_pos.expand(*lead, 3))

        mcps = torch.stack([bodies[b] for b in _APEX_MCP_BODIES], dim=-2)
        links = torch.stack([bodies[b] for b in _APEX_LINK_BODIES], dim=-2)
        tips = torch.stack([sites[s] for s in _APEX_TIP_SITES], dim=-2)
        return {"mcps": mcps, "links": links, "tips": tips}

    def forward_world(
        self, wrist_pos: torch.Tensor, wrist_rotvec: torch.Tensor, q16: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute world-frame MCP, phalanx link, and fingertip positions for (...,)."""
        R_w = _rotvec_to_mat_torch(wrist_rotvec)
        local = self.forward_palm(q16)
        return {
            k: _bmv3(R_w.unsqueeze(-3), v) + wrist_pos.unsqueeze(-2)
            for k, v in local.items()
        }


def _kabsch_align_batch(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align static src_pts (M, 3) to dst_pts (N, T, M, 3) -> pos (N, T, 3), rotvec (N, T, 3)."""
    src_c = src_pts.mean(axis=0, keepdims=True)
    src_z = src_pts - src_c
    n_b, t_cnt = dst_pts.shape[:2]
    dst_flat = dst_pts.reshape(n_b * t_cnt, -1, 3)
    dst_c = dst_flat.mean(axis=1, keepdims=True)
    dst_z = dst_flat - dst_c
    H = np.matmul(src_z.T[None, :, :], dst_z)
    U, _, Vt = np.linalg.svd(H)
    R = np.matmul(np.swapaxes(Vt, -1, -2), np.swapaxes(U, -1, -2))
    det = np.linalg.det(R)
    neg = det < 0
    if np.any(neg):
        Vt[neg, -1, :] *= -1.0
        R[neg] = np.matmul(np.swapaxes(Vt[neg], -1, -2), np.swapaxes(U[neg], -1, -2))
    pos_flat = dst_c[:, 0, :] - np.matmul(R, src_c[0])
    quats_xyzw = Rotation.from_matrix(R).as_quat().reshape(n_b, t_cnt, 4)
    for b in range(n_b):
        for t in range(1, t_cnt):
            if np.dot(quats_xyzw[b, t], quats_xyzw[b, t - 1]) < 0.0:
                quats_xyzw[b, t] = -quats_xyzw[b, t]
    rv_out = Rotation.from_quat(quats_xyzw.reshape(-1, 4)).as_rotvec().reshape(n_b, t_cnt, 3)
    return pos_flat.reshape(n_b, t_cnt, 3).astype(np.float32), rv_out.astype(np.float32)


@dataclass
class DexxRetargetConfig:
    device: str = "cuda:0"
    opt_steps: int = 180
    lr: float = 0.04
    batch_size: int = 64
    target_hz: float = 50.0
    squeeze_rad: float = 0.0


def retarget_keypoints_batch(
    fk: ApexDiffFK,
    keypoints_w_list: list[np.ndarray],
    *,
    cfg: DexxRetargetConfig | None = None,
) -> list[dict[str, Any]]:
    """Retarget a batch of (R_i, 21, 3) Shadow keypoints onto Rysen APEX in parallel on GPU/CPU."""
    if not keypoints_w_list:
        return []
    c = cfg or DexxRetargetConfig()
    dev = fk.device
    b_cnt = len(keypoints_w_list)
    lengths = [kp.shape[0] for kp in keypoints_w_list]
    max_r = max(lengths)

    kp_pad = np.zeros((b_cnt, max_r, 21, 3), dtype=np.float32)
    mask_pad = np.zeros((b_cnt, max_r), dtype=np.float32)
    for i, kp in enumerate(keypoints_w_list):
        r_i = kp.shape[0]
        kp_pad[i, :r_i] = kp
        mask_pad[i, :r_i] = 1.0
        if r_i < max_r:
            kp_pad[i, r_i:] = kp[-1]

    kp_mcps_np = kp_pad[:, :, _DEXX_MCP_INDICES, :]
    init_pos_np, init_rv_np = _kabsch_align_batch(fk.mcp_open_palm, kp_mcps_np)

    wrist_pos = torch.tensor(init_pos_np, device=dev, dtype=torch.float32, requires_grad=True)
    wrist_rv = torch.tensor(init_rv_np, device=dev, dtype=torch.float32, requires_grad=True)
    q16_low = torch.tensor(ACTIVE_JOINT_LOWER, device=dev, dtype=torch.float32)
    q16_high = torch.tensor(ACTIVE_JOINT_UPPER, device=dev, dtype=torch.float32)
    q_init = torch.full((b_cnt, max_r, 16), -1.0, device=dev, dtype=torch.float32)
    q_init[:, :, 0] = 0.3
    q_logits = q_init.clone().detach().requires_grad_(True)

    tgt_mcps = torch.tensor(kp_mcps_np, device=dev, dtype=torch.float32)
    tgt_links = torch.tensor(kp_pad[:, :, _DEXX_LINK_INDICES, :], device=dev, dtype=torch.float32)
    tgt_tips = torch.tensor(kp_pad[:, :, _DEXX_TIP_INDICES, :], device=dev, dtype=torch.float32)
    w_mask = torch.tensor(mask_pad, device=dev, dtype=torch.float32)
    w_pair = w_mask[:, 1:] * w_mask[:, :-1]
    denom = w_mask.sum().clamp_min(1.0)
    pair_denom = w_pair.sum().clamp_min(1.0)

    opt = torch.optim.Adam([wrist_pos, wrist_rv, q_logits], lr=c.lr)
    for _ in range(c.opt_steps):
        opt.zero_grad()
        q16 = q16_low + torch.sigmoid(q_logits) * (q16_high - q16_low)
        pred = fk.forward_world(wrist_pos, wrist_rv, q16)
        loss_tip = (((pred["tips"] - tgt_tips) ** 2).mean(dim=(-1, -2)) * w_mask).sum() / denom * 100.0
        loss_link = (((pred["links"] - tgt_links) ** 2).mean(dim=(-1, -2)) * w_mask).sum() / denom * 20.0
        loss_mcp = (((pred["mcps"] - tgt_mcps) ** 2).mean(dim=(-1, -2)) * w_mask).sum() / denom * 30.0
        loss_smooth = (
            (((wrist_pos[:, 1:] - wrist_pos[:, :-1]) ** 2).mean(dim=-1) * w_pair).sum() / pair_denom * 10.0
            + (((wrist_rv[:, 1:] - wrist_rv[:, :-1]) ** 2).mean(dim=-1) * w_pair).sum() / pair_denom * 2.0
            + (((q16[:, 1:] - q16[:, :-1]) ** 2).mean(dim=-1) * w_pair).sum() / pair_denom * 1.0
        )
        loss = loss_tip + loss_link + loss_mcp + loss_smooth
        loss.backward()
        opt.step()

    with torch.no_grad():
        q16_fin = q16_low + torch.sigmoid(q_logits) * (q16_high - q16_low)
        pred_fin = fk.forward_world(wrist_pos, wrist_rv, q16_fin)
        tip_err_m = torch.norm(pred_fin["tips"] - tgt_tips, dim=-1).cpu().numpy()
        link_err_m = torch.norm(pred_fin["links"] - tgt_links, dim=-1).cpu().numpy()
        mcp_err_m = torch.norm(pred_fin["mcps"] - tgt_mcps, dim=-1).cpu().numpy()
        R_fin = _rotvec_to_mat_torch(wrist_rv).cpu().numpy()
        quat_wxyz = _mat_to_quat_wxyz_np(R_fin)
        wpos_np = wrist_pos.cpu().numpy().astype(np.float32)
        q16_np = q16_fin.cpu().numpy().astype(np.float32)

    out: list[dict[str, Any]] = []
    for i, r_i in enumerate(lengths):
        out.append(
            {
                "wrist_pos": wpos_np[i, :r_i].copy(),
                "wrist_quat_wxyz": quat_wxyz[i, :r_i].copy(),
                "finger_q16": q16_np[i, :r_i].copy(),
                "tip_err_mean_mm": float(tip_err_m[i, :r_i].mean() * 1000.0),
                "tip_err_p95_mm": float(np.percentile(tip_err_m[i, :r_i], 95) * 1000.0),
                "link_err_mean_mm": float(link_err_m[i, :r_i].mean() * 1000.0),
                "mcp_err_mean_mm": float(mcp_err_m[i, :r_i].mean() * 1000.0),
            }
        )
    return out


def _resample_trajectory_to_hz(
    timestamps_in: np.ndarray,
    wrist_pos: np.ndarray,
    wrist_quat_wxyz: np.ndarray,
    finger_q16: np.ndarray,
    phase_str: np.ndarray,
    target_hz: float,
    squeeze_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample 30 Hz DexX-Force trajectory to target_hz (default 50 Hz) with SLERP + phase map."""
    t_end = float(timestamps_in[-1])
    n_out = max(2, int(round(t_end * target_hz)) + 1)
    t_out = np.linspace(0.0, t_end, n_out, dtype=np.float64)

    pos_out = np.stack([np.interp(t_out, timestamps_in, wrist_pos[:, i]) for i in range(3)], axis=-1).astype(
        np.float32
    )
    q16_out = np.stack(
        [np.interp(t_out, timestamps_in, finger_q16[:, i]) for i in range(16)], axis=-1
    ).astype(np.float32)

    rots = Rotation.from_quat(wrist_quat_wxyz, scalar_first=True)
    slerp = Slerp(timestamps_in, rots)
    quat_out = slerp(np.clip(t_out, timestamps_in[0], timestamps_in[-1])).as_quat(scalar_first=True).astype(
        np.float32
    )

    phase_map = {
        "FREE": PHASE_TO_ID["random_init"],
        "APPROACH": PHASE_TO_ID["approach"],
        "CLOSE": PHASE_TO_ID["close"],
        "LIFT": PHASE_TO_ID["lift"],
        "HOLD": PHASE_TO_ID["hold"],
    }
    nearest_idx = np.clip(np.searchsorted(timestamps_in, t_out, side="left"), 0, len(timestamps_in) - 1)
    phase_out = np.array(
        [phase_map.get(str(phase_str[idx]).strip(), PHASE_TO_ID["hold"]) for idx in nearest_idx],
        dtype=np.int32,
    )

    if squeeze_rad > 0.0:
        flex_mask = np.array([not j.endswith("_j0") for j in ACTIVE_FINGER_JOINTS], dtype=bool)
        active_sqz = phase_out >= PHASE_TO_ID["close"]
        q16_out[np.ix_(active_sqz, flex_mask)] = np.clip(
            q16_out[np.ix_(active_sqz, flex_mask)] + squeeze_rad,
            ACTIVE_JOINT_LOWER[flex_mask],
            ACTIVE_JOINT_UPPER[flex_mask],
        )

    return t_out, pos_out, quat_out, q16_out, phase_out


def import_dexx_force_references(
    dexx_root: Path,
    registry_path: Path,
    out_dir: Path,
    *,
    max_refs: int | None = None,
    shard_names: list[str] | None = None,
    cfg: DexxRetargetConfig | None = None,
) -> dict[str, Any]:
    """Import DexX-Force Dexonomy references from context/*.tar and retarget onto Rysen APEX."""
    c = cfg or DexxRetargetConfig()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = out_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)

    reg = ObjectRegistry.load(registry_path)
    fk = ApexDiffFK(device=c.device)

    context_dir = dexx_root / "context"
    tar_files = sorted(context_dir.glob("*.tar"))
    if shard_names:
        allow = set(shard_names)
        tar_files = [p for p in tar_files if p.name in allow]

    custom_objects: dict[str, ObjectRecord] = {}
    candidates: list[GraspCandidate] = []
    ref_index_rows: list[dict[str, Any]] = []
    tip_means: list[float] = []
    tip_p95s: list[float] = []
    link_means: list[float] = []
    mcp_means: list[float] = []
    by_grasp_type: dict[str, int] = {}
    skipped: list[str] = []

    pending_items: list[dict[str, Any]] = []

    def _flush_batch() -> None:
        if not pending_items:
            return
        rets = retarget_keypoints_batch(fk, [it["kp_w"] for it in pending_items], cfg=c)
        for it, ret in zip(pending_items, rets):
            t_out, pos_out, quat_out, q16_out, phase_out = _resample_trajectory_to_hz(
                it["ts_in"],
                ret["wrist_pos"],
                ret["wrist_quat_wxyz"],
                ret["finger_q16"],
                it["phase_str"],
                c.target_hz,
                squeeze_rad=c.squeeze_rad,
            )
            obj_traj = it["obj_traj"]
            grasp_type = it["grasp_type"]
            ref_id = it["ref_id"]
            grasp_id = ref_id
            scaled_obj_id = it["scaled_obj_id"]
            scale_val = it["scale_val"]
            ref_meta = it["ref_meta"]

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
                grasp_id=grasp_id,
                object_id=scaled_obj_id,
                grasp_type=grasp_type,
                template_id=f"dexx_{grasp_type}",
                pose_index=int(ref_meta.get("source_pose_index", 0)),
                object_initial_pose=obj_traj[0].tolist(),
                object_scale=[scale_val, scale_val, scale_val],
                pregrasp_wrist_pose=np.concatenate([pos_out[close_idx], quat_out[close_idx]]).tolist(),
                pregrasp_finger_qpos=q16_out[close_idx].tolist(),
                grasp_wrist_pose=np.concatenate([pos_out[lift_idx], quat_out[lift_idx]]).tolist(),
                grasp_finger_qpos=q16_out[lift_idx].tolist(),
                squeeze_wrist_pose=np.concatenate([pos_out[lift_idx], quat_out[lift_idx]]).tolist(),
                squeeze_finger_qpos=q16_out[lift_idx].tolist(),
                target_contact_positions=[],
                target_contact_normals=[],
                target_contact_bodies=[],
                source_reference={
                    "route": "dexx_force_retarget",
                    "dexx_reference_id": str(ref_meta.get("parent_reference_id", "")),
                    "tar_shard": it["tar_name"],
                },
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
                grasp_id=grasp_id,
                object_id=scaled_obj_id,
                grasp_type=grasp_type,
                template_id=f"dexx_{grasp_type}",
                control_hz=c.target_hz,
                object_initial_pose=obj_traj[0].astype(np.float64),
                object_goal_pose=obj_traj[-1].astype(np.float64),
                timestamps_s=t_out,
                phase_id=phase_out,
                wrist_pos_ref=pos_out,
                wrist_quat_wxyz_ref=quat_out,
                finger_qpos_ref=q16_out,
                planner_status="valid",
                failure_reason="",
                metadata={"source": "dexx_force", "base_object_id": it["base_obj_id"], "scale": scale_val},
            )
            save_reference_npz(ref_obj, refs_dir / f"{ref_id}.npz")
            ref_index_rows.append(
                {
                    "ref_id": ref_id,
                    "grasp_id": grasp_id,
                    "object_id": scaled_obj_id,
                    "grasp_type": grasp_type,
                    "num_states": ref_obj.num_states,
                    "planner_status": "valid",
                    "tip_err_mean_mm": ret["tip_err_mean_mm"],
                }
            )
            tip_means.append(ret["tip_err_mean_mm"])
            tip_p95s.append(ret["tip_err_p95_mm"])
            link_means.append(ret["link_err_mean_mm"])
            mcp_means.append(ret["mcp_err_mean_mm"])
            by_grasp_type[grasp_type] = by_grasp_type.get(grasp_type, 0) + 1
        pending_items.clear()

    loaded_count = 0
    for tar_path in tar_files:
        with tarfile.open(tar_path, "r") as tf:
            members = {m.name: m for m in tf.getmembers() if m.name.startswith("references/dexonomy/")}
            ref_dirs = sorted({"/".join(name.split("/")[:4]) for name in members})
            for rdir in ref_dirs:
                if max_refs is not None and loaded_count >= max_refs:
                    break
                try:
                    ref_meta = json.loads(tf.extractfile(members[f"{rdir}/reference.json"]).read())
                    src_case = json.loads(tf.extractfile(members[f"{rdir}/source_case.json"]).read())
                    with np.load(
                        io.BytesIO(tf.extractfile(members[f"{rdir}/retargeted_sharpa_reference.npz"]).read()),
                        allow_pickle=False,
                    ) as rs:
                        kp_w = np.asarray(rs["source_keypoints_w"], dtype=np.float32)
                        obj_traj = np.asarray(rs["object_pose"], dtype=np.float64)
                        phase_str = np.asarray(rs["phase"])
                        ts_in = np.asarray(rs["timestamps_s"], dtype=np.float64)
                except Exception as exc:
                    skipped.append(f"{rdir}: {exc}")
                    continue

                base_obj_id = str(ref_meta["object_id"])
                case_id = str(src_case.get("id", "case"))
                scale_val = float(src_case.get("scale", ref_meta.get("original_grasp_object_scale", 0.08)))
                mass_kg = float(src_case.get("mass_kg", 0.05))
                try:
                    base_rec = reg.get(base_obj_id)
                except KeyError:
                    skipped.append(f"{rdir}: missing in registry {base_obj_id}")
                    continue

                scaled_obj_id = f"{base_obj_id}__s{case_id}"
                if scaled_obj_id not in custom_objects:
                    scaled_vol = max(base_rec.unit_volume * (scale_val**3), 1e-7)
                    density = float(mass_kg / scaled_vol)
                    sx, sy, sz = (max(d * scale_val, 1e-3) for d in base_rec.unit_obb)
                    inertia = [
                        float(mass_kg * (sy**2 + sz**2) / 12.0),
                        float(mass_kg * (sx**2 + sz**2) / 12.0),
                        float(mass_kg * (sx**2 + sy**2) / 12.0),
                    ]
                    custom_objects[scaled_obj_id] = ObjectRecord(
                        object_id=scaled_obj_id,
                        category=base_rec.category,
                        asset_source=base_rec.asset_source,
                        license=base_rec.license,
                        split=base_rec.split,
                        visual_mesh=base_rec.visual_mesh,
                        collision_xml=base_rec.collision_xml,
                        simplified_mesh=base_rec.simplified_mesh,
                        info_json=base_rec.info_json,
                        tabletop_pose_json=base_rec.tabletop_pose_json,
                        scale=[scale_val, scale_val, scale_val],
                        available_scales=base_rec.available_scales,
                        unit_volume=base_rec.unit_volume,
                        unit_obb=base_rec.unit_obb,
                        unit_gravity_center=base_rec.unit_gravity_center,
                        mass_kg=mass_kg,
                        density_kg_m3=density,
                        inertia_diag=inertia,
                        friction=list(base_rec.friction),
                        num_convex_hulls=base_rec.num_convex_hulls,
                        stable_tabletop_poses=[obj_traj[0].tolist()],
                        validation_status="valid_dexx_force",
                        failure_reason="",
                    )

                grasp_type = str(ref_meta.get("grasp_type", "unknown"))
                place_name = rdir.split("/")[-1]
                ref_id = f"dexx__{base_obj_id}__{place_name}"
                pending_items.append(
                    {
                        "kp_w": kp_w,
                        "ts_in": ts_in,
                        "phase_str": phase_str,
                        "obj_traj": obj_traj,
                        "grasp_type": grasp_type,
                        "ref_id": ref_id,
                        "scaled_obj_id": scaled_obj_id,
                        "base_obj_id": base_obj_id,
                        "scale_val": scale_val,
                        "ref_meta": ref_meta,
                        "tar_name": tar_path.name,
                    }
                )
                loaded_count += 1
                if len(pending_items) >= c.batch_size:
                    _flush_batch()
            if max_refs is not None and loaded_count >= max_refs:
                break
    _flush_batch()

    write_jsonl(out_dir / "object_registry_dexx.jsonl", [o.to_dict() for o in custom_objects.values()])
    write_jsonl(out_dir / "candidates.jsonl", [cand.to_dict() for cand in candidates])
    write_jsonl(out_dir / "reference_index.jsonl", ref_index_rows)

    summary = {
        "dexx_root": str(dexx_root),
        "out_dir": str(out_dir),
        "num_imported_references": len(ref_index_rows),
        "num_unique_scaled_objects": len(custom_objects),
        "num_grasp_types": len(by_grasp_type),
        "skipped_count": len(skipped),
        "retargeting_errors_mm": {
            "tip_mean": float(np.mean(tip_means)) if tip_means else 0.0,
            "tip_p95": float(np.mean(tip_p95s)) if tip_p95s else 0.0,
            "link_mean": float(np.mean(link_means)) if link_means else 0.0,
            "mcp_mean": float(np.mean(mcp_means)) if mcp_means else 0.0,
        },
        "by_grasp_type": dict(sorted(by_grasp_type.items(), key=lambda kv: -kv[1])),
    }
    (out_dir / "import_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
