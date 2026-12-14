"""Object-centric batched PyTorch retargeting from Wuji Hand 2 pen-spin clips to Rysen APEX."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from ..assets.apex_mjlab import get_apex_fixed_spec
from ..assets.hand import (
    APEX_ACTIVE_LOWER,
    APEX_ACTIVE_UPPER,
    APEX_HAND_LINK_NAMES,
    APEX_PAD_SITES,
    APEX_TIP_SITES,
    expand_active_to_21,
)
from ..common.rotations import axis_angle_to_mat, mm, mv, quat_to_mat
from .reference import PenSpinReference

# Rotation mapping Wuji palm frame (+X thumb, +Y palm normal, -Z fingers)
# into Rysen APEX palm frame (+X palm normal, +Y thumb, +Z fingers). Det = +1.
R_WUJI_TO_APEX = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float32,
)
# Shift Wuji wrist origin up along +Z so MCP knuckles align with APEX hand.
DEFAULT_PALM_SHIFT = np.array([0.006, 0.0, 0.046], dtype=np.float32)

# Wuji link_pos_w / mediapipe_landmarks_w indices:
# 0: palm, 1..4: thumb, 5..8: index, 9..12: middle, 13..16: ring, 17..20: pinky
WUJI_TIP_INDICES = (4, 8, 12, 16, 20)
WUJI_PIP_INDICES = (3, 7, 11, 15, 19)
WUJI_MCP_INDICES = (2, 6, 10, 14, 18)


class ApexHandFK:
    """Differentiable batched PyTorch forward kinematics for the 21-DoF Rysen APEX hand."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        spec = get_apex_fixed_spec(tactiles_619=False)
        model = spec.compile()

        self.body_names = list(APEX_HAND_LINK_NAMES)
        body_ids = [model.body(name).id for name in self.body_names]
        local_idx = {bid: i for i, bid in enumerate(body_ids)}
        self.joint_names = [model.joint(i).name for i in range(model.njnt)]
        joint_idx = {model.joint(name).id: i for i, name in enumerate(self.joint_names)}

        entries = []
        depths = [0]
        for i, bid in enumerate(body_ids[1:], 1):
            parent_bid = int(model.body_parentid[bid])
            p_local = local_idx[parent_bid]
            depths.append(depths[p_local] + 1)
            nj = int(model.body_jntnum[bid])
            jid = int(model.body_jntadr[bid])
            j_idx = joint_idx[jid] if nj == 1 else -1
            off = torch.as_tensor(model.body_pos[bid], dtype=torch.float32, device=self.device)
            rot = quat_to_mat(torch.as_tensor(model.body_quat[bid], dtype=torch.float32, device=self.device))
            axis = torch.as_tensor(
                model.jnt_axis[jid] if nj == 1 else [0.0, 0.0, 1.0],
                dtype=torch.float32,
                device=self.device,
            )
            anchor = torch.as_tensor(
                model.jnt_pos[jid] if nj == 1 else [0.0, 0.0, 0.0],
                dtype=torch.float32,
                device=self.device,
            )
            entries.append((p_local, j_idx, off, rot, axis, anchor))

        order = sorted(range(len(body_ids)), key=lambda idx: depths[idx])
        pos_in_order = {orig: new for new, orig in enumerate(order)}
        self.restore = [pos_in_order[i] for i in range(len(order))]
        self.levels = []
        for d in range(1, max(depths) + 1):
            level_entries = [entries[orig - 1] for orig in order if depths[orig] == d]
            parents, joints, offs, rots, axes, anchors = zip(*level_entries)
            self.levels.append(
                {
                    "parent": torch.tensor([pos_in_order[p] for p in parents], device=self.device),
                    "joint": torch.tensor([max(0, j) for j in joints], device=self.device),
                    "moving": torch.tensor([j >= 0 for j in joints], device=self.device),
                    "off": torch.stack(offs),
                    "rot": torch.stack(rots),
                    "axis": torch.stack(axes),
                    "anchor": torch.stack(anchors),
                }
            )

        # Resolve tip & pad sites onto their structural parent body (tactile2 has zero offset on link3/4).
        def _resolve_sites(site_names: tuple[str, ...]) -> tuple[list[int], torch.Tensor]:
            b_ids, offsets = [], []
            for sname in site_names:
                sid = model.site(sname).id
                s_body = int(model.site_bodyid[sid])
                s_pos = model.site_pos[sid].copy()
                while s_body not in local_idx:
                    s_pos = model.body_pos[s_body] + s_pos
                    s_body = int(model.body_parentid[s_body])
                b_ids.append(local_idx[s_body])
                offsets.append(s_pos)
            return b_ids, torch.as_tensor(np.array(offsets), dtype=torch.float32, device=self.device)

        self.tip_body_ids, self.tip_offsets = _resolve_sites(APEX_TIP_SITES)
        self.pad_body_ids, self.pad_offsets = _resolve_sites(APEX_PAD_SITES)
        self.pip_body_ids = [
            local_idx[model.body(name).id]
            for name in (
                "right_thumb_link3",
                "right_index_link2",
                "right_middle_link2",
                "right_ring_link2",
                "right_pinky_link2",
            )
        ]
        self.distal_body_ids = [
            local_idx[model.body(name).id]
            for name in (
                "right_thumb_link4",
                "right_index_link3",
                "right_middle_link3",
                "right_ring_link3",
                "right_pinky_link3",
            )
        ]
        self.cage_body_ids = [
            i
            for i, name in enumerate(self.body_names)
            if name == "right_palm_link" or name[-5:] in ("link1", "link2", "link3", "link4")
        ]

    def forward(self, q16: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute batched FK from 16 active joint angles ``[B, 16]``."""
        q21 = expand_active_to_21(q16)
        batch = q21.shape[:-1]
        p = q21.new_zeros(*batch, 1, 3)
        r = torch.eye(3, device=q21.device, dtype=q21.dtype).expand(*batch, 1, 3, 3)
        for lvl in self.levels:
            par = lvl["parent"]
            pp = p[..., par, :]
            rp = r[..., par, :, :]
            ang = q21[..., lvl["joint"]] * lvl["moving"]
            rr = axis_angle_to_mat(lvl["axis"], ang)
            ri = mm(mm(rp, lvl["rot"]), rr)
            local_p = lvl["off"] + mv(lvl["rot"], lvl["anchor"] - mv(rr, lvl["anchor"]))
            pi = pp + mv(rp, local_p)
            p = torch.cat((p, pi), dim=-2)
            r = torch.cat((r, ri), dim=-3)
        body_pos = p[..., self.restore, :]
        body_rot = r[..., self.restore, :, :]
        tip_pos = body_pos[..., self.tip_body_ids, :] + mv(body_rot[..., self.tip_body_ids, :, :], self.tip_offsets)
        pad_pos = body_pos[..., self.pad_body_ids, :] + mv(body_rot[..., self.pad_body_ids, :, :], self.pad_offsets)
        pip_pos = body_pos[..., self.pip_body_ids, :]
        distal_pos = body_pos[..., self.distal_body_ids, :]
        return {
            "body_pos": body_pos,
            "tip_pos": tip_pos,
            "pad_pos": pad_pos,
            "pip_pos": pip_pos,
            "distal_pos": distal_pos,
        }

    def forward_with_vel(self, q21: torch.Tensor, qd21: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute batched FK positions and palm-local velocities from 21-DoF ``q21, qd21``."""
        batch = q21.shape[:-1]
        p = q21.new_zeros(*batch, 1, 3)
        v = torch.zeros_like(p)
        w = torch.zeros_like(p)
        r = torch.eye(3, device=q21.device, dtype=q21.dtype).expand(*batch, 1, 3, 3)
        for lvl in self.levels:
            par = lvl["parent"]
            pp = p[..., par, :]
            rp = r[..., par, :, :]
            vp = v[..., par, :]
            wp = w[..., par, :]
            ang = q21[..., lvl["joint"]] * lvl["moving"]
            speed = qd21[..., lvl["joint"], None] * lvl["moving"].unsqueeze(-1)
            rr = axis_angle_to_mat(lvl["axis"], ang)
            base = mm(rp, lvl["rot"])
            ri = mm(base, rr)
            local_p = lvl["off"] + mv(lvl["rot"], lvl["anchor"] - mv(rr, lvl["anchor"]))
            pi = pp + mv(rp, local_p)
            joint_p = pp + mv(rp, lvl["off"] + mv(lvl["rot"], lvl["anchor"]))
            angular = mv(base, lvl["axis"]) * speed
            wi = wp + angular
            vi = (
                vp
                + torch.cross(wp, pi - pp, dim=-1)
                + torch.cross(angular, pi - joint_p, dim=-1)
            )
            p = torch.cat((p, pi), dim=-2)
            r = torch.cat((r, ri), dim=-3)
            v = torch.cat((v, vi), dim=-2)
            w = torch.cat((w, wi), dim=-2)

        body_pos = p[..., self.restore, :]
        body_rot = r[..., self.restore, :, :]
        body_vel = v[..., self.restore, :]
        body_angvel = w[..., self.restore, :]
        tip_off = mv(body_rot[..., self.tip_body_ids, :, :], self.tip_offsets)
        tip_pos = body_pos[..., self.tip_body_ids, :] + tip_off
        tip_vel = body_vel[..., self.tip_body_ids, :] + torch.cross(
            body_angvel[..., self.tip_body_ids, :], tip_off, dim=-1
        )
        return {
            "body_pos": body_pos,
            "body_rot": body_rot,
            "body_vel": body_vel,
            "body_angvel": body_angvel,
            "tip_pos": tip_pos,
            "tip_vel": tip_vel,
        }


def _quat_wxyz_to_mat_np(q: np.ndarray) -> np.ndarray:
    """Convert [..., 4] wxyz quaternion to [..., 3, 3] rotation matrix."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.empty((*q.shape[:-1], 3, 3), dtype=np.float32)
    out[..., 0, 0] = 1 - 2 * (y * y + z * z)
    out[..., 0, 1] = 2 * (x * y - w * z)
    out[..., 0, 2] = 2 * (x * z + w * y)
    out[..., 1, 0] = 2 * (x * y + w * z)
    out[..., 1, 1] = 1 - 2 * (x * x + z * z)
    out[..., 1, 2] = 2 * (y * z - w * x)
    out[..., 2, 0] = 2 * (x * z - w * y)
    out[..., 2, 1] = 2 * (y * z + w * x)
    out[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def _mat_to_quat_wxyz_np(R: np.ndarray) -> np.ndarray:
    """Convert [..., 3, 3] rotation matrix to [..., 4] continuous wxyz quaternion."""
    from scipy.spatial.transform import Rotation

    flat = R.reshape(-1, 3, 3)
    xyzw = Rotation.from_matrix(flat).as_quat()
    wxyz = np.concatenate((xyzw[:, 3:4], xyzw[:, :3]), axis=-1).astype(np.float32)
    for i in range(1, len(wxyz)):
        if np.dot(wxyz[i], wxyz[i - 1]) < 0.0:
            wxyz[i] = -wxyz[i]
    return wxyz.reshape(*R.shape[:-2], 4)


def _point_to_segment_distance(
    points: torch.Tensor,
    seg_center: torch.Tensor,
    seg_axis: torch.Tensor,
    half_len: float = 0.11,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance and nearest-point offset from ``points [T, K, 3]`` to pen segment ``[T, 3]``."""
    rel = points - seg_center.unsqueeze(1)
    proj = (rel * seg_axis.unsqueeze(1)).sum(dim=-1).clamp(-half_len, half_len)
    closest = seg_center.unsqueeze(1) + proj.unsqueeze(-1) * seg_axis.unsqueeze(1)
    diff = points - closest
    dist = torch.linalg.vector_norm(diff, dim=-1)
    return dist, diff


def retarget_wuji_clip_to_apex(
    clip_path: Path | str,
    *,
    fk: ApexHandFK | None = None,
    pen_radius: float = 0.00745,
    pen_half_len: float = 0.11,
    steps: int = 450,
    lr: float = 0.04,
    frame_dt: float = 0.02,
    device: str | torch.device = "cpu",
) -> PenSpinReference:
    """Object-centric retargeting of one Wuji pen-spin .npz clip to Rysen APEX."""
    path = Path(clip_path)
    dev = torch.device(device)
    if fk is None:
        fk = ApexHandFK(device=dev)

    with np.load(path, allow_pickle=False) as d:
        wrist_w = d["wrist_pose_w"].astype(np.float32)
        obj_w = d["object_pose_w"].astype(np.float32)
        link_w = d["link_pos_w"].astype(np.float32)
        lm_w = d["mediapipe_landmarks_w"].astype(np.float32) if "mediapipe_landmarks_w" in d else link_w

    T = obj_w.shape[0]
    R_w = _quat_wxyz_to_mat_np(wrist_w[:, 3:])
    R_o = _quat_wxyz_to_mat_np(obj_w[:, 3:])

    # Express Wuji pen & landmarks in Wuji palm frame, then rotate to APEX palm frame.
    obj_pos_wuji = np.einsum("tji,tj->ti", R_w, obj_w[:, :3] - wrist_w[:, :3])
    obj_rot_wuji = np.einsum("tji,tjk->tik", R_w, R_o)
    lm_wuji = np.einsum("tji,tnj->tni", R_w, lm_w - wrist_w[:, None, :3])
    link_wuji = np.einsum("tji,tnj->tni", R_w, link_w - wrist_w[:, None, :3])

    pen_pos_base = (R_WUJI_TO_APEX @ obj_pos_wuji.T).T + DEFAULT_PALM_SHIFT
    pen_rot_base = np.einsum("ij,tjk->tik", R_WUJI_TO_APEX, obj_rot_wuji)
    lm_apex = np.einsum("ij,tnj->tni", R_WUJI_TO_APEX, lm_wuji) + DEFAULT_PALM_SHIFT
    link_apex = np.einsum("ij,tnj->tni", R_WUJI_TO_APEX, link_wuji) + DEFAULT_PALM_SHIFT

    # Compute object-centric fingertip targets & contact flags from Wuji landmarks.
    tip_targets_np = lm_apex[:, WUJI_TIP_INDICES, :].copy()  # [T, 5, 3]
    pip_targets_np = lm_apex[:, WUJI_PIP_INDICES, :].copy()  # [T, 5, 3]
    pen_axis_np = pen_rot_base[:, :, 0]                      # +X shaft axis [T, 3]

    rel_tip = tip_targets_np - pen_pos_base[:, None, :]
    axial = np.sum(rel_tip * pen_axis_np[:, None, :], axis=-1)
    perp_vec = rel_tip - axial[:, :, None] * pen_axis_np[:, None, :]
    radial = np.linalg.norm(perp_vec, axis=-1)
    # Wuji mediapipe landmarks near the pen (radial < 25 mm and along shaft) indicate contact.
    contact_mask_np = ((radial < 0.025) & (np.abs(axial) < pen_half_len + 0.015)).astype(np.float32)

    # Pull contact fingertips gently onto the pen surface radius (pen_radius + 0.001 m).
    unit_perp = perp_vec / np.maximum(radial[:, :, None], 1e-6)
    desired_radial = np.where(contact_mask_np > 0.5, pen_radius + 0.0018, np.maximum(radial, pen_radius + 0.014))
    tip_targets_np = (
        pen_pos_base[:, None, :]
        + axial[:, :, None] * pen_axis_np[:, None, :]
        + desired_radial[:, :, None] * unit_perp
    ).astype(np.float32)

    # Batched PyTorch optimization over q_16 [T, 16] and a small per-clip palm offset [1, 3].
    lower = torch.as_tensor(APEX_ACTIVE_LOWER, dtype=torch.float32, device=dev)
    upper = torch.as_tensor(APEX_ACTIVE_UPPER, dtype=torch.float32, device=dev)
    nominal = torch.tensor(
        [
            1.05, 0.25, 0.45, 0.40,
            0.05, 0.70, 0.70,
            0.00, 0.75, 0.70,
            0.00, 0.70, 0.70,
            -0.05, 0.65, 0.65,
        ],
        dtype=torch.float32,
        device=dev,
    )

    q_logits = torch.zeros((T, 16), dtype=torch.float32, device=dev, requires_grad=True)
    with torch.no_grad():
        ratio = ((nominal - lower) / (upper - lower).clamp_min(1e-5)).clamp(0.05, 0.95)
        q_logits.copy_(torch.log(ratio / (1.0 - ratio)))
    delta_shift = torch.zeros((1, 3), dtype=torch.float32, device=dev, requires_grad=True)
    delta_pen_t = torch.zeros((T, 3), dtype=torch.float32, device=dev, requires_grad=True)

    pen_pos_t = torch.as_tensor(pen_pos_base, dtype=torch.float32, device=dev)
    pen_axis_t = torch.as_tensor(pen_axis_np, dtype=torch.float32, device=dev)
    tip_tgt_t = torch.as_tensor(tip_targets_np, dtype=torch.float32, device=dev)
    pip_tgt_t = torch.as_tensor(pip_targets_np, dtype=torch.float32, device=dev)
    contact_w_t = torch.as_tensor(contact_mask_np, dtype=torch.float32, device=dev)

    opt = torch.optim.Adam([q_logits, delta_shift, delta_pen_t], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        q16 = lower + (upper - lower) * torch.sigmoid(q_logits)
        shift = delta_shift.clamp(-0.030, 0.030)
        pen_off = delta_pen_t.clamp(-0.015, 0.015)
        shifted_pen = pen_pos_t + shift + pen_off
        shifted_tip = tip_tgt_t + shift.unsqueeze(1)
        shifted_pip = pip_tgt_t + shift.unsqueeze(1)

        out = fk.forward(q16)
        pad_pos = out["pad_pos"]
        tip_pos = out["tip_pos"]
        pip_pos = out["pip_pos"]
        distal_pos = out["distal_pos"]

        # 1. Fingertip / pad tracking (extra emphasis on active contact fingers).
        weights = 1.0 + 2.5 * contact_w_t
        loss_finger = (weights * (pad_pos - shifted_tip).square().sum(dim=-1)).mean()
        loss_pip = 0.25 * (pip_pos - shifted_pip).square().sum(dim=-1).mean()

        # 2. Contact surface distance for contacting fingers.
        pad_dist, _ = _point_to_segment_distance(pad_pos, shifted_pen, pen_axis_t, pen_half_len)
        target_surface = pen_radius + 0.0018
        loss_contact = (contact_w_t * (pad_dist - target_surface).square()).mean()

        # 3. Capsule centerline penetration avoidance along pip -> distal -> tip.
        mid_distal = 0.5 * (distal_pos + tip_pos)
        mid_prox = 0.5 * (pip_pos + distal_pos)
        centerline_pts = torch.cat((pip_pos, mid_prox, distal_pos, mid_distal, tip_pos), dim=1)
        cl_dist, _ = _point_to_segment_distance(centerline_pts, shifted_pen, pen_axis_t, pen_half_len + 0.015)
        # Proximal/middle APEX phalanges have ~10-11 mm half-thickness + 7.45 mm pen radius.
        clear_cl = F.relu((pen_radius + 0.0110) - cl_dist).square().mean()
        clear_pad = F.relu((pen_radius + 0.0015) - pad_dist).square().mean()
        loss_pen = clear_cl + 0.5 * clear_pad

        # 4. Temporal smoothness.
        vel = q16[1:] - q16[:-1]
        acc = q16[2:] - 2.0 * q16[1:-1] + q16[:-2]
        pen_vel = pen_off[1:] - pen_off[:-1]
        loss_smooth = vel.square().mean() + 0.5 * acc.square().mean() + 20.0 * pen_vel.square().mean()

        # 5. Joint posture regularization + small shift/offset reg.
        loss_reg = (
            0.02 * (q16 - nominal).square().mean()
            + 0.2 * delta_shift.square().mean()
            + 5.0 * delta_pen_t.square().mean()
        )

        loss = (
            100.0 * loss_finger
            + 25.0 * loss_pip
            + 120.0 * loss_contact
            + 3000.0 * loss_pen
            + 8.0 * loss_smooth
            + loss_reg
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        q16_final = (lower + (upper - lower) * torch.sigmoid(q_logits)).cpu().numpy().astype(np.float32)
        shift_np = delta_shift.clamp(-0.030, 0.030).squeeze(0).cpu().numpy().astype(np.float32)
        pen_off_np = delta_pen_t.clamp(-0.015, 0.015).cpu().numpy().astype(np.float32)
        fk_out = fk.forward(torch.from_numpy(q16_final).to(dev))
        pad_final = fk_out["pad_pos"].cpu().numpy().astype(np.float32)
        link_final = fk_out["body_pos"].cpu().numpy().astype(np.float32)

    pen_pos_final = (pen_pos_base + shift_np + pen_off_np).astype(np.float32)
    pen_quat_final = _mat_to_quat_wxyz_np(pen_rot_base)
    q21_final = expand_active_to_21(q16_final)

    # Finite-difference velocities at 50 Hz.
    hand_qvel = np.gradient(q21_final, frame_dt, axis=0).astype(np.float32)
    pen_linvel = np.gradient(pen_pos_final, frame_dt, axis=0).astype(np.float32)
    pen_angvel = np.zeros_like(pen_linvel)
    for t in range(T - 1):
        dR = pen_rot_base[t + 1] @ pen_rot_base[t].T
        skew = 0.5 * (dR - dR.T)
        w_vec = np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float32)
        sin_a = float(np.linalg.norm(w_vec))
        cos_a = float(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))
        ang = float(np.arctan2(sin_a, cos_a))
        pen_angvel[t] = (w_vec / max(sin_a, 1e-8)) * (ang / frame_dt)
    pen_angvel[-1] = pen_angvel[-2]

    time_arr = (np.arange(T, dtype=np.float32) * frame_dt).astype(np.float32)
    phase_arr = np.linspace(0.0, 1.0, T, dtype=np.float32)
    return PenSpinReference(
        time=time_arr,
        phase=phase_arr,
        hand_qpos=q21_final,
        hand_qvel=hand_qvel,
        hand_ctrl=q16_final,
        pen_pos=pen_pos_final,
        pen_quat=pen_quat_final,
        pen_linvel=pen_linvel,
        pen_angvel=pen_angvel,
        fingertip_pos=pad_final,
        contact_mask=contact_mask_np,
        link_pos=link_final,
        frame_dt=frame_dt,
        clip_id=f"{path.parent.name}/{path.stem}",
        group_id=path.parent.name,
    )
