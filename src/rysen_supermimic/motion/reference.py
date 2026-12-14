"""Unified Reference Motion data structures for Rysen APEX manipulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..assets.hand import APEX_ACTIVE_JOINTS, APEX_ALL_JOINTS, expand_active_to_21, extract_active_16


@dataclass
class PenSpinReference:
    """Canonical Rysen APEX pen-spin reference trajectory (50 Hz, palm-local object/tips)."""

    time: np.ndarray             # [T]
    phase: np.ndarray            # [T] in [0, 1]
    hand_qpos: np.ndarray        # [T, 21] canonical ALL_HAND_JOINTS
    hand_qvel: np.ndarray        # [T, 21]
    hand_ctrl: np.ndarray        # [T, 16] active joints
    pen_pos: np.ndarray          # [T, 3] palm-local pen position
    pen_quat: np.ndarray         # [T, 4] palm-local pen quaternion (wxyz)
    pen_linvel: np.ndarray       # [T, 3] palm-local pen linear velocity
    pen_angvel: np.ndarray       # [T, 3] palm-local pen angular velocity
    fingertip_pos: np.ndarray    # [T, 5, 3] palm-local fingertip sites
    contact_mask: np.ndarray     # [T, 5] binary/soft finger-pen contact flags
    link_pos: np.ndarray | None = None  # [T, L, 3] palm-local hand link positions
    frame_dt: float = 0.02
    clip_id: str = ""
    group_id: str = ""

    def validate(self) -> None:
        t = self.time.shape[0]
        if t < 2:
            raise ValueError(f"Reference trajectory too short: T={t}")
        checks = {
            "time": (self.time, (t,)),
            "phase": (self.phase, (t,)),
            "hand_qpos": (self.hand_qpos, (t, len(APEX_ALL_JOINTS))),
            "hand_qvel": (self.hand_qvel, (t, len(APEX_ALL_JOINTS))),
            "hand_ctrl": (self.hand_ctrl, (t, len(APEX_ACTIVE_JOINTS))),
            "pen_pos": (self.pen_pos, (t, 3)),
            "pen_quat": (self.pen_quat, (t, 4)),
            "pen_linvel": (self.pen_linvel, (t, 3)),
            "pen_angvel": (self.pen_angvel, (t, 3)),
            "fingertip_pos": (self.fingertip_pos, (t, 5, 3)),
            "contact_mask": (self.contact_mask, (t, 5)),
        }
        for name, (arr, shape) in checks.items():
            if arr.shape != shape:
                raise ValueError(f"{name} shape mismatch: expected {shape}, got {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
        # Verify 21-DoF coupling consistency against 16-DoF active ctrl/qpos.
        q16 = extract_active_16(self.hand_qpos)
        expected_q21 = expand_active_to_21(q16)
        if np.max(np.abs(expected_q21 - self.hand_qpos)) > 1e-3:
            raise ValueError("hand_qpos violates canonical 21-DoF Apex joint coupling")

    def save_npz(self, path: Path | str) -> Path:
        self.validate()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "time": self.time.astype(np.float32),
            "phase": self.phase.astype(np.float32),
            "hand_qpos": self.hand_qpos.astype(np.float32),
            "hand_qvel": self.hand_qvel.astype(np.float32),
            "hand_ctrl": self.hand_ctrl.astype(np.float32),
            "pen_pos": self.pen_pos.astype(np.float32),
            "pen_quat": self.pen_quat.astype(np.float32),
            "pen_linvel": self.pen_linvel.astype(np.float32),
            "pen_angvel": self.pen_angvel.astype(np.float32),
            "fingertip_pos": self.fingertip_pos.astype(np.float32),
            "contact_mask": self.contact_mask.astype(np.float32),
            "frame_dt": np.array([self.frame_dt], dtype=np.float32),
            "clip_id": np.array([self.clip_id]),
            "group_id": np.array([self.group_id]),
        }
        if self.link_pos is not None:
            payload["link_pos"] = self.link_pos.astype(np.float32)
        np.savez_compressed(out, **payload)
        return out

    @classmethod
    def load_npz(cls, path: Path | str) -> PenSpinReference:
        p = Path(path)
        with np.load(p, allow_pickle=False) as d:
            ref = cls(
                time=d["time"].astype(np.float32),
                phase=d["phase"].astype(np.float32),
                hand_qpos=d["hand_qpos"].astype(np.float32),
                hand_qvel=d["hand_qvel"].astype(np.float32),
                hand_ctrl=d["hand_ctrl"].astype(np.float32),
                pen_pos=d["pen_pos"].astype(np.float32),
                pen_quat=d["pen_quat"].astype(np.float32),
                pen_linvel=d["pen_linvel"].astype(np.float32),
                pen_angvel=d["pen_angvel"].astype(np.float32),
                fingertip_pos=d["fingertip_pos"].astype(np.float32),
                contact_mask=d["contact_mask"].astype(np.float32),
                link_pos=d["link_pos"].astype(np.float32) if "link_pos" in d else None,
                frame_dt=float(d["frame_dt"][0]) if "frame_dt" in d else 0.02,
                clip_id=str(d["clip_id"][0]) if "clip_id" in d else p.stem,
                group_id=str(d["group_id"][0]) if "group_id" in d else p.parent.name,
            )
        ref.validate()
        return ref
