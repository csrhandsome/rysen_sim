"""Rysen APEX hand grasp templates, contact keypoints, and skeleton geometry."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..assets.apex_hand import APEX_FINGER_JOINTS, get_apex_hand_spec


@dataclass(frozen=True)
class ApexTemplate:
    """Hand template in right_palm_link local frame compatible with Dexonomy matching."""

    name: str
    finger_qpos: np.ndarray  # [16] in APEX_FINGER_JOINTS order
    hand_cpn_h: np.ndarray  # [N, 6] contact pos + outward normal (into object) in palm frame
    hand_cbody: tuple[str, ...]  # body names matching hand_cpn_h
    required_cbody: tuple[tuple[str, ...], ...]
    hand_skt_h: np.ndarray  # [M, 6] skeleton line segments (start, end) in palm frame


# Joint angles for diverse Rysen APEX grasp archetypes:
# - apex_pinch_wide: 4/5-finger precision pinch for ~6-12cm objects (Camera, Mug, Bowl)
# - apex_pinch_tight: tighter 4-finger precision pinch for ~4-6cm objects (Cube)
# - apex_power_wrap: palm + 5-finger wrap for curved/tall objects (Mug, Bottle, Bowl)
_TEMPLATE_SPECS: dict[str, dict[str, object]] = {
    "apex_pinch_tight": {
        "joints": {
            "right_thumb_j0": 1.48,
            "right_thumb_j1": 0.55,
            "right_thumb_j2": 0.45,
            "right_thumb_j3": 0.70,
            "right_index_j0": 0.05,
            "right_index_j1": 1.15,
            "right_index_j2": 1.15,
            "right_middle_j0": 0.0,
            "right_middle_j1": 1.15,
            "right_middle_j2": 1.15,
            "right_ring_j0": -0.05,
            "right_ring_j1": 0.25,
            "right_ring_j2": 0.25,
            "right_pinky_j0": -0.10,
            "right_pinky_j1": 0.25,
            "right_pinky_j2": 0.25,
        },
        "bodies": (
            "right_thumb_link4",
            "right_index_link3",
            "right_middle_link3",
        ),
        "required": (
            ("right_thumb_link4",),
            ("right_index_link3", "right_middle_link3"),
        ),
    },
    "apex_pinch_wide": {
        "joints": {
            "right_thumb_j0": 1.45,
            "right_thumb_j1": 0.25,
            "right_thumb_j2": 0.15,
            "right_thumb_j3": 0.35,
            "right_index_j0": 0.12,
            "right_index_j1": 0.72,
            "right_index_j2": 0.72,
            "right_middle_j0": 0.0,
            "right_middle_j1": 0.72,
            "right_middle_j2": 0.72,
            "right_ring_j0": -0.08,
            "right_ring_j1": 0.72,
            "right_ring_j2": 0.72,
            "right_pinky_j0": -0.15,
            "right_pinky_j1": 0.72,
            "right_pinky_j2": 0.72,
        },
        "bodies": (
            "right_thumb_link4",
            "right_index_link3",
            "right_middle_link3",
            "right_ring_link3",
            "right_pinky_link3",
        ),
        "required": (
            ("right_thumb_link4",),
            ("right_index_link3", "right_middle_link3", "right_ring_link3", "right_pinky_link3"),
        ),
    },
    "apex_power_wrap": {
        "joints": {
            "right_thumb_j0": 1.45,
            "right_thumb_j1": 0.38,
            "right_thumb_j2": 0.30,
            "right_thumb_j3": 0.50,
            "right_index_j0": 0.08,
            "right_index_j1": 0.90,
            "right_index_j2": 0.85,
            "right_middle_j0": 0.0,
            "right_middle_j1": 0.90,
            "right_middle_j2": 0.85,
            "right_ring_j0": -0.05,
            "right_ring_j1": 0.90,
            "right_ring_j2": 0.85,
            "right_pinky_j0": -0.12,
            "right_pinky_j1": 0.90,
            "right_pinky_j2": 0.85,
        },
        "bodies": (
            "right_palm_link",
            "right_thumb_link4",
            "right_index_link3",
            "right_middle_link3",
            "right_ring_link3",
            "right_pinky_link3",
        ),
        "required": (
            ("right_thumb_link4",),
            ("right_index_link3", "right_middle_link3", "right_ring_link3"),
        ),
    },
}

# Palmar contact point & outward-pushing normal in each body's local frame
_LOCAL_CONTACT: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "right_palm_link": (
        np.array([0.028, 0.0, 0.080], dtype=np.float32),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    ),
    "right_thumb_link4": (
        np.array([0.018, 0.008, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    ),
    "right_index_link3": (
        np.array([0.016, 0.006, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    ),
    "right_middle_link3": (
        np.array([0.016, 0.006, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    ),
    "right_ring_link3": (
        np.array([0.016, 0.006, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    ),
    "right_pinky_link3": (
        np.array([0.016, 0.006, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    ),
}

# Phalanx and palm skeleton segments in palm frame for Warp collision & table clearance checks.
_SKELETON_LINKS: tuple[tuple[str, str], ...] = (
    ("right_palm_link", "right_index_link0"),
    ("right_palm_link", "right_middle_link0"),
    ("right_palm_link", "right_pinky_link0"),
    ("right_palm_link", "right_thumb_link0"),
    ("right_thumb_link0", "right_thumb_link2"),
    ("right_thumb_link2", "right_thumb_link3"),
    ("right_thumb_link3", "right_thumb_link4"),
    ("right_index_link1", "right_index_link2"),
    ("right_index_link2", "right_index_link3"),
    ("right_middle_link1", "right_middle_link2"),
    ("right_middle_link2", "right_middle_link3"),
    ("right_ring_link1", "right_ring_link2"),
    ("right_ring_link2", "right_ring_link3"),
    ("right_pinky_link1", "right_pinky_link2"),
    ("right_pinky_link2", "right_pinky_link3"),
)


def build_apex_template(name: str) -> ApexTemplate:
    """Build an ApexTemplate with exact FK contact points, normals, and skeleton."""
    if name not in _TEMPLATE_SPECS:
        raise ValueError(f"Unknown template '{name}'; available: {sorted(_TEMPLATE_SPECS)}")
    cfg = _TEMPLATE_SPECS[name]
    joint_map: dict[str, float] = cfg["joints"]  # type: ignore[assignment]
    bodies: tuple[str, ...] = cfg["bodies"]  # type: ignore[assignment]
    required: tuple[tuple[str, ...], ...] = cfg["required"]  # type: ignore[assignment]

    spec = get_apex_hand_spec(tactiles=False, wrist_dof=False)
    model = spec.compile()
    data = mujoco.MjData(model)

    finger_qpos = np.zeros(len(APEX_FINGER_JOINTS), dtype=np.float32)
    for idx, jname in enumerate(APEX_FINGER_JOINTS):
        val = float(joint_map.get(jname, 0.0))
        jid = model.joint(jname).id
        lo, hi = model.jnt_range[jid]
        val = float(np.clip(val, lo, hi))
        finger_qpos[idx] = val
        data.qpos[model.jnt_qposadr[jid]] = val

    mujoco.mj_forward(model, data)

    cpn_list = []
    for bname in bodies:
        bid = model.body(bname).id
        rot = data.xmat[bid].reshape(3, 3)
        pos = data.xpos[bid]
        local_p, local_n = _LOCAL_CONTACT[bname]
        p_h = rot @ local_p + pos
        n_h = rot @ local_n
        n_h = n_h / max(1e-8, float(np.linalg.norm(n_h)))
        cpn_list.append(np.concatenate([p_h, n_h]).astype(np.float32))

    skt_list = []
    # Add palm base & wrist clearance points plus finger phalanx segments
    palm_pts = [
        np.array([0.0, -0.035, 0.01, 0.0, 0.035, 0.01], dtype=np.float32),
        np.array([0.0, -0.035, 0.08, 0.0, 0.035, 0.08], dtype=np.float32),
    ]
    skt_list.extend(palm_pts)
    for b1, b2 in _SKELETON_LINKS:
        p1 = data.xpos[model.body(b1).id].astype(np.float32)
        p2 = data.xpos[model.body(b2).id].astype(np.float32)
        skt_list.append(np.concatenate([p1, p2]))
    # Extend distal tips slightly so fingertip collision is also checked
    for tip_body in (
        "right_thumb_link4",
        "right_index_link3",
        "right_middle_link3",
        "right_ring_link3",
        "right_pinky_link3",
    ):
        bid = model.body(tip_body).id
        p0 = data.xpos[bid].astype(np.float32)
        p1 = (p0 + data.xmat[bid].reshape(3, 3) @ np.array([0.020, 0.0, 0.0])).astype(np.float32)
        skt_list.append(np.concatenate([p0, p1]))

    return ApexTemplate(
        name=name,
        finger_qpos=finger_qpos,
        hand_cpn_h=np.stack(cpn_list, axis=0),
        hand_cbody=bodies,
        required_cbody=required,
        hand_skt_h=np.stack(skt_list, axis=0),
    )


def list_apex_templates() -> tuple[str, ...]:
    return tuple(_TEMPLATE_SPECS.keys())
