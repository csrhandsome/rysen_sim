"""Joint order and nominal placement shared by the two simulators and SDK."""

import numpy as np

JOINTS = tuple(
    f"{finger}_j{index}"
    for finger, count in (("thumb", 4), ("index", 3), ("middle", 3), ("ring", 3), ("pinky", 3))
    for index in range(count)
)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
APEX_ACTIVE_JOINTS = tuple(f"right_{joint}" for joint in JOINTS)
APEX_COUPLED_JOINTS = (
    "right_thumb_j4",
    "right_index_j3",
    "right_middle_j3",
    "right_ring_j3",
    "right_pinky_j3",
)
APEX_ALL_JOINTS = (
    "right_thumb_j0",
    "right_thumb_j1",
    "right_thumb_j2",
    "right_thumb_j3",
    "right_thumb_j4",
    "right_index_j0",
    "right_index_j1",
    "right_index_j2",
    "right_index_j3",
    "right_middle_j0",
    "right_middle_j1",
    "right_middle_j2",
    "right_middle_j3",
    "right_ring_j0",
    "right_ring_j1",
    "right_ring_j2",
    "right_ring_j3",
    "right_pinky_j0",
    "right_pinky_j1",
    "right_pinky_j2",
    "right_pinky_j3",
)
APEX_COUPLING_PAIRS = (
    ("right_thumb_j3", "right_thumb_j4"),
    ("right_index_j2", "right_index_j3"),
    ("right_middle_j2", "right_middle_j3"),
    ("right_ring_j2", "right_ring_j3"),
    ("right_pinky_j2", "right_pinky_j3"),
)
APEX_PULL_ONLY_JOINTS = (
    "right_thumb_j3",
    "right_index_j2",
    "right_middle_j2",
    "right_ring_j2",
    "right_pinky_j2",
)
APEX_HAND_LINK_NAMES = (
    "right_palm_link",
    "right_thumb_link0",
    "right_thumb_link1",
    "right_thumb_link2",
    "right_thumb_link3",
    "right_thumb_link4",
    "right_index_link0",
    "right_index_link1",
    "right_index_link2",
    "right_index_link3",
    "right_middle_link0",
    "right_middle_link1",
    "right_middle_link2",
    "right_middle_link3",
    "right_ring_link0",
    "right_ring_link1",
    "right_ring_link2",
    "right_ring_link3",
    "right_pinky_link0",
    "right_pinky_link1",
    "right_pinky_link2",
    "right_pinky_link3",
)
APEX_TIP_SITES = tuple(f"right_{finger}_tip" for finger in FINGERS)
APEX_PAD_SITES = tuple(f"right_{finger}_pad" for finger in FINGERS)
APEX_TACTILE_PAD_BODIES = ("right_palm_tactile",) + tuple(
    f"right_{finger}_tactile{idx}" for finger in FINGERS for idx in range(3)
)

# Verified limits in APEX_ACTIVE_JOINTS order from official MJCF.
APEX_ACTIVE_LOWER = np.array(
    [
        0.0000, -0.1745, 0.0000, -0.3490,
        -0.4363, -0.3490, -0.0872,
        -0.4363, -0.3490, -0.0872,
        -0.4363, -0.3490, -0.0872,
        -0.4363, -0.3490, -0.0872,
    ],
    dtype=np.float32,
)
APEX_ACTIVE_UPPER = np.array(
    [
        1.5707, 1.0471, 1.3960, 1.3960,
        0.4363, 1.5707, 1.7453,
        0.4363, 1.5707, 1.7453,
        0.4363, 1.5707, 1.7453,
        0.4363, 1.5707, 1.7453,
    ],
    dtype=np.float32,
)

# Indices in APEX_ALL_JOINTS corresponding to APEX_ACTIVE_JOINTS and coupled mimics.
_ALL_IDX = {name: i for i, name in enumerate(APEX_ALL_JOINTS)}
ACTIVE_IN_ALL_INDICES = tuple(_ALL_IDX[name] for name in APEX_ACTIVE_JOINTS)
COUPLED_SRC_IN_ACTIVE = tuple(APEX_ACTIVE_JOINTS.index(src) for src, _ in APEX_COUPLING_PAIRS)
COUPLED_DST_IN_ALL = tuple(_ALL_IDX[dst] for _, dst in APEX_COUPLING_PAIRS)

PALM_ORIGIN = (0.0, 0.0, 0.35)
# Local +X (palm normal) -> world +Z (up), local +Z (fingers) -> world +X, local +Y -> world -Y.
PALM_QUAT = (0.0, 2**-0.5, 0.0, 2**-0.5)
GRASP_TARGET = (
    1.15, 0.25, 0.45, 0.45,  # thumb
    0.05, 0.70, 0.85,        # index
    0.00, 0.70, 0.85,        # middle
    0.00, 0.70, 0.85,        # ring
    -0.05, 0.70, 0.85,       # pinky
)


def cube_start(edge):
    return (0.110, -0.008, PALM_ORIGIN[2] + 0.032 + edge / 2)


def expand_active_to_21(q16):
    """Expand 16 active joint values into 21-DoF canonical order obeying 1:1 couplings."""
    if hasattr(q16, "shape") and not isinstance(q16, np.ndarray):
        import torch

        out = q16.new_zeros((*q16.shape[:-1], len(APEX_ALL_JOINTS)))
        out[..., ACTIVE_IN_ALL_INDICES] = q16
        out[..., COUPLED_DST_IN_ALL] = q16[..., COUPLED_SRC_IN_ACTIVE]
        return out
    arr = np.asarray(q16, dtype=np.float32)
    out = np.zeros((*arr.shape[:-1], len(APEX_ALL_JOINTS)), dtype=arr.dtype)
    out[..., ACTIVE_IN_ALL_INDICES] = arr
    out[..., COUPLED_DST_IN_ALL] = arr[..., COUPLED_SRC_IN_ACTIVE]
    return out


def extract_active_16(q21):
    """Extract 16 active joint values from 21-DoF canonical order."""
    return q21[..., ACTIVE_IN_ALL_INDICES]
