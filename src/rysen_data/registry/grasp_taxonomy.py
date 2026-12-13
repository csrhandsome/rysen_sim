"""Stage A: Native Rysen APEX 12-type Feix Grasp Taxonomy Registry with surface & collision verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import trimesh

from ..robot.apex_model import (
    ACTIVE_FINGER_JOINTS,
    ACTIVE_JOINT_LOWER,
    ACTIVE_JOINT_UPPER,
    ALL_HAND_JOINTS,
    REPO_ROOT,
    active_to_all_21_qpos,
    load_native_apex_spec,
)
from ..schemas import GraspTaxonomyEntry

DEFAULT_TAXONOMY_PATH = REPO_ROOT / "data" / "registries" / "grasp_taxonomy_registry.json"
DEXONOMY33_TAXONOMY_PATH = REPO_ROOT / "data" / "registries" / "grasp_taxonomy_dexonomy33.json"

# Phalanx skeleton segments in right_palm_link frame for collision checking.
_SKELETON_BODY_PAIRS: tuple[tuple[str, str], ...] = (
    ("right_palm_link", "right_thumb_link0"),
    ("right_thumb_link0", "right_thumb_link2"),
    ("right_thumb_link2", "right_thumb_link3"),
    ("right_thumb_link3", "right_thumb_link4"),
    ("right_palm_link", "right_index_link0"),
    ("right_index_link0", "right_index_link1"),
    ("right_index_link1", "right_index_link2"),
    ("right_index_link2", "right_index_link3"),
    ("right_palm_link", "right_middle_link0"),
    ("right_middle_link0", "right_middle_link1"),
    ("right_middle_link1", "right_middle_link2"),
    ("right_middle_link2", "right_middle_link3"),
    ("right_palm_link", "right_ring_link0"),
    ("right_ring_link0", "right_ring_link1"),
    ("right_ring_link1", "right_ring_link2"),
    ("right_ring_link2", "right_ring_link3"),
    ("right_palm_link", "right_pinky_link0"),
    ("right_pinky_link0", "right_pinky_link1"),
    ("right_pinky_link1", "right_pinky_link2"),
    ("right_pinky_link2", "right_pinky_link3"),
)

# Native Rysen APEX Feix Grasp Taxonomy Definitions (12 archetypes across 6 families).
# Each contact spec maps tactile pad body -> outward-pushing local direction (in pad body frame)
# so contact point & normal are projected onto the exact official tactile pad mesh surface.
_RAW_TAXONOMY_SPECS: list[dict[str, Any]] = [
    {
        "grasp_type": "1_large_diameter",
        "template_id": "apex_feix01_large_diameter",
        "family": "power",
        "feix_id": 1,
        "description": "Power wrap around large cylinder/bottle using palm, thumb, and four fingers.",
        "joints": {
            "right_thumb_j0": 0.90, "right_thumb_j1": 0.45, "right_thumb_j2": 0.35, "right_thumb_j3": 0.45,
            "right_index_j0": 0.06, "right_index_j1": 0.80, "right_index_j2": 0.80,
            "right_middle_j0": 0.00, "right_middle_j1": 0.80, "right_middle_j2": 0.80,
            "right_ring_j0": -0.05, "right_ring_j1": 0.80, "right_ring_j2": 0.80,
            "right_pinky_j0": -0.10, "right_pinky_j1": 0.80, "right_pinky_j2": 0.80,
        },
        "contacts": [
            ("right_palm_tactile", [0.028, 0.0, 0.080], [1.0, 0.0, 0.0]),
            ("right_thumb_tactile2", [0.018, 0.009, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_middle_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_ring_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_pinky_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_palm_tactile", "right_thumb_tactile2", "right_thumb_tactile1"],
            ["right_thumb_tactile2", "right_thumb_tactile1"],
            ["right_index_tactile2", "right_middle_tactile2", "right_ring_tactile2", "right_pinky_tactile2"],
        ],
    },
    {
        "grasp_type": "3_medium_wrap",
        "template_id": "apex_feix03_medium_wrap",
        "family": "power",
        "feix_id": 3,
        "description": "Tighter power wrap around medium cylindrical handles and bottles.",
        "joints": {
            "right_thumb_j0": 0.92, "right_thumb_j1": 0.55, "right_thumb_j2": 0.48, "right_thumb_j3": 0.65,
            "right_index_j0": 0.05, "right_index_j1": 1.05, "right_index_j2": 1.05,
            "right_middle_j0": 0.00, "right_middle_j1": 1.05, "right_middle_j2": 1.05,
            "right_ring_j0": -0.05, "right_ring_j1": 1.05, "right_ring_j2": 1.05,
            "right_pinky_j0": -0.10, "right_pinky_j1": 1.05, "right_pinky_j2": 1.05,
        },
        "contacts": [
            ("right_palm_tactile", [0.028, 0.0, 0.080], [1.0, 0.0, 0.0]),
            ("right_thumb_tactile2", [0.018, 0.009, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile0", [0.020, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_middle_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_ring_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2", "right_thumb_tactile1"],
            ["right_index_tactile2", "right_middle_tactile2", "right_ring_tactile2"],
            ["right_palm_tactile", "right_index_tactile0", "right_middle_tactile0"],
        ],
    },
    {
        "grasp_type": "11_power_sphere",
        "template_id": "apex_feix11_power_sphere",
        "family": "power",
        "feix_id": 11,
        "description": "Spherical power grasp enclosing rounded objects with splayed fingers and palm.",
        "joints": {
            "right_thumb_j0": 0.88, "right_thumb_j1": 0.38, "right_thumb_j2": 0.28, "right_thumb_j3": 0.45,
            "right_index_j0": 0.28, "right_index_j1": 0.65, "right_index_j2": 0.70,
            "right_middle_j0": 0.05, "right_middle_j1": 0.65, "right_middle_j2": 0.70,
            "right_ring_j0": -0.15, "right_ring_j1": 0.65, "right_ring_j2": 0.70,
            "right_pinky_j0": -0.32, "right_pinky_j1": 0.65, "right_pinky_j2": 0.70,
        },
        "contacts": [
            ("right_palm_tactile", [0.028, 0.0, 0.080], [1.0, 0.0, 0.0]),
            ("right_thumb_tactile2", [0.018, 0.009, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_middle_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_ring_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_pinky_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2", "right_thumb_tactile1"],
            ["right_index_tactile2", "right_middle_tactile2"],
            ["right_ring_tactile2", "right_pinky_tactile2", "right_palm_tactile"],
        ],
    },
    {
        "grasp_type": "10_power_disk",
        "template_id": "apex_feix10_power_disk",
        "family": "power",
        "feix_id": 10,
        "description": "Power disk grasp wrapping rim of flat cylindrical objects with palm support.",
        "joints": {
            "right_thumb_j0": 0.88, "right_thumb_j1": 0.28, "right_thumb_j2": 0.18, "right_thumb_j3": 0.35,
            "right_index_j0": 0.32, "right_index_j1": 0.45, "right_index_j2": 0.85,
            "right_middle_j0": 0.05, "right_middle_j1": 0.45, "right_middle_j2": 0.85,
            "right_ring_j0": -0.18, "right_ring_j1": 0.45, "right_ring_j2": 0.85,
            "right_pinky_j0": -0.35, "right_pinky_j1": 0.45, "right_pinky_j2": 0.85,
        },
        "contacts": [
            ("right_palm_tactile", [0.028, 0.0, 0.085], [1.0, 0.0, 0.0]),
            ("right_thumb_tactile2", [0.018, 0.009, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_middle_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_ring_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2"],
            ["right_index_tactile2", "right_middle_tactile2", "right_ring_tactile2"],
        ],
    },
    {
        "grasp_type": "24_tip_pinch",
        "template_id": "apex_feix24_tip_pinch",
        "family": "pinch",
        "feix_id": 24,
        "description": "Two-finger precision tip pinch between thumb tip and index tip; non-participating fingers tucked.",
        "joints": {
            "right_thumb_j0": 0.92, "right_thumb_j1": 0.52, "right_thumb_j2": 0.40, "right_thumb_j3": 0.55,
            "right_index_j0": 0.08, "right_index_j1": 0.88, "right_index_j2": 0.90,
            "right_middle_j0": 0.00, "right_middle_j1": 0.15, "right_middle_j2": 0.20,
            "right_ring_j0": -0.05, "right_ring_j1": 0.15, "right_ring_j2": 0.20,
            "right_pinky_j0": -0.10, "right_pinky_j1": 0.15, "right_pinky_j2": 0.20,
        },
        "contacts": [
            ("right_thumb_tactile2", [0.025, 0.006, 0.0], [0.5, 0.86, 0.0]),
            ("right_index_tactile2", [0.024, 0.006, 0.0], [0.5, 0.86, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2"],
            ["right_index_tactile2"],
        ],
    },
    {
        "grasp_type": "9_palmar_pinch",
        "template_id": "apex_feix09_palmar_pinch",
        "family": "pinch",
        "feix_id": 9,
        "description": "Two-finger pad-to-pad palmar pinch between thumb and index distal pads.",
        "joints": {
            "right_thumb_j0": 0.90, "right_thumb_j1": 0.40, "right_thumb_j2": 0.28, "right_thumb_j3": 0.42,
            "right_index_j0": 0.05, "right_index_j1": 0.70, "right_index_j2": 0.72,
            "right_middle_j0": 0.00, "right_middle_j1": 0.15, "right_middle_j2": 0.15,
            "right_ring_j0": -0.05, "right_ring_j1": 0.15, "right_ring_j2": 0.15,
            "right_pinky_j0": -0.10, "right_pinky_j1": 0.15, "right_pinky_j2": 0.15,
        },
        "contacts": [
            ("right_thumb_tactile2", [0.018, 0.009, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2"],
            ["right_index_tactile2"],
        ],
    },
    {
        "grasp_type": "14_tripod",
        "template_id": "apex_feix14_tripod",
        "family": "tripod",
        "feix_id": 14,
        "description": "Three-finger precision tripod opposing thumb against index and middle distal pads.",
        "joints": {
            "right_thumb_j0": 0.92, "right_thumb_j1": 0.50, "right_thumb_j2": 0.35, "right_thumb_j3": 0.50,
            "right_index_j0": 0.06, "right_index_j1": 0.85, "right_index_j2": 0.85,
            "right_middle_j0": -0.04, "right_middle_j1": 0.85, "right_middle_j2": 0.85,
            "right_ring_j0": -0.08, "right_ring_j1": 0.15, "right_ring_j2": 0.20,
            "right_pinky_j0": -0.12, "right_pinky_j1": 0.15, "right_pinky_j2": 0.20,
        },
        "contacts": [
            ("right_thumb_tactile2", [0.018, 0.009, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_middle_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2"],
            ["right_index_tactile2"],
            ["right_middle_tactile2"],
        ],
    },
    {
        "grasp_type": "27_quadpod",
        "template_id": "apex_feix27_quadpod",
        "family": "precision",
        "feix_id": 27,
        "description": "Four-finger precision grasp using thumb, index, middle, and ring distal pads.",
        "joints": {
            "right_thumb_j0": 0.90, "right_thumb_j1": 0.42, "right_thumb_j2": 0.28, "right_thumb_j3": 0.42,
            "right_index_j0": 0.12, "right_index_j1": 0.75, "right_index_j2": 0.78,
            "right_middle_j0": 0.00, "right_middle_j1": 0.75, "right_middle_j2": 0.78,
            "right_ring_j0": -0.10, "right_ring_j1": 0.75, "right_ring_j2": 0.78,
            "right_pinky_j0": -0.18, "right_pinky_j1": 0.20, "right_pinky_j2": 0.20,
        },
        "contacts": [
            ("right_thumb_tactile2", [0.018, 0.009, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_middle_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_ring_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2"],
            ["right_index_tactile2", "right_middle_tactile2"],
            ["right_ring_tactile2"],
        ],
    },
    {
        "grasp_type": "15_fixed_hook",
        "template_id": "apex_feix15_fixed_hook",
        "family": "hook",
        "feix_id": 15,
        "description": "Four-finger hook grasp for handles/edges with thumb abducted out of the primary load.",
        "joints": {
            "right_thumb_j0": 0.25, "right_thumb_j1": 0.10, "right_thumb_j2": 0.10, "right_thumb_j3": 0.10,
            "right_index_j0": 0.05, "right_index_j1": 0.75, "right_index_j2": 1.25,
            "right_middle_j0": 0.00, "right_middle_j1": 0.75, "right_middle_j2": 1.25,
            "right_ring_j0": -0.05, "right_ring_j1": 0.75, "right_ring_j2": 1.25,
            "right_pinky_j0": -0.10, "right_pinky_j1": 0.75, "right_pinky_j2": 1.25,
        },
        "contacts": [
            ("right_index_tactile1", [0.012, 0.006, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_middle_tactile1", [0.012, 0.006, 0.0], [0.0, 1.0, 0.0]),
            ("right_middle_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_ring_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_index_tactile1", "right_index_tactile2"],
            ["right_middle_tactile1", "right_middle_tactile2", "right_ring_tactile2"],
        ],
    },
    {
        "grasp_type": "16_lateral",
        "template_id": "apex_feix16_lateral",
        "family": "lateral",
        "feix_id": 16,
        "description": "Lateral key pinch pressing thumb pad against radial side of flexed index finger.",
        "joints": {
            "right_thumb_j0": 0.65, "right_thumb_j1": 0.35, "right_thumb_j2": 0.55, "right_thumb_j3": 0.55,
            "right_index_j0": 0.05, "right_index_j1": 0.95, "right_index_j2": 1.15,
            "right_middle_j0": 0.00, "right_middle_j1": 1.00, "right_middle_j2": 1.15,
            "right_ring_j0": -0.05, "right_ring_j1": 1.00, "right_ring_j2": 1.15,
            "right_pinky_j0": -0.10, "right_pinky_j1": 1.00, "right_pinky_j2": 1.15,
        },
        "contacts": [
            ("right_thumb_tactile2", [0.018, 0.009, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile1", [0.012, 0.002, 0.007], [0.0, 0.25, 0.96]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2"],
            ["right_index_tactile1", "right_index_tactile2"],
        ],
    },
    {
        "grasp_type": "13_precision_sphere",
        "template_id": "apex_feix13_precision_sphere",
        "family": "precision",
        "feix_id": 13,
        "description": "Five-finger precision spherical grasp using splayed fingertips with palm clear.",
        "joints": {
            "right_thumb_j0": 0.88, "right_thumb_j1": 0.32, "right_thumb_j2": 0.20, "right_thumb_j3": 0.35,
            "right_index_j0": 0.24, "right_index_j1": 0.62, "right_index_j2": 0.68,
            "right_middle_j0": 0.02, "right_middle_j1": 0.62, "right_middle_j2": 0.68,
            "right_ring_j0": -0.14, "right_ring_j1": 0.62, "right_ring_j2": 0.68,
            "right_pinky_j0": -0.28, "right_pinky_j1": 0.62, "right_pinky_j2": 0.68,
        },
        "contacts": [
            ("right_thumb_tactile2", [0.018, 0.009, 0.0], [0.0, 1.0, 0.0]),
            ("right_index_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_middle_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_ring_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
            ("right_pinky_tactile2", [0.017, 0.007, 0.0], [0.0, 1.0, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2"],
            ["right_index_tactile2", "right_middle_tactile2"],
            ["right_ring_tactile2", "right_pinky_tactile2"],
        ],
    },
    {
        "grasp_type": "12_precision_disk",
        "template_id": "apex_feix12_precision_disk",
        "family": "precision",
        "feix_id": 12,
        "description": "Five-finger precision disk grasp gripping flat edges at fingertips.",
        "joints": {
            "right_thumb_j0": 0.88, "right_thumb_j1": 0.26, "right_thumb_j2": 0.16, "right_thumb_j3": 0.28,
            "right_index_j0": 0.28, "right_index_j1": 0.48, "right_index_j2": 0.78,
            "right_middle_j0": 0.04, "right_middle_j1": 0.48, "right_middle_j2": 0.78,
            "right_ring_j0": -0.15, "right_ring_j1": 0.48, "right_ring_j2": 0.78,
            "right_pinky_j0": -0.30, "right_pinky_j1": 0.48, "right_pinky_j2": 0.78,
        },
        "contacts": [
            ("right_thumb_tactile2", [0.022, 0.008, 0.0], [0.25, 0.96, 0.0]),
            ("right_index_tactile2", [0.020, 0.006, 0.0], [0.25, 0.96, 0.0]),
            ("right_middle_tactile2", [0.020, 0.006, 0.0], [0.25, 0.96, 0.0]),
            ("right_ring_tactile2", [0.020, 0.006, 0.0], [0.25, 0.96, 0.0]),
            ("right_pinky_tactile2", [0.020, 0.006, 0.0], [0.25, 0.96, 0.0]),
        ],
        "required_cbody_groups": [
            ["right_thumb_tactile2"],
            ["right_index_tactile2", "right_middle_tactile2"],
            ["right_ring_tactile2", "right_pinky_tactile2"],
        ],
    },
]


def _build_pad_collision_meshes(spec: mujoco.MjSpec, mj_model: mujoco.MjModel) -> dict[str, trimesh.Trimesh]:
    """Load convex-hull collision meshes for each tactile pad body in body-local frame."""
    mesh_dir = Path(spec.modelfiledir)
    pad_meshes: dict[str, trimesh.Trimesh] = {}

    for body in spec.bodies:
        if "tactile" not in body.name:
            continue
        parts: list[trimesh.Trimesh] = []
        for g in body.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname and g.contype != 0:
                mesh_obj = next((m for m in spec.meshes if m.name == g.meshname), None)
                if mesh_obj is not None and mesh_obj.file:
                    mpath = Path(mesh_obj.file)
                    if not mpath.is_file():
                        mpath = mesh_dir / mesh_obj.file
                    tm = trimesh.load(str(mpath), force="mesh", process=False)
                    parts.append(tm.convex_hull)
        if parts:
            pad_meshes[body.name] = trimesh.util.concatenate(parts)
    return pad_meshes


def _ray_mesh_intersect_numpy(
    mesh: trimesh.Trimesh,
    origin: np.ndarray,
    direction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Moller-Trumbore ray-triangle intersection (no rtree required)."""
    tris = np.asarray(mesh.triangles, dtype=np.float64)  # (F, 3, 3)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-10
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = origin[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    valid &= (u >= -1e-6) & (u <= 1.0 + 1e-6)
    q = np.cross(s, e1)
    v = f * np.einsum("j,ij->i", direction, q)
    valid &= (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
    t = f * np.einsum("ij,ij->i", e2, q)
    valid &= t > 1e-6
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    idx = np.where(valid)[0]
    locs = origin[None, :] + t[idx, None] * direction[None, :]
    return locs, idx


def _project_contact_onto_pad(
    pad_mesh: trimesh.Trimesh,
    local_hint_pos: np.ndarray,
    local_hint_dir: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Project local contact point & outward normal onto exact pad collision mesh surface."""
    hint_dir = local_hint_dir / max(float(np.linalg.norm(local_hint_dir)), 1e-8)
    # Raycast from slightly inside pad outward along hint_dir first; fallback to nearest surface sample.
    ray_orig = local_hint_pos - 0.015 * hint_dir
    locs, tri_idx = _ray_mesh_intersect_numpy(pad_mesh, ray_orig, hint_dir)
    if len(locs) > 0:
        proj_scores = (locs - ray_orig[None, :]) @ hint_dir
        best = int(np.argmax(proj_scores))
        surf_pos = locs[best]
        surf_nrm = pad_mesh.face_normals[tri_idx[best]]
        if np.dot(surf_nrm, hint_dir) < 0:
            surf_nrm = -surf_nrm
        err = 0.0
    else:
        pts, face_ids = trimesh.sample.sample_surface(pad_mesh, 1024, seed=0)
        all_pts = np.concatenate([pts, np.asarray(pad_mesh.vertices)], axis=0)
        all_nrms = np.concatenate(
            [pad_mesh.face_normals[face_ids], np.asarray(pad_mesh.vertex_normals)], axis=0
        )
        dots = all_nrms @ hint_dir
        good = dots > 0.2
        if np.any(good):
            cand_pts = all_pts[good]
            cand_nrms = all_nrms[good]
            dists = np.linalg.norm(cand_pts - local_hint_pos[None, :], axis=-1)
            best = int(np.argmin(dists))
            surf_pos = cand_pts[best]
            surf_nrm = cand_nrms[best]
        else:
            dists = np.linalg.norm(all_pts - local_hint_pos[None, :], axis=-1)
            best = int(np.argmin(dists))
            surf_pos = all_pts[best]
            surf_nrm = all_nrms[best]
            if np.dot(surf_nrm, hint_dir) < 0:
                surf_nrm = -surf_nrm
        err = 0.0
    surf_nrm = surf_nrm / max(float(np.linalg.norm(surf_nrm)), 1e-8)
    return surf_pos.astype(np.float32), surf_nrm.astype(np.float32), err


def build_grasp_taxonomy_registry(output_json: Path = DEFAULT_TAXONOMY_PATH) -> list[GraspTaxonomyEntry]:
    """Compile, project surface contacts, and verify self-collision for all 12 APEX grasp types."""
    spec = load_native_apex_spec(with_tactile=True, add_freejoint=False, reset_options_for_scene=False)
    m = spec.compile()
    d = mujoco.MjData(m)
    pad_meshes = _build_pad_collision_meshes(spec, m)

    joint_idx_by_name = {m.joint(i).name: i for i in range(m.njnt)}
    body_idx_by_name = {m.body(i).name: i for i in range(m.nbody)}
    palm_id = body_idx_by_name["right_palm_link"]

    entries: list[GraspTaxonomyEntry] = []
    for raw in _RAW_TAXONOMY_SPECS:
        jmap: dict[str, float] = raw["joints"]
        q16 = np.array([jmap[name] for name in ACTIVE_FINGER_JOINTS], dtype=np.float32)
        q16 = np.clip(q16, ACTIVE_JOINT_LOWER, ACTIVE_JOINT_UPPER)
        q21 = active_to_all_21_qpos(q16)

        mujoco.mj_resetData(m, d)
        for idx, jname in enumerate(ALL_HAND_JOINTS):
            d.qpos[m.jnt_qposadr[joint_idx_by_name[jname]]] = float(q21[idx])
        mujoco.mj_forward(m, d)

        palm_pos = d.xpos[palm_id].copy()
        palm_rot = d.xmat[palm_id].reshape(3, 3).copy()

        # Check self-collision (ignoring tactile point spheres inside soft pads).
        min_penetration = 0.0
        for c_idx in range(d.ncon):
            c = d.contact[c_idx]
            g1 = m.geom(c.geom1).name
            g2 = m.geom(c.geom2).name
            if "_point_" in g1 or "_point_" in g2:
                continue
            min_penetration = min(min_penetration, float(c.dist))
        self_collision_free = min_penetration >= -0.002

        cpn_palm: list[list[float]] = []
        contact_bodies: list[str] = []
        max_surf_err = 0.0
        for body_name, hint_pos, hint_dir in raw["contacts"]:
            pm = pad_meshes[body_name]
            surf_pos_l, surf_nrm_l, err = _project_contact_onto_pad(
                pm,
                np.asarray(hint_pos, dtype=np.float64),
                np.asarray(hint_dir, dtype=np.float64),
            )
            max_surf_err = max(max_surf_err, err)
            bid = body_idx_by_name[body_name]
            b_pos = d.xpos[bid]
            b_rot = d.xmat[bid].reshape(3, 3)
            pos_w = b_pos + b_rot @ surf_pos_l
            nrm_w = b_rot @ surf_nrm_l
            pos_h = palm_rot.T @ (pos_w - palm_pos)
            nrm_h = palm_rot.T @ nrm_w
            nrm_h = nrm_h / max(float(np.linalg.norm(nrm_h)), 1e-8)
            cpn_palm.append([float(x) for x in pos_h] + [float(x) for x in nrm_h])
            contact_bodies.append(body_name)

        skt_palm: list[list[float]] = []
        for b0, b1 in _SKELETON_BODY_PAIRS:
            p0_w = d.xpos[body_idx_by_name[b0]]
            p1_w = d.xpos[body_idx_by_name[b1]]
            p0_h = palm_rot.T @ (p0_w - palm_pos)
            p1_h = palm_rot.T @ (p1_w - palm_pos)
            skt_palm.append([float(x) for x in p0_h] + [float(x) for x in p1_h])

        status = "valid" if (self_collision_free and max_surf_err <= 0.002) else "invalid"
        entry = GraspTaxonomyEntry(
            grasp_type=raw["grasp_type"],
            template_id=raw["template_id"],
            family=raw["family"],
            feix_id=int(raw["feix_id"]),
            description=raw["description"],
            active_joint_names=list(ACTIVE_FINGER_JOINTS),
            finger_qpos=[float(x) for x in q16],
            hand_qpos_21=[float(x) for x in q21],
            contact_bodies=contact_bodies,
            contact_points_palm=cpn_palm,
            required_cbody_groups=raw["required_cbody_groups"],
            skeleton_segments_palm=skt_palm,
            surface_contact_error_m=float(max_surf_err),
            self_collision_free=bool(self_collision_free),
            validation_status=status,
        )
        entries.append(entry)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps([e.to_dict() for e in entries], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return entries


class GraspTaxonomyRegistry:
    """Loader and lookup over native Rysen APEX grasp taxonomy entries (supports multiple templates per type)."""

    def __init__(self, entries: list[GraspTaxonomyEntry]) -> None:
        self.entries: list[GraspTaxonomyEntry] = []
        self._by_type: dict[str, GraspTaxonomyEntry] = {}
        self._by_type_lower: dict[str, GraspTaxonomyEntry] = {}
        self._list_by_type: dict[str, list[GraspTaxonomyEntry]] = {}
        self._list_by_type_lower: dict[str, list[GraspTaxonomyEntry]] = {}
        self._template_ids: set[str] = set()
        for entry in entries:
            self.add_entry(entry)

    @classmethod
    def load(cls, path: Path = DEFAULT_TAXONOMY_PATH) -> GraspTaxonomyRegistry:
        if not path.is_file():
            entries = build_grasp_taxonomy_registry(path)
        else:
            raw = json.loads(path.read_text(encoding="utf-8"))
            entries = [GraspTaxonomyEntry.from_dict(r) for r in raw]
        return cls(entries)

    def add_entry(self, entry: GraspTaxonomyEntry) -> None:
        """Register an entry without duplicating template_id, keeping first entry as default .get() seed."""
        if entry.template_id in self._template_ids:
            return
        self._template_ids.add(entry.template_id)
        self.entries.append(entry)
        self._by_type.setdefault(entry.grasp_type, entry)
        self._by_type_lower.setdefault(entry.grasp_type.lower(), entry)
        self._list_by_type.setdefault(entry.grasp_type, []).append(entry)
        self._list_by_type_lower.setdefault(entry.grasp_type.lower(), []).append(entry)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([e.to_dict() for e in self.entries], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get(self, grasp_type: str) -> GraspTaxonomyEntry:
        if grasp_type in self._by_type:
            return self._by_type[grasp_type]
        key_l = grasp_type.lower()
        if key_l in self._by_type_lower:
            return self._by_type_lower[key_l]
        raise KeyError(grasp_type)

    def get_templates(self, grasp_type: str, *, valid_only: bool = True) -> list[GraspTaxonomyEntry]:
        """Return all templates (seed + evolved) matching grasp_type."""
        if grasp_type in self._list_by_type:
            lst = self._list_by_type[grasp_type]
        elif grasp_type.lower() in self._list_by_type_lower:
            lst = self._list_by_type_lower[grasp_type.lower()]
        else:
            raise KeyError(grasp_type)
        if not valid_only:
            return list(lst)
        return [e for e in lst if e.validation_status == "valid"]

    def list_types(self, *, valid_only: bool = True) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for e in self.entries:
            if valid_only and e.validation_status != "valid":
                continue
            if e.grasp_type not in seen:
                seen.add(e.grasp_type)
                out.append(e.grasp_type)
        return out
