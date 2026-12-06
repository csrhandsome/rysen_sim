"""Stage C clean-room scene collision and clearance checker (open-hand & closed-hand)."""

from __future__ import annotations

from functools import lru_cache

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from ..robot.apex_model import ACTIVE_FINGER_JOINTS, ALL_HAND_JOINTS, active_to_all_21_qpos, load_native_apex_spec
from ..schemas import GraspTaxonomyEntry, ObjectRecord

_OPEN_HAND_SEGMENTS: tuple[tuple[str, str], ...] = (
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


@lru_cache(maxsize=1)
def _get_open_hand_skeleton_pts_palm() -> np.ndarray:
    """Sample outstretched open-hand points in right_palm_link local frame via CPU MuJoCo FK."""
    spec = load_native_apex_spec(with_tactile=False, add_freejoint=False, reset_options_for_scene=False)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    q16 = np.zeros(16, dtype=np.float32)
    q16[ACTIVE_FINGER_JOINTS.index("right_thumb_j0")] = 1.0
    q21 = active_to_all_21_qpos(q16)
    jmap = {m.joint(i).name: i for i in range(m.njnt)}
    for idx, jn in enumerate(ALL_HAND_JOINTS):
        d.qpos[m.jnt_qposadr[jmap[jn]]] = float(q21[idx])
    mujoco.mj_forward(m, d)

    palm_id = m.body("right_palm_link").id
    palm_pos = d.xpos[palm_id].copy()
    palm_rot = d.xmat[palm_id].reshape(3, 3).copy()

    pts: list[np.ndarray] = [
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.015, 0.0, 0.045], dtype=np.float64),
        np.array([0.015, 0.0, 0.085], dtype=np.float64),
    ]
    bmap = {m.body(i).name: i for i in range(m.nbody)}
    for b0, b1 in _OPEN_HAND_SEGMENTS:
        p0 = palm_rot.T @ (d.xpos[bmap[b0]] - palm_pos)
        p1 = palm_rot.T @ (d.xpos[bmap[b1]] - palm_pos)
        for alpha in (0.0, 0.33, 0.67, 1.0):
            pts.append((1.0 - alpha) * p0 + alpha * p1)
    for si in range(m.nsite):
        ps = palm_rot.T @ (d.site_xpos[si] - palm_pos)
        pts.append(ps)
    return np.unique(np.round(np.stack(pts, axis=0), 5), axis=0)


class SceneCollisionChecker:
    """Checks Rysen APEX hand skeleton clearance against tabletop and posed object mesh."""

    def __init__(
        self,
        obj: ObjectRecord,
        obj_pose_w: list[float] | np.ndarray,
        taxonomy: GraspTaxonomyEntry,
        *,
        table_z: float = 0.0,
        open_hand_radius_m: float = 0.010,
        closed_hand_radius_m: float = 0.006,
        table_margin_m: float = 0.003,
    ) -> None:
        self.table_z = float(table_z)
        self.open_hand_radius_m = float(open_hand_radius_m)
        self.closed_hand_radius_m = float(closed_hand_radius_m)
        self.table_margin_m = float(table_margin_m)

        tm = trimesh.load(obj.simplified_mesh, force="mesh", process=False)
        verts = np.asarray(tm.vertices, dtype=np.float64) * np.asarray(obj.scale, dtype=np.float64)
        rot_o = Rotation.from_quat(obj_pose_w[3:7], scalar_first=True).as_matrix()
        verts_w = verts @ rot_o.T + np.asarray(obj_pose_w[:3], dtype=np.float64)
        self.obj_mesh_w = trimesh.Trimesh(vertices=verts_w, faces=np.asarray(tm.faces), process=False)
        self.obj_aabb_min = self.obj_mesh_w.bounds[0]
        self.obj_aabb_max = self.obj_mesh_w.bounds[1]

        surf_pts, _ = trimesh.sample.sample_surface(self.obj_mesh_w, 2048)
        all_surf = np.concatenate([surf_pts, verts_w], axis=0)
        self._surf_tree = cKDTree(all_surf)
        self._tris = np.asarray(self.obj_mesh_w.triangles, dtype=np.float64)

        segs = np.asarray(taxonomy.skeleton_segments_palm, dtype=np.float64)
        c_pts: list[np.ndarray] = [
            np.array([0.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.01, 0.0, 0.05], dtype=np.float64),
        ]
        for s in segs:
            p0, p1 = s[:3], s[3:6]
            for alpha in (0.0, 0.33, 0.67, 1.0):
                c_pts.append((1.0 - alpha) * p0 + alpha * p1)
        self.closed_pts_palm = np.unique(np.round(np.stack(c_pts, axis=0), 5), axis=0)
        self.open_pts_palm = np.unique(
            np.concatenate([_get_open_hand_skeleton_pts_palm(), self.closed_pts_palm], axis=0),
            axis=0,
        )

    def _transform_points(
        self, wrist_pos: np.ndarray, wrist_quat_wxyz: np.ndarray, *, open_hand: bool
    ) -> np.ndarray:
        rot = Rotation.from_quat(wrist_quat_wxyz, scalar_first=True).as_matrix()
        pts = self.open_pts_palm if open_hand else self.closed_pts_palm
        return pts @ rot.T + wrist_pos[None, :]

    def _is_inside_mesh_zray(self, pt: np.ndarray) -> bool:
        v0, v1, v2 = self._tris[:, 0], self._tris[:, 1], self._tris[:, 2]
        e1 = v1 - v0
        e2 = v2 - v0
        h_x, h_y = -e2[:, 1], e2[:, 0]
        a = e1[:, 0] * h_x + e1[:, 1] * h_y
        valid = np.abs(a) > 1e-10
        f = np.zeros_like(a)
        f[valid] = 1.0 / a[valid]
        s = pt[None, :] - v0
        u = f * (s[:, 0] * h_x + s[:, 1] * h_y)
        valid &= (u >= 0.0) & (u <= 1.0)
        q = np.cross(s, e1)
        v = f * q[:, 2]
        valid &= (v >= 0.0) & (u + v <= 1.0)
        t = f * np.einsum("ij,ij->i", e2, q)
        valid &= t > 0.0
        return bool((int(np.sum(valid)) % 2) == 1)

    def min_table_clearance(
        self, wrist_pos: np.ndarray, wrist_quat_wxyz: np.ndarray, *, open_hand: bool = True
    ) -> float:
        pts_w = self._transform_points(wrist_pos, wrist_quat_wxyz, open_hand=open_hand)
        radius = self.open_hand_radius_m if open_hand else self.closed_hand_radius_m
        return float(pts_w[:, 2].min() - self.table_z - radius)

    def min_object_clearance(
        self, wrist_pos: np.ndarray, wrist_quat_wxyz: np.ndarray, *, open_hand: bool = True
    ) -> float:
        pts_w = self._transform_points(wrist_pos, wrist_quat_wxyz, open_hand=open_hand)
        radius = self.open_hand_radius_m if open_hand else self.closed_hand_radius_m
        margin = radius + 0.025
        in_box = np.all(
            (pts_w >= (self.obj_aabb_min - margin)) & (pts_w <= (self.obj_aabb_max + margin)),
            axis=-1,
        )
        if not np.any(in_box):
            d_low = np.maximum(self.obj_aabb_min - pts_w, pts_w - self.obj_aabb_max).max(axis=-1)
            return float(np.maximum(d_low, 0.0).min() - radius)

        dists, _ = self._surf_tree.query(pts_w)
        strict_box = np.all(
            (pts_w >= self.obj_aabb_min) & (pts_w <= self.obj_aabb_max),
            axis=-1,
        )
        for idx in np.where(strict_box)[0]:
            if self._is_inside_mesh_zray(pts_w[idx]):
                dists[idx] = -dists[idx]
        return float(dists.min() - radius)

    def is_state_valid(
        self,
        wrist_pos: np.ndarray,
        wrist_quat_wxyz: np.ndarray,
        *,
        allow_object_contact: bool,
        object_clearance_m: float = 0.002,
    ) -> bool:
        open_hand = not allow_object_contact
        if self.min_table_clearance(wrist_pos, wrist_quat_wxyz, open_hand=open_hand) < self.table_margin_m:
            return False
        if not allow_object_contact:
            if self.min_object_clearance(wrist_pos, wrist_quat_wxyz, open_hand=True) < object_clearance_m:
                return False
        return True

    def is_segment_valid(
        self,
        p0: np.ndarray,
        q0: np.ndarray,
        p1: np.ndarray,
        q1: np.ndarray,
        *,
        allow_object_contact: bool,
        step_size_m: float = 0.015,
        object_clearance_m: float = 0.002,
        skip_final_endpoint: bool = False,
    ) -> bool:
        dist = float(np.linalg.norm(p1 - p0))
        r0 = Rotation.from_quat(q0, scalar_first=True)
        r1 = Rotation.from_quat(q1, scalar_first=True)
        ang = float((r0.inv() * r1).magnitude())
        n_steps = max(2, int(np.ceil(max(dist / step_size_m, ang / 0.15))) + 1)
        rel = r0.inv() * r1
        alphas = np.linspace(0.0, 1.0, n_steps)
        if skip_final_endpoint:
            alphas = alphas[:-1]
        for alpha in alphas:
            p = (1.0 - alpha) * p0 + alpha * p1
            q = (r0 * (rel**alpha)).as_quat(scalar_first=True)
            if not self.is_state_valid(
                p, q, allow_object_contact=allow_object_contact, object_clearance_m=object_clearance_m
            ):
                return False
        return True
