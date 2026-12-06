"""Standardized data schemas for Stage A-D of the Rysen APEX data pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np


PHASE_NAMES: tuple[str, ...] = (
    "random_init",
    "approach",
    "pregrasp",
    "close",
    "squeeze",
    "lift",
    "hold",
    "transfer",
    "place",
    "release",
)
PHASE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(PHASE_NAMES)}


@dataclass
class ObjectRecord:
    """Stage A unified Object Registry entry."""

    object_id: str
    category: str
    asset_source: str
    license: str
    split: str
    visual_mesh: str
    collision_xml: str
    simplified_mesh: str
    info_json: str
    tabletop_pose_json: str
    scale: list[float]
    available_scales: list[float]
    unit_volume: float
    unit_obb: list[float]
    unit_gravity_center: list[float]
    mass_kg: float
    density_kg_m3: float
    inertia_diag: list[float]
    friction: list[float]
    num_convex_hulls: int
    stable_tabletop_poses: list[list[float]]  # list of [x, y, z, qw, qx, qy, qz] at target scale
    validation_status: str  # "valid_static" | "valid_physics" | "invalid_*"
    failure_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObjectRecord:
        return cls(**data)


@dataclass
class GraspTaxonomyEntry:
    """Stage A Grasp Taxonomy Registry entry for native Rysen APEX."""

    grasp_type: str
    template_id: str
    family: str  # power | precision | pinch | tripod | hook | lateral
    feix_id: int
    description: str
    active_joint_names: list[str]
    finger_qpos: list[float]  # [16] active joints in ACTIVE_FINGER_JOINTS order
    hand_qpos_21: list[float]  # [21] all joints in ALL_HAND_JOINTS order
    contact_bodies: list[str]
    contact_points_palm: list[list[float]]  # [N, 6] pos(3)+normal(3) in right_palm_link frame
    required_cbody_groups: list[list[str]]
    skeleton_segments_palm: list[list[float]]  # [M, 6] p0(3)+p1(3) in right_palm_link frame
    surface_contact_error_m: float
    self_collision_free: bool
    validation_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraspTaxonomyEntry:
        return cls(**data)


@dataclass
class GraspCandidate:
    """Stage B output unifying Route A/B grasp proposals with explicit provenance."""

    grasp_id: str
    object_id: str
    grasp_type: str
    template_id: str
    pose_index: int
    object_initial_pose: list[float]  # [x, y, z, qw, qx, qy, qz] in world frame
    object_scale: list[float]  # [sx, sy, sz]
    pregrasp_wrist_pose: list[float]  # [x, y, z, qw, qx, qy, qz]
    pregrasp_finger_qpos: list[float]  # [16] active finger targets
    grasp_wrist_pose: list[float]  # [x, y, z, qw, qx, qy, qz]
    grasp_finger_qpos: list[float]  # [16] active finger targets
    squeeze_wrist_pose: list[float]  # [x, y, z, qw, qx, qy, qz]
    squeeze_finger_qpos: list[float]  # [16] active finger targets
    target_contact_positions: list[list[float]]  # [N, 3] world frame
    target_contact_normals: list[list[float]]  # [N, 3] world frame (outward from hand into obj)
    target_contact_bodies: list[str]
    source_reference: dict[str, Any]  # origin route, template pose, coarse score
    retargeting_error: dict[str, float]  # contact/qp/penetration metrics
    validation_status: str  # "valid" | "failed_*"
    failure_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraspCandidate:
        return cls(**data)


@dataclass
class ReferenceTrajectory:
    """Stage C planned continuous reference actions (NOT physical states or force labels)."""

    ref_id: str
    grasp_id: str
    object_id: str
    grasp_type: str
    template_id: str
    control_hz: float
    object_initial_pose: np.ndarray  # (7,) float64 [x,y,z,qw,qx,qy,qz]
    object_goal_pose: np.ndarray  # (7,) float64
    timestamps_s: np.ndarray  # (S,) float64
    phase_id: np.ndarray  # (S,) int32
    wrist_pos_ref: np.ndarray  # (S, 3) float32
    wrist_quat_wxyz_ref: np.ndarray  # (S, 4) float32
    finger_qpos_ref: np.ndarray  # (S, 16) float32
    planner_status: str  # "valid" | "failed_*"
    failure_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_states(self) -> int:
        return int(self.timestamps_s.shape[0])

    @property
    def num_actions(self) -> int:
        return max(0, self.num_states - 1)


@dataclass
class ExecutionMetrics:
    """Stage D physical execution validation metrics."""

    lift_height_m: float
    hold_min_height_m: float
    hold_slip_m: float
    transfer_pos_err_m: float
    transfer_rot_err_deg: float
    sustained_contact_ratio: float
    peak_tactile_619_force_n: float
    mean_object_force_n: float
    peak_actuator_torque_nm: float
    dropped: bool
    success: bool
    failure_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionMetrics:
        return cls(**data)


@dataclass
class ExecutionResult:
    """Stage D full trajectory execution bundle ready for serialization."""

    episode_id: str
    ref_id: str
    grasp_id: str
    object_id: str
    grasp_type: str
    executor_type: str  # "scripted" | "rl_teacher"
    control_hz: float
    physics_dt: float
    metrics: ExecutionMetrics
    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeManifestRow:
    """One row in manifest.jsonl linking grasp, reference, and physical rollout."""

    schema_version: str
    episode_id: str
    ref_id: str
    grasp_id: str
    object_id: str
    grasp_type: str
    template_id: str
    executor_type: str
    success: bool
    failure_reason: str
    num_states: int
    num_actions: int
    control_hz: float
    physics_dt: float
    episode_path: str
    reference_path: str
    metrics: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> EpisodeManifestRow:
        return cls(**json.loads(line))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows
