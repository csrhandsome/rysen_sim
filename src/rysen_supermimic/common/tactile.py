"""619-point and 16-pad tactile sensors, canonical ordering, and 2D spatial layout validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg

from ..assets.hand import APEX_TACTILE_PAD_BODIES, FINGERS
from .contacts import (
    PAD_GEOM_NAMES,
    five_finger_contact_binary,
    get_distal_object_contact_sensor_cfg,
    get_pad_object_contact_sensor_cfg,
    summarize_five_finger_tactile,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

REPO_ROOT = Path(__file__).resolve().parents[3]
TACTILE_REMAP_JSON = (
    REPO_ROOT / "third_party" / "rysen-description" / "apex_hand" / "urdf" / "tactile" / "remap.json"
)
TACTILE_POINT_PATTERN = r"right_(palm|thumb|index|middle|ring|pinky)_tactile[0-2]?_point_\d+"

# Canonical pad order -> remap.json lookup key.
_PAD_TO_REMAP_KEY: dict[str, tuple[str, str]] = {
    "right_palm_tactile": ("palm", "right"),
    "right_thumb_tactile0": ("thumb", "2"),
    "right_thumb_tactile1": ("thumb", "3"),
    "right_thumb_tactile2": ("thumb", "4"),
    **{
        f"right_{finger}_tactile{idx}": ("finger", str(idx + 1))
        for finger in ("index", "middle", "ring", "pinky")
        for idx in range(3)
    },
}

__all__ = [
    "PAD_GEOM_NAMES",
    "TACTILE_POINT_PATTERN",
    "TactilePadSpec",
    "build_pad_grid_specs",
    "extract_tactile_619_normal",
    "five_finger_contact_binary",
    "get_canonical_619_names",
    "get_distal_object_contact_sensor_cfg",
    "get_pad_object_contact_sensor_cfg",
    "get_tactile_619_sensor_cfg",
    "load_tactile_remap",
    "palm_contact_binary",
    "summarize_five_finger_tactile",
    "validate_tactile_spatial_layout",
]


@dataclass(frozen=True)
class TactilePadSpec:
    pad_name: str
    height: int
    width: int
    flat_offset: int
    num_taxels: int
    grid_indices: tuple[tuple[int, ...], ...]  # -1 for padded cell, else 0..num_taxels-1


def load_tactile_remap(path: Path = TACTILE_REMAP_JSON) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_pad_grid_specs(remap_path: Path = TACTILE_REMAP_JSON) -> tuple[TactilePadSpec, ...]:
    """Build deterministic 16-pad 2D layout specs matching canonical 619-taxel order."""
    remap = load_tactile_remap(remap_path)
    specs: list[TactilePadSpec] = []
    offset = 0
    for pad_name in APEX_TACTILE_PAD_BODIES:
        sec, key = _PAD_TO_REMAP_KEY[pad_name]
        grid = remap[sec][key]
        h, w = len(grid), len(grid[0])
        valid = [v for row in grid for v in row if v >= 0]
        n_taxels = len(valid)
        specs.append(
            TactilePadSpec(
                pad_name=pad_name,
                height=h,
                width=w,
                flat_offset=offset,
                num_taxels=n_taxels,
                grid_indices=tuple(tuple(int(v) for v in row) for row in grid),
            )
        )
        offset += n_taxels
    if offset != 619:
        raise ValueError(f"Expected 619 total taxels across 16 pads, got {offset}")
    return tuple(specs)


def get_tactile_619_sensor_cfg(
    name: str = "tactile_619_obj",
    *,
    object_entity: str | None = "object",
    object_body_pattern: str = ".*",
) -> ContactSensorCfg:
    """Configure 619-point object-filtered normal force sensor.

    Uses ``secondary_policy='first'`` because mjlab treats ``'any'`` as unfiltered.
    """
    secondary = (
        ContactMatch(mode="body", pattern=object_body_pattern, entity=object_entity)
        if object_entity is not None
        else None
    )
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="geom", pattern=TACTILE_POINT_PATTERN, entity="robot"),
        secondary=secondary,
        secondary_policy="first" if object_entity is not None else "any",
        fields=("found", "force"),
        reduce="maxforce",
        num_slots=1,
    )


def _strip_prefix(name: str) -> str:
    return name.split("/")[-1]


def get_619_perm(sensor: ContactSensor) -> list[int]:
    """Deterministic permutation mapping sensor.primary_names -> canonical 619 taxel order."""
    cached = getattr(sensor, "_rysen_619_perm", None)
    if cached is not None:
        return cached
    pad_rank = {pad: idx for idx, pad in enumerate(APEX_TACTILE_PAD_BODIES)}

    def _sort_key(item: tuple[int, str]) -> tuple[int, int]:
        short = _strip_prefix(item[1])
        m = re.match(r"^(.*)_point_(\d+)$", short)
        if m is None:
            return (999, item[0])
        return (pad_rank.get(m.group(1), 999), int(m.group(2)))

    ordered = sorted(enumerate(sensor.primary_names), key=_sort_key)
    perm = [idx for idx, _ in ordered]
    sensor._rysen_619_perm = perm  # type: ignore[attr-defined]
    return perm


def get_canonical_619_names(sensor: ContactSensor) -> list[str]:
    perm = get_619_perm(sensor)
    return [_strip_prefix(sensor.primary_names[i]) for i in perm]


def extract_tactile_619_normal(
    env: ManagerBasedRlEnv,
    sensor_name: str = "tactile_619_obj",
    max_force_n: float = 10.0,
) -> torch.Tensor:
    """Return normalized [B, 619] normal forces in canonical pad+point order."""
    sensor: ContactSensor = env.scene[sensor_name]
    perm = get_619_perm(sensor)
    assert sensor.data.force is not None
    normal = sensor.data.force[:, perm, 0].clamp_min(0.0)
    return (normal / max_force_n).clamp(0.0, 1.0)


def palm_contact_binary(env: ManagerBasedRlEnv, sensor_name: str = "pad_object_contact") -> torch.Tensor:
    sensor = env.scene[sensor_name]
    cached = getattr(sensor, "_rysen_palm_idx", None)
    if cached is None:
        cached = [i for i, n in enumerate(sensor.primary_names) if "right_palm_tactile" in n]
        sensor._rysen_palm_idx = cached
    if not cached:
        return torch.zeros((env.num_envs, 1), device=env.device, dtype=torch.float32)
    return (sensor.data.found[:, cached] > 0).any(dim=-1, keepdim=True).float()


def validate_tactile_spatial_layout(
    xml_path: Path | None = None,
    remap_path: Path = TACTILE_REMAP_JSON,
) -> dict[str, dict[str, float]]:
    """Verify 2D remap.json adjacency matches 3D XML taxel coordinates across all 16 pads."""
    import xml.etree.ElementTree as ET

    if xml_path is None:
        xml_path = (
            REPO_ROOT
            / "third_party"
            / "rysen-description"
            / "apex_hand"
            / "mjcf"
            / "apex_hand_right"
            / "apex_hand_right_convex_decomp_tactile.xml"
        )
    tree = ET.parse(xml_path)
    pos_map: dict[str, dict[int, np.ndarray]] = {}
    for g in tree.iter("geom"):
        name = g.attrib.get("name", "")
        m = re.match(r"^(.*)_point_(\d+)$", name)
        if m:
            pos_map.setdefault(m.group(1), {})[int(m.group(2))] = np.fromstring(g.attrib["pos"], sep=" ")

    specs = build_pad_grid_specs(remap_path)
    report: dict[str, dict[str, float]] = {}
    for spec in specs:
        pts = pos_map.get(spec.pad_name, {})
        if len(pts) != spec.num_taxels:
            raise ValueError(f"{spec.pad_name}: XML count {len(pts)} != remap count {spec.num_taxels}")
        grid = np.array(spec.grid_indices, dtype=np.int64)
        coords = {int(grid[r, c]): (r, c) for r in range(spec.height) for c in range(spec.width) if grid[r, c] >= 0}
        adj, wrap = [], []
        for r in range(spec.height):
            for c in range(spec.width):
                idx = int(grid[r, c])
                if idx < 0:
                    continue
                for dr, dc in ((0, 1), (1, 0)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < spec.height and 0 <= nc < spec.width and grid[nr, nc] >= 0:
                        adj.append(float(np.linalg.norm(pts[idx] - pts[int(grid[nr, nc])])))
        for idx in range(spec.num_taxels - 1):
            r1, c1 = coords[idx]
            r2, c2 = coords[idx + 1]
            if abs(r1 - r2) + abs(c1 - c2) > 1:
                wrap.append(float(np.linalg.norm(pts[idx] - pts[idx + 1])))
        mean_adj_mm = float(np.mean(adj) * 1e3) if adj else 0.0
        mean_wrap_mm = float(np.mean(wrap) * 1e3) if wrap else 0.0
        if wrap and mean_adj_mm >= mean_wrap_mm:
            raise ValueError(f"{spec.pad_name}: spatial layout mismatch adj={mean_adj_mm:.2f}mm >= wrap={mean_wrap_mm:.2f}mm")
        report[spec.pad_name] = {
            "taxels": float(spec.num_taxels),
            "height": float(spec.height),
            "width": float(spec.width),
            "adj_mean_mm": mean_adj_mm,
            "wrap_1d_mean_mm": mean_wrap_mm,
        }
    return report
