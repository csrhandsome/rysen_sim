"""Tactile sensor configurations and GPU tensor helpers for the Rysen APEX Hand."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

from ..assets.apex_hand import TACTILE_REMAP_JSON

# Canonical order of the 16 tactile pads on the right APEX hand.
PAD_NAMES: tuple[str, ...] = (
    "right_palm_tactile",
    "right_thumb_tactile0",
    "right_thumb_tactile1",
    "right_thumb_tactile2",
    "right_index_tactile0",
    "right_index_tactile1",
    "right_index_tactile2",
    "right_middle_tactile0",
    "right_middle_tactile1",
    "right_middle_tactile2",
    "right_ring_tactile0",
    "right_ring_tactile1",
    "right_ring_tactile2",
    "right_pinky_tactile0",
    "right_pinky_tactile1",
    "right_pinky_tactile2",
)

TACTILE_POINT_PATTERN = r"right_(palm|thumb|index|middle|ring|pinky)_tactile[0-2]?_point_\d+"
TACTILE_PAD_BODY_PATTERN = r"right_(palm_tactile|(thumb|index|middle|ring|pinky)_tactile[0-2])"


def load_tactile_remap(path: Path = TACTILE_REMAP_JSON) -> dict:
    """Load the official 2D taxel layout mapping from rysen-description."""
    return json.loads(path.read_text(encoding="utf-8"))


def get_tactile_619_sensor_cfg(
    name: str = "tactile_619",
    *,
    object_entity: str | None = None,
) -> ContactSensorCfg:
    """Track contact forces on all 619 tactile spheres on the right APEX hand."""
    secondary = (
        ContactMatch(mode="body", pattern=".*", entity=object_entity)
        if object_entity is not None
        else None
    )
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="geom", pattern=TACTILE_POINT_PATTERN, entity="robot"),
        secondary=secondary,
        secondary_policy="any" if object_entity is not None else "first",
        fields=("found", "force"),
        reduce="maxforce",
        num_slots=1,
    )


def get_pad_contact_sensor_cfg(
    name: str = "pad_contacts",
    *,
    object_entity: str | None = "object",
) -> ContactSensorCfg:
    """Track aggregated net forces on each of the 16 tactile pad bodies."""
    secondary = (
        ContactMatch(mode="body", pattern=".*", entity=object_entity)
        if object_entity is not None
        else None
    )
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="body", pattern=TACTILE_PAD_BODY_PATTERN, entity="robot"),
        secondary=secondary,
        secondary_policy="any" if object_entity is not None else "first",
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )


def _pad_index_map(sensor: ContactSensor, device: torch.device) -> torch.Tensor:
    """Cached [619] -> pad index (0..15) tensor on the sensor instance."""
    cached = getattr(sensor, "_rysen_pad_map", None)
    if cached is not None and cached.device == device:
        return cached
    pad_to_idx = {pad: idx for idx, pad in enumerate(PAD_NAMES)}
    indices = []
    for name in sensor.primary_names:
        # name is e.g. 'right_index_tactile2_point_000'
        pad_name = re.sub(r"_point_\d+$", "", name.split("/")[-1])
        indices.append(pad_to_idx.get(pad_name, 0))
    mapping = torch.tensor(indices, dtype=torch.long, device=device)
    sensor._rysen_pad_map = mapping  # type: ignore[attr-defined]
    return mapping


def tactile_point_normal_forces(
    env: ManagerBasedRlEnv,
    sensor_name: str = "tactile_619",
    max_force_n: float = 10.0,
) -> torch.Tensor:
    """Normalized [B, 619] normal contact force magnitudes across all tactile spheres."""
    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    assert data.force is not None
    # Contact-frame x component is normal force in MuJoCo contact sensors.
    normal = data.force[..., 0].clamp_min(0.0)
    return (normal / max_force_n).clamp(0.0, 1.0)


def tactile_pad_forces(
    env: ManagerBasedRlEnv,
    sensor_name: str = "tactile_619",
    max_force_n: float = 20.0,
) -> torch.Tensor:
    """Normalized [B, 16] summed normal force per tactile pad."""
    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    assert data.force is not None
    normal = data.force[..., 0].clamp_min(0.0)
    pad_idx = _pad_index_map(sensor, normal.device)
    out = torch.zeros((normal.shape[0], len(PAD_NAMES)), device=normal.device, dtype=normal.dtype)
    out.scatter_add_(1, pad_idx.unsqueeze(0).expand_as(normal), normal)
    return (out / max_force_n).clamp(0.0, 1.0)


def active_tactile_pad_count(
    env: ManagerBasedRlEnv,
    sensor_name: str = "tactile_619",
    threshold_n: float = 0.05,
) -> torch.Tensor:
    """Number of tactile pads currently receiving force > threshold_n. Shape: [B]."""
    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    assert data.force is not None
    normal = data.force[..., 0].clamp_min(0.0)
    pad_idx = _pad_index_map(sensor, normal.device)
    pad_forces = torch.zeros(
        (normal.shape[0], len(PAD_NAMES)), device=normal.device, dtype=normal.dtype
    )
    pad_forces.scatter_add_(1, pad_idx.unsqueeze(0).expand_as(normal), normal)
    return (pad_forces > threshold_n).sum(dim=-1).to(torch.float32)
