"""Tactile pad and contact detection helpers for the Rysen APEX hand in MJLab."""

from __future__ import annotations

import re

import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg

from ..assets.hand import FINGERS

# 16 tactile pad collision geoms present in apex_hand_right_convex_decomp.xml.
PAD_GEOM_NAMES: tuple[str, ...] = (
    "right_palm_tactile_collision",
) + tuple(
    f"right_{finger}_tactile{idx}_collision"
    for finger in FINGERS
    for idx in range(3)
)

PAD_OBJECT_PATTERN = r"right_(palm_tactile|(thumb|index|middle|ring|pinky)_tactile[0-2])_collision"
FINGER_SELF_COLLISION_PATTERN = r"right_(thumb|index|middle|ring|pinky)_(link[2-3]_collision_\d+|tactile[1-2]_collision)"


def get_pad_object_contact_sensor_cfg(
    name: str = "pad_object_contact",
    *,
    object_entity: str = "object",
    object_body_pattern: str = ".*",
) -> ContactSensorCfg:
    """Track per-pad contact found/force between the 16 APEX tactile pads and object."""
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="geom", pattern=PAD_OBJECT_PATTERN, entity="robot"),
        secondary=ContactMatch(mode="body", pattern=object_body_pattern, entity=object_entity),
        secondary_policy="any",
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )


def get_finger_self_collision_sensor_cfg(name: str = "finger_collision") -> ContactSensorCfg:
    """Track finger-to-palm / finger-to-finger self-collisions on the APEX hand."""
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="geom", pattern=FINGER_SELF_COLLISION_PATTERN, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="right_palm_link", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )


def get_distal_object_contact_sensor_cfg(
    name: str = "distal_object_contact",
    *,
    object_entity: str = "object",
) -> ContactSensorCfg:
    """Track fingertip (tactile2) contacts against the object."""
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(
            mode="geom",
            pattern=r"right_(thumb|index|middle|ring|pinky)_tactile2_collision",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern=".*", entity=object_entity),
        secondary_policy="any",
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )


def summarize_five_finger_tactile(env, sensor_name: str = "pad_object_contact", max_force_n: float = 5.0) -> torch.Tensor:
    """Aggregate 16 tactile pads into 5 per-finger normalized contact signals [B, 5]."""
    sensor = env.scene[sensor_name]
    cached = getattr(sensor, "_rysen_finger_map", None)
    if cached is None or cached.device != env.device:
        finger_idx = {f: i for i, f in enumerate(FINGERS)}
        mapping = []
        for gname in sensor.primary_names:
            base = gname.split("/")[-1]
            m = re.match(r"right_(thumb|index|middle|ring|pinky)_tactile", base)
            mapping.append(finger_idx[m.group(1)] if m else -1)
        cached = torch.tensor(mapping, dtype=torch.long, device=env.device)
        sensor._rysen_finger_map = cached
    data = sensor.data
    if data.force is not None:
        mag = torch.linalg.vector_norm(data.force, dim=-1)
    else:
        mag = (data.found > 0).float()
    out = torch.zeros((mag.shape[0], len(FINGERS)), device=env.device, dtype=mag.dtype)
    valid = cached >= 0
    if valid.any():
        out.scatter_add_(1, cached[valid].unsqueeze(0).expand(mag.shape[0], -1), mag[:, valid])
    return (out / max_force_n).clamp(0.0, 1.0)


def five_finger_contact_binary(env, sensor_name: str = "pad_object_contact") -> torch.Tensor:
    """Binary [B, 5] contact mask per finger (true if any pad on that finger touches object)."""
    sensor = env.scene[sensor_name]
    cached = getattr(sensor, "_rysen_finger_map", None)
    if cached is None or cached.device != env.device:
        finger_idx = {f: i for i, f in enumerate(FINGERS)}
        mapping = []
        for gname in sensor.primary_names:
            base = gname.split("/")[-1]
            m = re.match(r"right_(thumb|index|middle|ring|pinky)_tactile", base)
            mapping.append(finger_idx[m.group(1)] if m else -1)
        cached = torch.tensor(mapping, dtype=torch.long, device=env.device)
        sensor._rysen_finger_map = cached
    found = (sensor.data.found > 0).float()
    out = torch.zeros((found.shape[0], len(FINGERS)), device=env.device, dtype=found.dtype)
    valid = cached >= 0
    if valid.any():
        out.scatter_add_(1, cached[valid].unsqueeze(0).expand(found.shape[0], -1), found[:, valid])
    return (out > 0).float()
