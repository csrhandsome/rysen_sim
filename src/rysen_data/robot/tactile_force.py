"""Dual-channel tactile (619 taxels + 16 pads + 5 fingers) and MuJoCo-Warp force extractors."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg

from .apex_model import FINGER_NAMES, FINGER_PAD_MAP, TACTILE_PAD_BODIES

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.scene import Scene
    from mjlab.sim import Simulation

TACTILE_PAD_PATTERN = r"right_(palm_tactile|(thumb|index|middle|ring|pinky)_tactile[0-2])"
TACTILE_POINT_PATTERN = r"right_(palm|thumb|index|middle|ring|pinky)_tactile[0-2]?_point_\d+"


def build_tactile_sensor_cfgs(
    *,
    robot_entity: str = "robot",
    object_entity: str = "object",
    include_619: bool = True,
) -> tuple[ContactSensorCfg, ...]:
    """Configure object-filtered and net tactile contact sensors.

    Explicitly uses secondary_policy='first' for object-filtered channels because
    mjlab treats secondary_policy='any' as no secondary filter at all.
    """
    obj_match = ContactMatch(mode="body", pattern="object", entity=object_entity)
    cfgs: list[ContactSensorCfg] = [
        ContactSensorCfg(
            name="tactile_pad_obj",
            primary=ContactMatch(mode="body", pattern=TACTILE_PAD_PATTERN, entity=robot_entity),
            secondary=obj_match,
            secondary_policy="first",
            fields=("found", "force", "pos"),
            reduce="netforce",
            global_frame=True,
        ),
        ContactSensorCfg(
            name="tactile_pad_net",
            primary=ContactMatch(mode="body", pattern=TACTILE_PAD_PATTERN, entity=robot_entity),
            secondary=None,
            fields=("found", "force"),
            reduce="netforce",
            global_frame=True,
        ),
    ]
    if include_619:
        cfgs.extend(
            [
                ContactSensorCfg(
                    name="tactile_619_obj",
                    primary=ContactMatch(
                        mode="geom", pattern=TACTILE_POINT_PATTERN, entity=robot_entity
                    ),
                    secondary=obj_match,
                    secondary_policy="first",
                    fields=("found", "force"),
                    reduce="maxforce",
                    num_slots=1,
                ),
                ContactSensorCfg(
                    name="tactile_619_net",
                    primary=ContactMatch(
                        mode="geom", pattern=TACTILE_POINT_PATTERN, entity=robot_entity
                    ),
                    secondary=None,
                    fields=("found", "force"),
                    reduce="maxforce",
                    num_slots=1,
                ),
            ]
        )
    return tuple(cfgs)


def _strip_prefix(name: str) -> str:
    return name.split("/")[-1]


def _get_pad_perm(sensor: ContactSensor) -> list[int]:
    """Map canonical TACTILE_PAD_BODIES order -> sensor.primary_names index."""
    cached = getattr(sensor, "_rysen_pad_perm", None)
    if cached is not None:
        return cached
    name_to_idx = {_strip_prefix(n): idx for idx, n in enumerate(sensor.primary_names)}
    perm = [name_to_idx[pad] for pad in TACTILE_PAD_BODIES]
    sensor._rysen_pad_perm = perm  # type: ignore[attr-defined]
    return perm


def _get_619_perm(sensor: ContactSensor) -> list[int]:
    """Canonical deterministic ordering of 619 taxels matching TACTILE_PAD_BODIES + taxel id."""
    cached = getattr(sensor, "_rysen_619_perm", None)
    if cached is not None:
        return cached
    pad_rank = {pad: idx for idx, pad in enumerate(TACTILE_PAD_BODIES)}

    def sort_key(item: tuple[int, str]) -> tuple[int, int]:
        short = _strip_prefix(item[1])
        m = re.match(r"^(.*)_point_(\d+)$", short)
        if m is None:
            return (999, item[0])
        return (pad_rank.get(m.group(1), 999), int(m.group(2)))

    ordered = sorted(enumerate(sensor.primary_names), key=sort_key)
    perm = [idx for idx, _ in ordered]
    sensor._rysen_619_perm = perm  # type: ignore[attr-defined]
    return perm


def get_canonical_619_names(sensor: ContactSensor) -> list[str]:
    """Return sorted 619 taxel names without entity prefix."""
    perm = _get_619_perm(sensor)
    return [_strip_prefix(sensor.primary_names[i]) for i in perm]


def extract_tactile_and_forces(
    scene: Scene,
    sim: Simulation,
    robot: Entity,
    *,
    include_619: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract synchronized tactile forces, contact positions, actuator forces, and joint torques."""
    pad_obj: ContactSensor = scene["tactile_pad_obj"]
    pad_net: ContactSensor = scene["tactile_pad_net"]

    perm_obj = _get_pad_perm(pad_obj)
    perm_net = _get_pad_perm(pad_net)

    pad_obj_data = pad_obj.data
    pad_net_data = pad_net.data
    assert pad_obj_data.force is not None and pad_obj_data.found is not None
    assert pad_net_data.force is not None

    pad_obj_force_w = pad_obj_data.force[:, perm_obj, :]  # (B, 16, 3)
    pad_net_force_w = pad_net_data.force[:, perm_net, :]  # (B, 16, 3)
    pad_obj_valid = pad_obj_data.found[:, perm_obj] > 0  # (B, 16)
    if pad_obj_data.pos is not None:
        pad_obj_pos = pad_obj_data.pos[:, perm_obj, :]
    else:
        pad_obj_pos = torch.zeros_like(pad_obj_force_w)

    # Aggregate 16 pad forces into 5 finger forces (B, 5, 3).
    pad_idx = {pad: idx for idx, pad in enumerate(TACTILE_PAD_BODIES)}
    finger_forces = []
    for finger in FINGER_NAMES:
        cols = [pad_idx[p] for p in FINGER_PAD_MAP[finger]]
        finger_forces.append(pad_obj_force_w[:, cols, :].sum(dim=1))
    finger_obj_force_w = torch.stack(finger_forces, dim=1)  # (B, 5, 3)

    # Robot joint / actuator forces from MuJoCo-Warp: [6 wrist freejoint + 21 hand joints].
    free_v = robot.indexing.free_joint_v_adr  # (6,)
    hand_v = robot.indexing.joint_v_adr  # (21,)
    dof_ids = torch.cat([free_v, hand_v], dim=0) if free_v.numel() > 0 else hand_v  # (27,)
    act_ids = robot.indexing.ctrl_ids  # (16,)

    out: dict[str, torch.Tensor] = {
        "tactile_pad_obj_force_w": pad_obj_force_w,
        "tactile_pad_net_force_w": pad_net_force_w,
        "tactile_pad_contact_pos": pad_obj_pos,
        "tactile_pad_contact_valid": pad_obj_valid,
        "tactile_finger_obj_force_w": finger_obj_force_w,
        "actuator_force": sim.data.actuator_force[:, act_ids],
        "qfrc_actuator": sim.data.qfrc_actuator[:, dof_ids],
        "qfrc_constraint": sim.data.qfrc_constraint[:, dof_ids],
        "qfrc_bias": sim.data.qfrc_bias[:, dof_ids],
        "qfrc_passive": sim.data.qfrc_passive[:, dof_ids],
        "wrist_wrench_constraint": (
            sim.data.qfrc_constraint[:, free_v]
            if free_v.numel() == 6
            else torch.zeros((pad_obj_force_w.shape[0], 6), device=pad_obj_force_w.device)
        ),
    }

    if include_619:
        s619_obj: ContactSensor = scene["tactile_619_obj"]
        s619_net: ContactSensor = scene["tactile_619_net"]
        perm619_obj = _get_619_perm(s619_obj)
        perm619_net = _get_619_perm(s619_net)
        assert s619_obj.data.force is not None and s619_net.data.force is not None
        # Contact-frame x is normal contact force in Newtons.
        out["tactile_619_obj_normal"] = s619_obj.data.force[:, perm619_obj, 0].clamp_min(0.0)
        out["tactile_619_net_normal"] = s619_net.data.force[:, perm619_net, 0].clamp_min(0.0)

    return out
