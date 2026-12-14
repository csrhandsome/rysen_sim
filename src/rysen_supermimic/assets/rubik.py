"""Articulated Rubik's cube assets: single-axis GPU model & 26-cubie verification model."""

from __future__ import annotations

import math
from functools import partial

import mujoco
from mjlab.entity import EntityCfg


_FACE_COLORS: dict[str, tuple[float, float, float, float]] = {
    "U": (0.96, 0.96, 0.96, 1.0),  # White (+Z)
    "D": (0.98, 0.82, 0.08, 1.0),  # Yellow (-Z)
    "F": (0.12, 0.65, 0.24, 1.0),  # Green (+X)
    "B": (0.12, 0.36, 0.86, 1.0),  # Blue (-X)
    "R": (0.86, 0.16, 0.16, 1.0),  # Red (-Y)
    "L": (0.96, 0.45, 0.06, 1.0),  # Orange (+Y)
    "core": (0.12, 0.12, 0.14, 1.0),
}


def _add_cubie_visuals(
    body: mujoco.MjSpecBody,
    *,
    name_prefix: str,
    pos: tuple[float, float, float],
    cubie_size: float,
    faces: tuple[str, ...],
) -> None:
    """Add dark plastic cubie visual + colored face stickers (contype=0)."""
    half = cubie_size * 0.475
    body.add_geom(
        name=f"{name_prefix}_body",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=list(pos),
        size=[half, half, half],
        rgba=list(_FACE_COLORS["core"]),
        group=1,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    sticker = half * 0.82
    thick = 0.0005
    offsets = {
        "U": ([0.0, 0.0, half], [sticker, sticker, thick]),
        "D": ([0.0, 0.0, -half], [sticker, sticker, thick]),
        "F": ([half, 0.0, 0.0], [thick, sticker, sticker]),
        "B": ([-half, 0.0, 0.0], [thick, sticker, sticker]),
        "L": ([0.0, half, 0.0], [sticker, thick, sticker]),
        "R": ([0.0, -half, 0.0], [sticker, thick, sticker]),
    }
    for face in faces:
        off, size = offsets[face]
        body.add_geom(
            name=f"{name_prefix}_{face}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]],
            size=size,
            rgba=list(_FACE_COLORS[face]),
            group=1,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )


def get_single_axis_rubik_spec(
    *,
    edge: float = 0.056,
    total_mass: float = 0.105,
    hinge_damping: float = 0.004,
    hinge_frictionloss: float = 0.006,
    friction: tuple[float, float, float] = (1.1, 0.008, 0.0002),
) -> mujoco.MjSpec:
    """Build a 2-body single-axis articulated Rubik's cube (lower 2 layers + rotating top layer).

    The internal ``face_hinge`` is unactuated; fingers must physically hold
    ``rubik_base`` while applying tangential torque to ``top_layer``.
    """
    if not math.isfinite(edge) or edge <= 0.02:
        raise ValueError(f"Invalid Rubik edge: {edge}")
    if not math.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError(f"Invalid Rubik mass: {total_mass}")

    spec = mujoco.MjSpec()
    spec.modelname = "rubik_single_axis"
    cubie_size = edge / 3.0
    half_edge = edge / 2.0
    gap = 0.0004

    base = spec.worldbody.add_body(name="rubik_base", pos=[0.0, 0.0, 0.0])
    base.add_freejoint(name="rubik_freejoint")
    base.add_site(name="cube_center", pos=[0.0, 0.0, 0.0], size=[0.003, 0.003, 0.003], group=4)
    base.add_site(name="base_marker", pos=[half_edge, 0.0, -cubie_size * 0.5], size=[0.003, 0.003, 0.003], group=4)

    base_mass = total_mass * (2.0 / 3.0)
    top_mass = total_mass * (1.0 / 3.0)

    # Lower 2 layers occupy z in [-half_edge, +cubie_size/2 - gap].
    base_col_half_z = cubie_size - gap * 0.5
    base_col_center_z = -cubie_size * 0.5 - gap * 0.5
    base.add_geom(
        name="lower_layers_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, base_col_center_z],
        size=[half_edge, half_edge, base_col_half_z],
        mass=base_mass,
        rgba=[0.1, 0.1, 0.1, 0.0],
        group=3,
        contype=1,
        conaffinity=3,
        condim=4,
        friction=list(friction),
    )

    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0):
                faces = []
                if iz == -1:
                    faces.append("D")
                if ix == 1:
                    faces.append("F")
                elif ix == -1:
                    faces.append("B")
                if iy == 1:
                    faces.append("L")
                elif iy == -1:
                    faces.append("R")
                _add_cubie_visuals(
                    base,
                    name_prefix=f"cubie_b_{ix}_{iy}_{iz}",
                    pos=(ix * cubie_size, iy * cubie_size, iz * cubie_size),
                    cubie_size=cubie_size,
                    faces=tuple(faces),
                )

    # Top layer centered at z = +cubie_size (i.e., z in [cubie_size/2 + gap, +half_edge]).
    top = base.add_body(name="top_layer", pos=[0.0, 0.0, cubie_size])
    top.add_joint(
        name="face_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        limited=False,
        armature=1e-4,
        damping=hinge_damping,
        frictionloss=hinge_frictionloss,
    )
    top.add_site(name="face_marker", pos=[half_edge, 0.0, 0.0], size=[0.003, 0.003, 0.003], group=4)
    top.add_geom(
        name="top_layer_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, gap * 0.5],
        size=[half_edge, half_edge, cubie_size * 0.5 - gap * 0.5],
        mass=top_mass,
        rgba=[0.1, 0.1, 0.1, 0.0],
        group=3,
        contype=1,
        conaffinity=3,
        condim=4,
        friction=list(friction),
    )
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            faces = ["U"]
            if ix == 1:
                faces.append("F")
            elif ix == -1:
                faces.append("B")
            if iy == 1:
                faces.append("L")
            elif iy == -1:
                faces.append("R")
            _add_cubie_visuals(
                top,
                name_prefix=f"cubie_t_{ix}_{iy}",
                pos=(ix * cubie_size, iy * cubie_size, 0.0),
                cubie_size=cubie_size,
                faces=tuple(faces),
            )

    spec.add_exclude(bodyname1="rubik_base", bodyname2="top_layer")
    return spec


def get_single_axis_rubik_cfg(
    *,
    edge: float = 0.056,
    total_mass: float = 0.105,
    hinge_damping: float = 0.004,
    hinge_frictionloss: float = 0.006,
) -> EntityCfg:
    return EntityCfg(
        spec_fn=partial(
            get_single_axis_rubik_spec,
            edge=edge,
            total_mass=total_mass,
            hinge_damping=hinge_damping,
            hinge_frictionloss=hinge_frictionloss,
        )
    )


def get_multi_face_rubik_spec(
    *,
    edge: float = 0.056,
    total_mass: float = 0.105,
    hinge_damping: float = 0.004,
    hinge_frictionloss: float = 0.006,
    active_face: str = "U",
    cubie_colors: dict[tuple[int, int, int], dict[str, str]] | None = None,
) -> mujoco.MjSpec:
    """Build a 2-body dynamic-layer 3x3x3 Rubik's cube with selectable active face (U/D/L/R/F/B).

    All 26 cubies carry sticker colors reflecting the current logical cube state,
    while the 9 cubies belonging to ``active_face`` are mounted on the hinged layer
    and the remaining 17 cubies form the base body.
    """
    face_axes = {
        "U": (2, 1, (0.0, 0.0, 1.0)),
        "D": (2, -1, (0.0, 0.0, -1.0)),
        "F": (0, 1, (1.0, 0.0, 0.0)),
        "B": (0, -1, (-1.0, 0.0, 0.0)),
        "L": (1, 1, (0.0, 1.0, 0.0)),
        "R": (1, -1, (0.0, -1.0, 0.0)),
    }
    if active_face not in face_axes:
        raise ValueError(f"Unknown active_face {active_face!r}")
    axis_idx, layer_sign, joint_axis = face_axes[active_face]

    spec = mujoco.MjSpec()
    spec.modelname = f"rubik_dynamic_{active_face}"
    cubie_size = edge / 3.0
    half_edge = edge / 2.0
    gap = 0.0004

    base = spec.worldbody.add_body(name="rubik_base", pos=[0.0, 0.0, 0.0])
    base.add_freejoint(name="rubik_freejoint")
    base.add_site(name="cube_center", pos=[0.0, 0.0, 0.0], size=[0.003, 0.003, 0.003], group=4)

    base_size = [half_edge, half_edge, half_edge]
    base_size[axis_idx] = cubie_size - gap * 0.5
    base_pos = [0.0, 0.0, 0.0]
    base_pos[axis_idx] = -layer_sign * (cubie_size * 0.5 + gap * 0.5)
    base.add_geom(
        name="lower_layers_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=base_pos,
        size=base_size,
        mass=total_mass * (2.0 / 3.0),
        rgba=[0.1, 0.1, 0.1, 0.0],
        group=3,
        contype=1,
        conaffinity=3,
        condim=4,
    )

    top_center = [0.0, 0.0, 0.0]
    top_center[axis_idx] = layer_sign * cubie_size
    top = base.add_body(name="top_layer", pos=top_center)
    top.add_joint(
        name="face_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=list(joint_axis),
        limited=False,
        armature=1e-4,
        damping=hinge_damping,
        frictionloss=hinge_frictionloss,
    )
    top_size = [half_edge, half_edge, half_edge]
    top_size[axis_idx] = cubie_size * 0.5 - gap * 0.5
    top_pos = [0.0, 0.0, 0.0]
    top_pos[axis_idx] = layer_sign * (gap * 0.5)
    top.add_geom(
        name="top_layer_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=top_pos,
        size=top_size,
        mass=total_mass * (1.0 / 3.0),
        rgba=[0.1, 0.1, 0.1, 0.0],
        group=3,
        contype=1,
        conaffinity=3,
        condim=4,
    )

    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                if (ix, iy, iz) == (0, 0, 0):
                    continue
                coord = (ix, iy, iz)
                default_faces = []
                if iz == 1:
                    default_faces.append("U")
                elif iz == -1:
                    default_faces.append("D")
                if ix == 1:
                    default_faces.append("F")
                elif ix == -1:
                    default_faces.append("B")
                if iy == 1:
                    default_faces.append("L")
                elif iy == -1:
                    default_faces.append("R")

                in_top = coord[axis_idx] == layer_sign
                target_body = top if in_top else base
                rel_pos = (
                    (ix - (layer_sign if axis_idx == 0 and in_top else 0)) * cubie_size,
                    (iy - (layer_sign if axis_idx == 1 and in_top else 0)) * cubie_size,
                    (iz - (layer_sign if axis_idx == 2 and in_top else 0)) * cubie_size,
                )
                if cubie_colors is not None and coord in cubie_colors:
                    # Use mapped sticker colors while keeping geometric face placement.
                    half = cubie_size * 0.475
                    target_body.add_geom(
                        name=f"cubie_{ix}_{iy}_{iz}_body",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=list(rel_pos),
                        size=[half, half, half],
                        rgba=list(_FACE_COLORS["core"]),
                        group=1,
                        contype=0,
                        conaffinity=0,
                        mass=0.0,
                    )
                    sticker = half * 0.82
                    thick = 0.0005
                    offsets = {
                        "U": ([0.0, 0.0, half], [sticker, sticker, thick]),
                        "D": ([0.0, 0.0, -half], [sticker, sticker, thick]),
                        "F": ([half, 0.0, 0.0], [thick, sticker, sticker]),
                        "B": ([-half, 0.0, 0.0], [thick, sticker, sticker]),
                        "L": ([0.0, half, 0.0], [sticker, thick, sticker]),
                        "R": ([0.0, -half, 0.0], [sticker, thick, sticker]),
                    }
                    for geom_face, color_face in cubie_colors[coord].items():
                        off, size = offsets[geom_face]
                        target_body.add_geom(
                            name=f"cubie_{ix}_{iy}_{iz}_{geom_face}",
                            type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[rel_pos[0] + off[0], rel_pos[1] + off[1], rel_pos[2] + off[2]],
                            size=size,
                            rgba=list(_FACE_COLORS[color_face]),
                            group=1,
                            contype=0,
                            conaffinity=0,
                            mass=0.0,
                        )
                else:
                    _add_cubie_visuals(
                        target_body,
                        name_prefix=f"cubie_{ix}_{iy}_{iz}",
                        pos=rel_pos,
                        cubie_size=cubie_size,
                        faces=tuple(default_faces),
                    )

    spec.add_exclude(bodyname1="rubik_base", bodyname2="top_layer")
    return spec
