"""Pen assets for Rysen APEX pen spinning (aruco_pen250 + parametric curriculum pen)."""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PEN_XML = (
    REPO_ROOT
    / "third_party"
    / "Dex-Supermimic"
    / "src"
    / "dex_supermimic"
    / "assets"
    / "resources"
    / "aruco_pen250"
    / "xmls"
    / "pen_tracking.xml"
)


def _compute_pen_inertia(
    *,
    radius: float,
    total_length: float,
    mass: float,
    end_cap_length: float = 0.036,
    end_cap_width: float = 0.018,
    end_mass_ratio: float = 0.5,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute diagonal inertia and COM offset for shaft + two end markers along +X."""
    shaft_length = max(total_length - 2.0 * end_cap_length, 0.02)
    end_center = total_length / 2.0 - end_cap_length / 2.0
    shaft_vol = math.pi * radius * radius * shaft_length
    box_vol = end_cap_width * end_cap_width * end_cap_length
    density = mass / (shaft_vol + 2.0 * box_vol)
    shaft_mass = density * shaft_vol
    total_end_mass = 2.0 * density * box_vol
    bottom_mass = total_end_mass * (1.0 - end_mass_ratio)
    top_mass = total_end_mass * end_mass_ratio

    com_x = ((top_mass - bottom_mass) * end_center) / mass
    axial = (
        shaft_mass * radius * radius / 2.0
        + total_end_mass * (end_cap_width**2 + end_cap_width**2) / 12.0
    )
    transverse = (
        shaft_mass * (3.0 * radius**2 + shaft_length**2) / 12.0
        + shaft_mass * com_x**2
        + bottom_mass * ((end_cap_width**2 + end_cap_length**2) / 12.0 + (-end_center - com_x) ** 2)
        + top_mass * ((end_cap_width**2 + end_cap_length**2) / 12.0 + (end_center - com_x) ** 2)
    )
    return (axial, transverse, transverse), (com_x, 0.0, 0.0)


def get_parametric_pen_spec(
    *,
    length: float = 0.250,
    diameter: float = 0.0149,
    mass: float = 0.030,
    friction: tuple[float, float, float] = (0.9, 0.008, 0.0002),
    end_mass_ratio: float = 0.5,
) -> mujoco.MjSpec:
    """Build a parametric pen with shaft along +X and distinct bottom/top visual caps."""
    if not math.isfinite(length) or length <= 0.08:
        raise ValueError(f"Pen length must be > 0.08 m, got {length}")
    if not math.isfinite(diameter) or diameter <= 0.004:
        raise ValueError(f"Pen diameter must be > 0.004 m, got {diameter}")
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"Pen mass must be positive, got {mass}")

    radius = diameter / 2.0
    end_cap_length = 0.036
    end_cap_width = max(diameter * 1.15, 0.014)
    shaft_length = length - 2.0 * end_cap_length
    half_shaft = shaft_length / 2.0
    end_center = length / 2.0 - end_cap_length / 2.0
    inertia, com_pos = _compute_pen_inertia(
        radius=radius,
        total_length=length,
        mass=mass,
        end_cap_length=end_cap_length,
        end_cap_width=end_cap_width,
        end_mass_ratio=end_mass_ratio,
    )

    spec = mujoco.MjSpec()
    spec.modelname = "parametric_pen"
    body = spec.worldbody.add_body(name="cube", pos=[0.0, 0.0, 0.0])
    body.explicitinertial = 1
    body.mass = mass
    body.ipos = list(com_pos)
    body.iquat = [1.0, 0.0, 0.0, 0.0]
    body.inertia = list(inertia)
    body.add_freejoint(name="cube_freejoint")
    body.add_site(name="cube_center", pos=[0.0, 0.0, 0.0], size=[0.003, 0.003, 0.003], group=4)

    shaft = body.add_geom(
        name="cube",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=[-half_shaft, 0.0, 0.0, half_shaft, 0.0, 0.0],
        size=[radius, 0.0, 0.0],
        rgba=[0.92, 0.92, 0.94, 1.0],
        group=2,
        contype=1,
        conaffinity=3,
        condim=4,
        friction=list(friction),
    )
    del shaft

    cap_half = [end_cap_width / 2.0, end_cap_width / 2.0, end_cap_length / 2.0]
    rot_x = [0.7071067811865476, 0.0, 0.7071067811865476, 0.0]
    body.add_geom(
        name="A_bottom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-end_center, 0.0, 0.0],
        quat=rot_x,
        size=cap_half,
        rgba=[0.18, 0.45, 0.88, 1.0],
        group=2,
        contype=1,
        conaffinity=3,
        condim=4,
        friction=list(friction),
    )
    body.add_geom(
        name="A_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[end_center, 0.0, 0.0],
        quat=rot_x,
        size=cap_half,
        rgba=[0.90, 0.30, 0.22, 1.0],
        group=2,
        contype=1,
        conaffinity=3,
        condim=4,
        friction=list(friction),
    )
    return spec


def get_tracking_pen_spec(
    *,
    mass: float = 0.030,
    length: float | None = None,
    diameter: float | None = None,
    use_aruco_xml: bool = True,
) -> mujoco.MjSpec:
    """Load the aruco_pen250 asset (when available and default dimensions) or parametric pen."""
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError(f"Invalid pen mass: {mass}")
    if use_aruco_xml and DEFAULT_PEN_XML.is_file() and length is None and diameter is None:
        spec = mujoco.MjSpec.from_file(str(DEFAULT_PEN_XML.resolve()))
        tex_dir = (DEFAULT_PEN_XML.parent / "../textures").resolve()
        spec.modelfiledir = str(DEFAULT_PEN_XML.parent.resolve())
        for tex in spec.textures:
            for attr in ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback"):
                val = getattr(tex, attr, "")
                if val:
                    setattr(tex, attr, str((tex_dir / val).resolve()))
        source = spec.compile().body("cube")
        body = spec.body("cube")
        body.explicitinertial = 1
        body.mass = mass
        body.ipos = source.ipos.copy()
        body.iquat = source.iquat.copy()
        body.inertia = source.inertia.copy() * (mass / float(source.mass[0]))
        for geom in body.geoms:
            geom.condim = 4
            geom.conaffinity = 3
        return spec

    return get_parametric_pen_spec(
        length=0.250 if length is None else length,
        diameter=0.0149 if diameter is None else diameter,
        mass=mass,
    )


def get_pen_cfg(
    *,
    mass: float = 0.030,
    length: float | None = None,
    diameter: float | None = None,
    use_aruco_xml: bool = True,
) -> EntityCfg:
    return EntityCfg(
        spec_fn=partial(
            get_tracking_pen_spec,
            mass=mass,
            length=length,
            diameter=diameter,
            use_aruco_xml=use_aruco_xml,
        )
    )
