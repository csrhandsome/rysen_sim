"""Cube asset helpers for GPU-parallel cube reorientation in MJLab."""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CUBE_XML = (
    REPO_ROOT
    / "third_party"
    / "Dex-Supermimic"
    / "src"
    / "dex_supermimic"
    / "assets"
    / "resources"
    / "inhand_cube"
    / "xmls"
    / "cube.xml"
)


def get_cube_spec(*, edge: float = 0.050, mass: float = 0.100, use_dex_xml: bool = True) -> mujoco.MjSpec:
    """Load the marked Dex-SuperMimic cube (or procedural colored cube) scaled to edge & mass."""
    if not math.isfinite(edge) or edge <= 0.01:
        raise ValueError(f"Invalid cube edge: {edge}")
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"Invalid cube mass: {mass}")

    if use_dex_xml and DEFAULT_CUBE_XML.is_file():
        spec = mujoco.MjSpec.from_file(str(DEFAULT_CUBE_XML.resolve()))
        xml_dir = DEFAULT_CUBE_XML.parent.resolve()
        spec.modelfiledir = str(xml_dir)
        for tex in spec.textures:
            for attr in ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback"):
                val = getattr(tex, attr, "")
                if val:
                    setattr(tex, attr, str((xml_dir / spec.texturedir / val).resolve()))
        for mesh in spec.meshes:
            if mesh.file:
                mesh.file = str((xml_dir / spec.meshdir / mesh.file).resolve())
        for name in ("cube", "cube_visual"):
            geom = spec.geom(name)
            geom.size = [edge / 2.0] * 3
            if name == "cube":
                geom.mass = mass
                geom.condim = 4
                geom.conaffinity = 3
        # Scale visual mesh if present (default mesh is 50mm).
        for mesh in spec.meshes:
            scale = edge / 0.050
            mesh.scale = [scale, scale, scale]
        return spec

    spec = mujoco.MjSpec()
    spec.modelname = "reorient_cube"
    body = spec.worldbody.add_body(name="cube", pos=[0.0, 0.0, 0.0])
    body.add_freejoint(name="cube_freejoint")
    body.add_site(name="cube_center", pos=[0.0, 0.0, 0.0], size=[0.003, 0.003, 0.003], group=4)
    half = edge / 2.0
    body.add_geom(
        name="cube",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half, half, half],
        mass=mass,
        rgba=[0.9, 0.9, 0.9, 1.0],
        condim=4,
        conaffinity=3,
    )
    # Add face stickers for visual orientation clarity.
    sticker = half * 0.78
    thick = 0.0005
    faces = (
        ("face_pos_z", [0, 0, half], [sticker, sticker, thick], [1.0, 1.0, 1.0, 1.0]),
        ("face_neg_z", [0, 0, -half], [sticker, sticker, thick], [1.0, 0.85, 0.1, 1.0]),
        ("face_pos_x", [half, 0, 0], [thick, sticker, sticker], [0.85, 0.15, 0.15, 1.0]),
        ("face_neg_x", [-half, 0, 0], [thick, sticker, sticker], [0.95, 0.45, 0.05, 1.0]),
        ("face_pos_y", [0, half, 0], [sticker, thick, sticker], [0.1, 0.65, 0.25, 1.0]),
        ("face_neg_y", [0, -half, 0], [sticker, thick, sticker], [0.15, 0.35, 0.85, 1.0]),
    )
    for name, pos, size, rgba in faces:
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=rgba,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )
    return spec


def get_cube_cfg(*, edge: float = 0.050, mass: float = 0.100, use_dex_xml: bool = True) -> EntityCfg:
    return EntityCfg(spec_fn=partial(get_cube_spec, edge=edge, mass=mass, use_dex_xml=use_dex_xml))
