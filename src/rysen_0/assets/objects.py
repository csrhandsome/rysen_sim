"""Tabletop rigid object and table EntityCfg helpers."""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.entity import EntityCfg

REPO_ROOT = Path(__file__).resolve().parents[3]
BASIC_OBJECTS_DIR = REPO_ROOT / "assets/objects/basic"
DGN_5K_DIR = REPO_ROOT / "assets/objects/DGN_5k"


def get_cylinder_spec(
    radius: float = 0.042,
    half_height: float = 0.12,
    mass: float = 0.30,
    friction: tuple[float, float, float] = (1.8, 0.01, 0.001),
) -> mujoco.MjSpec:
    """Tall graspable cylinder matching rysen-description/examples/scene/cylinder.xml."""
    spec = mujoco.MjSpec()
    spec.modelname = "cylinder"
    body = spec.worldbody.add_body(name="cylinder", pos=[0.0, 0.0, half_height])
    body.add_freejoint(name="cylinder_free")
    body.add_geom(
        name="cylinder_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius, half_height, 0.0],
        rgba=[0.75, 0.55, 0.3, 1.0],
        condim=3,
        friction=list(friction),
        mass=mass,
    )
    return spec


def get_cube_spec(
    half_extent: float = 0.025,
    mass: float = 0.10,
    friction: tuple[float, float, float] = (1.6, 0.01, 0.001),
) -> mujoco.MjSpec:
    """Rigid cube for tabletop grasping and reorientation."""
    spec = mujoco.MjSpec()
    spec.modelname = "cube"
    body = spec.worldbody.add_body(name="cube", pos=[0.0, 0.0, half_extent])
    body.add_freejoint(name="cube_free")
    body.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_extent, half_extent, half_extent],
        rgba=[0.2, 0.5, 0.85, 1.0],
        condim=3,
        friction=list(friction),
        mass=mass,
    )
    return spec


def get_table_spec(
    size: tuple[float, float, float] = (0.6, 0.6, 0.02),
    surface_z: float = 0.0,
) -> mujoco.MjSpec:
    """Static tabletop surface whose top lies at ``surface_z``."""
    spec = mujoco.MjSpec()
    spec.modelname = "table"
    body = spec.worldbody.add_body(name="table", pos=[0.0, 0.0, surface_z - size[2]])
    body.add_geom(
        name="table_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(size),
        rgba=[0.82, 0.78, 0.72, 1.0],
        condim=3,
        friction=[1.0, 0.01, 0.001],
    )
    return spec


def get_object_cfg(name: str = "cylinder", **kwargs) -> EntityCfg:
    """Return an EntityCfg for a built-in basic object or XML asset."""
    if name == "cylinder":
        half_height = float(kwargs.get("half_height", 0.12))
        return EntityCfg(
            spec_fn=lambda: get_cylinder_spec(**kwargs),
            init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, half_height)),
        )
    if name == "cube":
        half_extent = float(kwargs.get("half_extent", 0.025))
        return EntityCfg(
            spec_fn=lambda: get_cube_spec(**kwargs),
            init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, half_extent)),
        )
    if name.startswith("dgn:"):
        return get_dgn5k_object_cfg(name.removeprefix("dgn:"), **kwargs)
    xml_path = BASIC_OBJECTS_DIR / f"{name}.xml"
    if not xml_path.is_file():
        raise ValueError(f"Unknown basic object '{name}' (checked {xml_path})")
    return EntityCfg(spec_fn=lambda: mujoco.MjSpec.from_file(str(xml_path.resolve())))


def get_dgn5k_object_cfg(
    object_id: str,
    *,
    scale: float = 0.08,
    mass: float = 0.12,
    pose_index: int = 0,
    friction: tuple[float, float, float] = (1.4, 0.01, 0.001),
) -> EntityCfg:
    """Load a pre-processed CoACD object from assets/objects/DGN_5k."""
    import json

    obj_dir = DGN_5K_DIR / "processed_data" / object_id
    xml_path = obj_dir / "urdf" / "coacd.xml"
    pose_path = obj_dir / "info" / "tabletop_pose.json"
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing DGN_5k coacd.xml: {xml_path}")

    poses = json.loads(pose_path.read_text(encoding="utf-8")) if pose_path.is_file() else []
    pose = poses[pose_index] if poses else [0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]
    init_pos = (float(pose[0]) * scale, float(pose[1]) * scale, float(pose[2]) * scale)
    init_rot = tuple(float(v) for v in pose[3:7])

    def _build_spec() -> mujoco.MjSpec:
        spec = mujoco.MjSpec.from_file(str(xml_path.resolve()))
        mesh_root = xml_path.parent.resolve()
        spec.modelfiledir = str(mesh_root)
        for mesh in spec.meshes:
            if mesh.file:
                mesh.file = str((mesh_root / mesh.file).resolve())
            mesh.scale = [scale, scale, scale]
        body = spec.body("object")
        body.add_freejoint(name="object_free")
        coll_geoms = [g for g in spec.geoms if g.contype != 0]
        per_mass = mass / max(1, len(coll_geoms))
        for g in coll_geoms:
            g.mass = per_mass
            g.condim = 3
            g.friction = list(friction)
        return spec

    return EntityCfg(
        spec_fn=_build_spec,
        init_state=EntityCfg.InitialStateCfg(pos=init_pos, rot=init_rot),
    )
