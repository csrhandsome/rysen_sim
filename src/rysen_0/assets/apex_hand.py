"""Rysen APEX right hand MJCF + 6-DoF compliant wrist + 619 tactile spheres."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from mjlab.actuator import BuiltinPositionActuatorCfg, XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec import attach_unprefixed

REPO_ROOT = Path(__file__).resolve().parents[3]
RYSEN_MJCF_DIR = REPO_ROOT / "third_party/rysen-description/apex_hand/mjcf"
APEX_RIGHT_TACTILE_XML = (
    RYSEN_MJCF_DIR / "apex_hand_right/apex_hand_right_convex_decomp_tactile.xml"
)
APEX_RIGHT_CONVEX_XML = (
    RYSEN_MJCF_DIR / "apex_hand_right/apex_hand_right_convex_decomp.xml"
)
TACTILE_REMAP_JSON = (
    REPO_ROOT / "third_party/rysen-description/apex_hand/urdf/tactile/remap.json"
)

APEX_FINGER_JOINTS: tuple[str, ...] = tuple(
    f"right_{finger}_j{index}"
    for finger, count in (("thumb", 4), ("index", 3), ("middle", 3), ("ring", 3), ("pinky", 3))
    for index in range(count)
)

WRIST_TRANS_JOINTS: tuple[str, ...] = ("wrist_tx", "wrist_ty", "wrist_tz")
WRIST_ROT_JOINTS: tuple[str, ...] = ("wrist_rx", "wrist_ry", "wrist_rz")
WRIST_JOINTS: tuple[str, ...] = WRIST_TRANS_JOINTS + WRIST_ROT_JOINTS

# Default wrist park origin in world frame (safely above table & away from object at qpos0).
DEFAULT_WRIST_ORIGIN: tuple[float, float, float] = (0.22, -0.12, 0.16)

# Nominal grasp orientation matching rysen-description/examples/grasp_cylinder.py:
# local -x (palm normal) -> world +x, local +y (thumb) -> world +z, local +z (fingers) -> world +y.
CONTACT_QUAT: tuple[float, float, float, float] = (
    0.0,
    0.0,
    float(2.0**-0.5),
    float(2.0**-0.5),
)
# Top-down tabletop palm orientation: Ry(+90 deg) maps local +x (inner palm) -> world -z (down),
# local +z (fingers) -> world +x, local +y -> world +y, keeping wrist Euler XYZ away from gimbal lock.
TOPDOWN_PALM_QUAT: tuple[float, float, float, float] = (
    float(2.0**-0.5),
    0.0,
    float(2.0**-0.5),
    0.0,
)
TOPDOWN_WRIST_ORIGIN: tuple[float, float, float] = (0.0, 0.0, 0.28)
PALM_SHELL_OFFSET = 0.029

# Thumb swung open (~90 deg) ready to approach a tabletop object from +x.
GRASP_FINGER_OPEN: dict[str, float] = {
    "right_thumb_j0": float(np.deg2rad(90.0)),
    "right_.*": 0.0,
}

# Precomputed nominal action scale per finger joint (rad residual around S1 reference).
APEX_FINGER_ACTION_SCALE: dict[str, float] = {
    r"right_.*_j.*": 0.35,
}


def _reset_spec_options(spec: mujoco.MjSpec) -> None:
    """Reset spec.option to MuJoCo defaults so Scene.attach() uses MujocoCfg cleanly."""
    defaults = mujoco.MjSpec().option
    for attr in (
        "timestep",
        "integrator",
        "cone",
        "impratio",
        "solver",
        "iterations",
        "tolerance",
        "ls_iterations",
        "ls_tolerance",
    ):
        setattr(spec.option, attr, getattr(defaults, attr))


def get_apex_hand_spec(
    *,
    tactiles: bool = True,
    wrist_dof: bool = True,
    wrist_origin: tuple[float, float, float] = DEFAULT_WRIST_ORIGIN,
    palm_quat: tuple[float, float, float, float] = CONTACT_QUAT,
    collision: Literal["convex_decomp"] = "convex_decomp",
) -> mujoco.MjSpec:
    """Build an MjSpec for the right APEX hand with optional 6-DoF wrist mount."""
    if collision != "convex_decomp":
        raise ValueError(f"Unsupported collision variant: {collision}")
    xml_path = APEX_RIGHT_TACTILE_XML if tactiles else APEX_RIGHT_CONVEX_XML
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing Rysen MJCF asset: {xml_path}")

    hand_spec = mujoco.MjSpec.from_file(str(xml_path.resolve()))
    # Resolve mesh paths relative to apex_hand_right/ regardless of wrapper spec.
    mesh_root = xml_path.parent.resolve()
    hand_spec.modelfiledir = str(mesh_root)
    for mesh in hand_spec.meshes:
        if mesh.file:
            mesh.file = str((mesh_root / mesh.file).resolve())
    _reset_spec_options(hand_spec)

    if not wrist_dof:
        return hand_spec

    wrapper = mujoco.MjSpec()
    wrapper.modelname = "apex_hand_right_wrist"
    wrapper.compiler.degree = False
    wrapper.modelfiledir = str(mesh_root)

    mount = wrapper.worldbody.add_body(
        name="right_wrist_mount", pos=list(wrist_origin)
    )
    mount.mass = 0.05
    mount.inertia = [1e-4, 1e-4, 1e-4]

    for name, axis in zip(WRIST_TRANS_JOINTS, np.eye(3), strict=True):
        mount.add_joint(
            name=name,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=axis.tolist(),
            limited=True,
            range=[-1.0, 1.0],
            armature=0.05,
            damping=5.0,
        )
    for name, axis in zip(WRIST_ROT_JOINTS, np.eye(3), strict=True):
        mount.add_joint(
            name=name,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=axis.tolist(),
            limited=True,
            range=[-np.pi, np.pi],
            armature=0.005,
            damping=0.5,
        )

    palm_frame = mount.add_frame(pos=[0.0, 0.0, 0.0], quat=list(palm_quat))
    attach_unprefixed(wrapper, hand_spec, palm_frame)
    # Re-copy drops the internal empty-prefix warning stored on wrapper.
    return wrapper.copy()


def get_apex_hand_cfg(
    *,
    tactiles: bool = True,
    wrist_dof: bool = True,
    wrist_origin: tuple[float, float, float] = DEFAULT_WRIST_ORIGIN,
    palm_quat: tuple[float, float, float, float] = CONTACT_QUAT,
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    init_finger_pos: dict[str, float] | None = None,
) -> EntityCfg:
    """Create an mjlab EntityCfg for the right APEX hand."""
    joint_pos = dict(GRASP_FINGER_OPEN if init_finger_pos is None else init_finger_pos)
    actuators: list = [
        XmlActuatorCfg(target_names_expr=(r"right_.*_j\d+$",)),
    ]
    if wrist_dof:
        for name, val in zip(WRIST_TRANS_JOINTS, init_pos, strict=True):
            joint_pos[name] = float(val)
        for name in WRIST_ROT_JOINTS:
            joint_pos[name] = 0.0
        actuators.extend([
            BuiltinPositionActuatorCfg(
                target_names_expr=WRIST_TRANS_JOINTS,
                stiffness=5000.0,
                damping=120.0,
                effort_limit=200.0,
            ),
            BuiltinPositionActuatorCfg(
                target_names_expr=WRIST_ROT_JOINTS,
                stiffness=400.0,
                damping=20.0,
                effort_limit=50.0,
            ),
        ])

    return EntityCfg(
        spec_fn=lambda: get_apex_hand_spec(
            tactiles=tactiles,
            wrist_dof=wrist_dof,
            wrist_origin=wrist_origin,
            palm_quat=palm_quat,
        ),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos=joint_pos,
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(actuators),
            soft_joint_pos_limit_factor=1.0,
        ),
    )
