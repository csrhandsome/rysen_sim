"""Fixed-base MJLab EntityCfg and helpers for the Rysen APEX right hand."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import GeomCfg

from .hand import (
    APEX_ACTIVE_JOINTS,
    APEX_ALL_JOINTS,
    GRASP_TARGET,
    PALM_ORIGIN,
    PALM_QUAT,
    expand_active_to_21,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
APEX_MJCF_DIR = REPO_ROOT / "third_party" / "rysen-description" / "apex_hand" / "mjcf" / "apex_hand_right"
APEX_RIGHT_CONVEX_XML = APEX_MJCF_DIR / "apex_hand_right_convex_decomp.xml"
APEX_RIGHT_TACTILE_XML = APEX_MJCF_DIR / "apex_hand_right_convex_decomp_tactile.xml"

APEX_TACTILE_PAD_GEOMS: tuple[str, ...] = (
    r"^right_palm_tactile_collision$",
    r"^right_(thumb|index|middle|ring|pinky)_tactile[0-2]_collision$",
)
APEX_HARD_LINK_GEOMS: tuple[str, ...] = (
    r"^right_palm_link_collision_\d+$",
    r"^right_(thumb|index|middle|ring|pinky)_link[0-4]_collision_\d+$",
)
APEX_FINGER_CONTACT_GEOMS: tuple[str, ...] = (
    r"^right_(thumb|index|middle|ring|pinky)_tactile[0-2]_collision$",
    r"^right_(thumb|index|middle|ring|pinky)_link[1-4]_collision_\d+$",
)
APEX_ALL_CONTACT_GEOMS: tuple[str, ...] = APEX_TACTILE_PAD_GEOMS + APEX_HARD_LINK_GEOMS

# Default palm-up orientation used for cube reorientation & pen spin (palm normal -> +Z, fingers -> +X).
APEX_PALM_UP_POSE_W: tuple[float, ...] = PALM_ORIGIN + PALM_QUAT

# Slightly tilted palm-up-forward orientation comfortable for pen spinning.
APEX_PEN_WRIST_ORIGIN: tuple[float, float, float] = (0.0, 0.0, 0.45)
APEX_PEN_PALM_QUAT: tuple[float, float, float, float] = PALM_QUAT


def _reset_spec_options(spec: mujoco.MjSpec) -> None:
    """Reset spec.option to MuJoCo defaults so mjlab Scene merges cleanly."""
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


def get_apex_fixed_spec(
    *,
    tactiles_619: bool = False,
    exclude_thumb_palm_collision: bool = False,
    actuator_kp: float | None = None,
    actuator_kv: float | None = None,
) -> mujoco.MjSpec:
    """Load fixed-base right Rysen APEX hand MJCF with resolved meshes."""
    xml_path = APEX_RIGHT_TACTILE_XML if tactiles_619 else APEX_RIGHT_CONVEX_XML
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing Rysen MJCF asset: {xml_path}")
    spec = mujoco.MjSpec.from_file(str(xml_path.resolve()))
    mesh_root = xml_path.parent.resolve()
    spec.modelfiledir = str(mesh_root)
    for mesh in spec.meshes:
        if mesh.file:
            mesh.file = str((mesh_root / mesh.file).resolve())
    _reset_spec_options(spec)
    if exclude_thumb_palm_collision:
        spec.add_exclude(bodyname1="right_palm_link", bodyname2="right_thumb_link1")
        spec.add_exclude(bodyname1="right_palm_tactile", bodyname2="right_thumb_link0")
        spec.add_exclude(bodyname1="right_palm_tactile", bodyname2="right_thumb_link1")
    if actuator_kp is not None or actuator_kv is not None:
        for act in spec.actuators:
            if actuator_kp is not None:
                act.gainprm[0] = float(actuator_kp)
                act.biasprm[1] = -float(actuator_kp)
            if actuator_kv is not None:
                act.biasprm[2] = -float(actuator_kv)
    return spec


def default_grasp_joint_pos() -> dict[str, float]:
    """Initial 21-DoF joint dictionary matching GRASP_TARGET."""
    q21 = expand_active_to_21(GRASP_TARGET)
    return {name: float(val) for name, val in zip(APEX_ALL_JOINTS, q21, strict=True)}


def get_apex_mjlab_cfg(
    *,
    palm_pos: tuple[float, float, float] = PALM_ORIGIN,
    palm_quat: tuple[float, float, float, float] = PALM_QUAT,
    init_joint_pos: dict[str, float] | None = None,
    tactiles_619: bool = False,
    condim: int = 4,
    friction: tuple[float, float, float] = (1.2, 0.008, 0.0002),
    solref: tuple[float, float] = (0.02, 1.0),
    solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0),
    exclude_thumb_palm_collision: bool = False,
    actuator_kp: float | None = None,
    actuator_kv: float | None = None,
) -> EntityCfg:
    """Build a fixed-base mjlab EntityCfg for the right Rysen APEX hand."""
    joint_pos = default_grasp_joint_pos() if init_joint_pos is None else dict(init_joint_pos)
    return EntityCfg(
        spec_fn=partial(
            get_apex_fixed_spec,
            tactiles_619=tactiles_619,
            exclude_thumb_palm_collision=exclude_thumb_palm_collision,
            actuator_kp=actuator_kp,
            actuator_kv=actuator_kv,
        ),
        init_state=EntityCfg.InitialStateCfg(
            pos=palm_pos,
            rot=palm_quat,
            joint_pos=joint_pos,
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=(r"right_.*_j\d+$",)),),
            soft_joint_pos_limit_factor=1.0,
        ),
        geoms=(
            GeomCfg(
                geom_names_expr=APEX_TACTILE_PAD_GEOMS,
                condim=condim,
                priority=1,
                friction=friction,
                solref=solref,
                solimp=solimp,
            ),
            GeomCfg(
                geom_names_expr=APEX_HARD_LINK_GEOMS,
                condim=condim,
                priority=1,
                friction=(friction[0] * 0.85, friction[1], friction[2]),
                solref=solref,
                solimp=solimp,
            ),
        ),
    )


def active_joint_pattern() -> tuple[str, ...]:
    return APEX_ACTIVE_JOINTS
