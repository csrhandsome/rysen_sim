"""Native Rysen APEX right hand MJCF loader, SE(3) mocap-weld wrist rigging, and model verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

REPO_ROOT = Path(__file__).resolve().parents[3]
RYSEN_MJCF_DIR = REPO_ROOT / "third_party" / "rysen-description" / "apex_hand" / "mjcf"
APEX_RIGHT_CONVEX_XML = (
    RYSEN_MJCF_DIR / "apex_hand_right" / "apex_hand_right_convex_decomp.xml"
)
APEX_RIGHT_CONVEX_TACTILE_XML = (
    RYSEN_MJCF_DIR / "apex_hand_right" / "apex_hand_right_convex_decomp_tactile.xml"
)
TACTILE_REMAP_JSON = (
    REPO_ROOT / "third_party" / "rysen-description" / "apex_hand" / "urdf" / "tactile" / "remap.json"
)

FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

# Exact 16 active actuators in MJCF order.
ACTIVE_FINGER_JOINTS: tuple[str, ...] = (
    "right_thumb_j0",
    "right_thumb_j1",
    "right_thumb_j2",
    "right_thumb_j3",
    "right_index_j0",
    "right_index_j1",
    "right_index_j2",
    "right_middle_j0",
    "right_middle_j1",
    "right_middle_j2",
    "right_ring_j0",
    "right_ring_j1",
    "right_ring_j2",
    "right_pinky_j0",
    "right_pinky_j1",
    "right_pinky_j2",
)

# Exact 5 coupled passive joints (1:1 mimic via <equality><joint>).
COUPLED_FINGER_JOINTS: tuple[str, ...] = (
    "right_thumb_j4",
    "right_index_j3",
    "right_middle_j3",
    "right_ring_j3",
    "right_pinky_j3",
)

# Exact 21 joints in MJCF kinematic tree order.
ALL_HAND_JOINTS: tuple[str, ...] = (
    "right_thumb_j0",
    "right_thumb_j1",
    "right_thumb_j2",
    "right_thumb_j3",
    "right_thumb_j4",
    "right_index_j0",
    "right_index_j1",
    "right_index_j2",
    "right_index_j3",
    "right_middle_j0",
    "right_middle_j1",
    "right_middle_j2",
    "right_middle_j3",
    "right_ring_j0",
    "right_ring_j1",
    "right_ring_j2",
    "right_ring_j3",
    "right_pinky_j0",
    "right_pinky_j1",
    "right_pinky_j2",
    "right_pinky_j3",
)

# (driver_joint, coupled_mimic_joint) pairs matching <equality><joint polycoef="0 1 0 0 0"/>.
COUPLING_PAIRS: tuple[tuple[str, str], ...] = (
    ("right_thumb_j3", "right_thumb_j4"),
    ("right_index_j2", "right_index_j3"),
    ("right_middle_j2", "right_middle_j3"),
    ("right_ring_j2", "right_ring_j3"),
    ("right_pinky_j2", "right_pinky_j3"),
)

# Unidirectional tendon pull-only actuators (forcerange="0 1", torsion spring return).
PULL_ONLY_JOINTS: tuple[str, ...] = (
    "right_thumb_j3",
    "right_index_j2",
    "right_middle_j2",
    "right_ring_j2",
    "right_pinky_j2",
)

# Exact 16 tactile pad bodies (1 palm + 5 fingers x 3 segments).
TACTILE_PAD_BODIES: tuple[str, ...] = (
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

FINGER_PAD_MAP: dict[str, tuple[str, ...]] = {
    finger: (f"right_{finger}_tactile0", f"right_{finger}_tactile1", f"right_{finger}_tactile2")
    for finger in FINGER_NAMES
}

FINGERTIP_SITES: tuple[str, ...] = tuple(
    f"right_{finger}_{kind}"
    for finger in FINGER_NAMES
    for kind in ("pad", "tip")
)

# Joint limits in ACTIVE_FINGER_JOINTS order (verified from official MJCF).
ACTIVE_JOINT_LOWER: np.ndarray = np.array(
    [
        0.0000, -0.1745, 0.0000, -0.3490,
        -0.4363, -0.3490, -0.0872,
        -0.4363, -0.3490, -0.0872,
        -0.4363, -0.3490, -0.0872,
        -0.4363, -0.3490, -0.0872,
    ],
    dtype=np.float32,
)
ACTIVE_JOINT_UPPER: np.ndarray = np.array(
    [
        1.5707, 1.0471, 1.3960, 1.3960,
        0.4363, 1.5707, 1.7453,
        0.4363, 1.5707, 1.7453,
        0.4363, 1.5707, 1.7453,
        0.4363, 1.5707, 1.7453,
    ],
    dtype=np.float32,
)

ACTUATOR_KP = 20.0
ACTUATOR_KV = 0.17


def active_to_all_21_qpos(active_16: np.ndarray) -> np.ndarray:
    """Expand 16 active joint angles into 21-DoF hand qpos obeying 1:1 couplings."""
    q16 = np.asarray(active_16, dtype=np.float64)
    if q16.shape != (16,):
        raise ValueError(f"Expected shape (16,), got {q16.shape}")
    by_name = {name: float(q16[i]) for i, name in enumerate(ACTIVE_FINGER_JOINTS)}
    for driver, mimic in COUPLING_PAIRS:
        by_name[mimic] = by_name[driver]
    return np.array([by_name[name] for name in ALL_HAND_JOINTS], dtype=np.float32)


def all_21_to_active_16_qpos(all_21: np.ndarray) -> np.ndarray:
    """Extract 16 active joint angles from 21-DoF hand qpos."""
    q21 = np.asarray(all_21, dtype=np.float64)
    if q21.shape != (21,):
        raise ValueError(f"Expected shape (21,), got {q21.shape}")
    by_name = {name: float(q21[i]) for i, name in enumerate(ALL_HAND_JOINTS)}
    return np.array([by_name[name] for name in ACTIVE_FINGER_JOINTS], dtype=np.float32)


def _reset_spec_options(spec: mujoco.MjSpec) -> None:
    """Reset spec.option to MuJoCo defaults so mjlab Scene.attach() merges cleanly."""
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


def load_native_apex_spec(
    *,
    with_tactile: bool = True,
    add_freejoint: bool = True,
    reset_options_for_scene: bool = True,
) -> mujoco.MjSpec:
    """Load the unmodified official Rysen APEX hand MJCF with resolved mesh paths.

    Does NOT alter vendor friction, solref, solimp, kp, kv, forcerange, springs,
    couplings, or collision geometry.
    """
    xml_path = APEX_RIGHT_CONVEX_TACTILE_XML if with_tactile else APEX_RIGHT_CONVEX_XML
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing official Rysen APEX MJCF: {xml_path}")

    spec = mujoco.MjSpec.from_file(str(xml_path.resolve()))
    mesh_root = xml_path.parent.resolve()
    spec.modelfiledir = str(mesh_root)
    for mesh in spec.meshes:
        if mesh.file:
            mesh.file = str((mesh_root / mesh.file).resolve())

    if reset_options_for_scene:
        _reset_spec_options(spec)

    if add_freejoint:
        palm = spec.body("right_palm_link")
        palm.add_freejoint(name="right_palm_free")

    return spec


def add_se3_wrist_weld(
    scene_spec: mujoco.MjSpec,
    *,
    robot_prefix: str = "robot/",
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.35),
    init_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    solref: tuple[float, float] = (0.01, 1.0),
    solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0),
) -> None:
    """Attach a gimbal-lock-free SE(3) mocap body welded to robot/right_palm_link."""
    scene_spec.worldbody.add_body(
        name="wrist_mocap",
        mocap=True,
        pos=list(init_pos),
        quat=list(init_quat_wxyz),
    )
    eq = scene_spec.add_equality(
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1="wrist_mocap",
        name2=f"{robot_prefix}right_palm_link",
    )
    eq.solref = list(solref)
    eq.solimp = list(solimp)
    # mjEQ_WELD data[0:11]: anchor(3), relpose_pos(3), relpose_quat(4), torquescale(1)
    eq.data[:11] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def build_apex_entity_cfg(*, with_tactile: bool = True) -> EntityCfg:
    """Build mjlab EntityCfg preserving the 16 native XML position actuators verbatim."""
    return EntityCfg(
        spec_fn=lambda: load_native_apex_spec(
            with_tactile=with_tactile,
            add_freejoint=True,
            reset_options_for_scene=True,
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=(r"right_.*_j\d+$",)),),
        ),
    )


def inspect_native_model() -> dict[str, Any]:
    """Compile the raw vendor XML and verify counts, couplings, actuators, and taxels."""
    raw_spec = load_native_apex_spec(
        with_tactile=True,
        add_freejoint=False,
        reset_options_for_scene=False,
    )
    m = raw_spec.compile()
    joint_names = [m.joint(i).name for i in range(m.njnt)]
    act_names = [m.actuator(i).name for i in range(m.nu)]
    taxel_geoms = [
        m.geom(i).name
        for i in range(m.ngeom)
        if "_point_" in m.geom(i).name
    ]
    pad_bodies = [
        m.body(i).name
        for i in range(m.nbody)
        if "tactile" in m.body(i).name
    ]
    site_names = [m.site(i).name for i in range(m.nsite)]

    assert m.njnt == 21, f"Expected 21 hand joints, got {m.njnt}"
    assert tuple(joint_names) == ALL_HAND_JOINTS, f"Joint order mismatch: {joint_names}"
    assert m.nu == 16, f"Expected 16 actuators, got {m.nu}"
    assert m.neq == 5, f"Expected 5 equality couplings, got {m.neq}"
    assert len(pad_bodies) == 16, f"Expected 16 tactile pads, got {len(pad_bodies)}"
    assert len(taxel_geoms) == 619, f"Expected 619 taxel spheres, got {len(taxel_geoms)}"
    assert len(site_names) == 10, f"Expected 10 fingertip/pad sites, got {len(site_names)}"

    return {
        "xml_path": str(APEX_RIGHT_CONVEX_TACTILE_XML),
        "timestep": float(m.opt.timestep),
        "integrator": int(m.opt.integrator),
        "cone": int(m.opt.cone),
        "num_bodies": int(m.nbody),
        "num_joints": int(m.njnt),
        "num_active_actuators": int(m.nu),
        "num_coupled_joints": len(COUPLED_FINGER_JOINTS),
        "num_equalities": int(m.neq),
        "num_tactile_pads": len(pad_bodies),
        "num_taxels": len(taxel_geoms),
        "num_sites": len(site_names),
        "all_hand_joints": joint_names,
        "active_joints": list(ACTIVE_FINGER_JOINTS),
        "coupled_joints": list(COUPLED_FINGER_JOINTS),
        "actuator_names": act_names,
        "actuator_kp": [float(m.actuator_gainprm[i, 0]) for i in range(m.nu)],
        "actuator_kv": [float(-m.actuator_biasprm[i, 2]) for i in range(m.nu)],
        "actuator_forcerange": [m.actuator_forcerange[i].tolist() for i in range(m.nu)],
        "tactile_pad_bodies": list(TACTILE_PAD_BODIES),
    }
