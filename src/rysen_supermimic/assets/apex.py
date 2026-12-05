"""Official right Apex Hand and Dex-SuperMimic cube assets."""

from pathlib import Path

import mujoco as mj
import numpy as np

from .hand import JOINTS, PALM_ORIGIN, PALM_QUAT, cube_start


def build_scene(third_party: Path, edge: float, mass: float):
    mjcf = third_party / "rysen-description/apex_hand/mjcf"
    hand_xml = mjcf / "apex_hand_right/apex_hand_right.xml"
    cube_xml = third_party / (
        "Dex-Supermimic/src/dex_supermimic/assets/resources/inhand_cube/xmls/cube.xml"
    )
    for asset in (hand_xml, cube_xml):
        if not asset.is_file():
            raise FileNotFoundError(f"Missing asset {asset}. See README for the checkout paths.")

    hand = mj.MjSpec.from_file(str(hand_xml.resolve()))
    palm = hand.body("right_palm_link")
    palm.pos = PALM_ORIGIN
    palm.quat = PALM_QUAT

    cube = mj.MjSpec.from_file(str(cube_xml.resolve()))
    object_body = cube.body("cube")
    object_body.pos = cube_start(edge)
    object_body.quat = (1.0, 0.0, 0.0, 0.0)
    for name in ("cube", "cube_visual"):
        cube.geom(name).size = [edge / 2] * 3
    cube.geom("cube").mass = mass
    hand.attach(cube, prefix="object_", frame=hand.worldbody.add_frame())
    hand.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05])
    return hand.compile()


def actuator_ids(model):
    ids = np.array([model.actuator(f"act_right_{joint}").id for joint in JOINTS])
    if model.nu != len(JOINTS) or not np.all(model.actuator_ctrllimited[ids]):
        raise ValueError("Expected 16 position drives with explicit limits")
    return ids
