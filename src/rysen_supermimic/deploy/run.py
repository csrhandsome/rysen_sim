"""Evaluate the exported policy against live SDK feedback and tracked cube poses."""

import argparse
import json
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from ..assets.hand import JOINTS
from ..tasks.reorient import mdp
from .policy import Policy


def checked(result, sdk, operation):
    if result != sdk.ErrorCode.ERROR_CODE_OK:
        raise RuntimeError(f"{operation} failed ({result})")


@contextmanager
def apex_connection(sdk, ip):
    hand = sdk.Rysen()
    checked(hand.connect(ip), sdk, "connect")
    try:
        if hand.get_hand_dir() != sdk.HandDir.RIGHT:
            raise RuntimeError("The actor was trained for the right hand")
        yield hand
    finally:
        hand.disconnect()


def stop_mit(hand, sdk):
    checked(hand.stop_mit_control(sdk.MITStopMode.DISABLE), sdk, "stop MIT")


def tracked_pose(path, max_age):
    sample = json.loads(path.read_text())
    age = time.monotonic() - float(sample["monotonic_s"])
    pos = np.asarray(sample["position_m"], dtype=float)
    quat = np.asarray(sample["quaternion_wxyz"], dtype=float)
    if not 0 <= age <= max_age:
        raise RuntimeError("Cube tracking sample is stale or from a different clock")
    if pos.shape != (3,) or quat.shape != (4,) or not np.all(np.isfinite(np.r_[pos, quat])):
        raise RuntimeError("Cube tracking pose is malformed")
    norm = np.linalg.norm(quat)
    if abs(norm - 1.0) > 0.05:
        raise RuntimeError("Cube tracking quaternion is not normalized")
    return pos, quat / norm


def run_episode(hand, sdk, policy, pose_file, execute, cleanup):
    cfg = policy.cfg
    period = 1 / cfg.control_hz
    joint_names = [f"JOINT_ID_{joint.upper()}" for joint in JOINTS]
    state_ids = [getattr(sdk.JointId, joint) for joint in joint_names]
    mit_ids = [int(getattr(sdk.MITDof, joint)) for joint in joint_names]
    max_age = 0.10
    tracking_start, initial_quat = tracked_pose(pose_file, max_age)
    if tracking_start[2] < cfg.drop_height:
        raise RuntimeError("Initial tracked cube is below the grasp region")
    goal = mdp.yaw_goal(initial_quat, np.deg2rad(cfg.yaw_degrees))
    last_timestamp = None
    last_frame_time = time.monotonic()
    target = None
    reference = sdk.MITReference() if execute else None
    held = 0
    deadline = time.monotonic()
    result = "timeout"

    for step in range(round(cfg.episode_seconds * cfg.control_hz)):
        now = time.monotonic()
        if execute and now - deadline > max_age:
            raise RuntimeError("Control loop missed its deadline")
        checked(hand.get_hardware_error_code(), sdk, "hardware status")
        joints = hand.get_joint_states()
        if joints is None:
            raise RuntimeError("No joint feedback available")
        if joints.timestamp != last_timestamp:
            last_frame_time = now
            last_timestamp = joints.timestamp
        if now - last_frame_time > max_age:
            raise RuntimeError("Joint feedback stopped updating")
        by_id = {joint.joint_id: joint for joint in joints.joint_states}
        q = np.array([by_id[joint].position for joint in state_ids])
        dq = np.array([by_id[joint].velocity for joint in state_ids])
        if not np.all(np.isfinite(np.r_[q, dq])):
            raise RuntimeError("Non-finite joint feedback")

        pos, quat = tracked_pose(pose_file, max_age)
        if pos[2] < cfg.drop_height or np.linalg.norm(pos - tracking_start) > cfg.max_cube_travel:
            result = "cube_left_grasp_region"
            break
        error = mdp.angle_error(quat, goal)
        held = held + 1 if error <= np.deg2rad(cfg.tolerance_degrees) else 0
        if held >= int(np.ceil(cfg.success_hold_seconds * cfg.control_hz)):
            result = "pose_goal"
            break

        if target is None:
            target = np.clip(q, *policy.limits.T)
            if execute:
                if np.max(np.abs(q - policy.center)) > 0.20:
                    raise RuntimeError("Initial joints are outside the trained grasp neighborhood")
                checked(hand.start_mit_control(sdk.recommended_mit_config()), sdk, "start MIT")
                cleanup.callback(stop_mit, hand, sdk)
        obs = mdp.observation(q, dq, pos, quat, goal, target, policy.limits)
        target = mdp.position_target(
            policy(obs), target, policy.limits, policy.center,
            cfg.action_scale_rad, cfg.ema_alpha, cfg.max_step,
        )
        if execute:
            positions = np.empty(len(JOINTS))
            positions[mit_ids] = target
            reference.position_rad = positions.tolist()
            checked(hand.update_mit_reference(reference), sdk, "update MIT reference")
        elif step % cfg.control_hz == 0:
            print(json.dumps({"step": step, "target_rad": target.tolist()}), flush=True)

        deadline += period
        time.sleep(max(0.0, deadline - time.monotonic()))
    print(json.dumps({"result": result, "steps": step + 1}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--pose-file", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Enable MIT and send motor references")
    args = parser.parse_args()

    import rysen_apexhand_sdk as sdk

    policy = Policy(args.actor)
    policy.torch.set_num_threads(1)
    with apex_connection(sdk, args.ip) as hand, ExitStack() as cleanup:
        run_episode(hand, sdk, policy, args.pose_file, args.execute, cleanup)


if __name__ == "__main__":
    main()
