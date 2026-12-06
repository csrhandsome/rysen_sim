"""Synthesize and physically filter Rysen APEX grasp references using Dexonomy + mjlab GPU playback."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ..assets.apex_hand import APEX_FINGER_JOINTS, CONTACT_QUAT, DEFAULT_WRIST_ORIGIN
from ..tasks.grasp_lift.env_cfg import rysen_grasp_lift_env_cfg
from .apex_templates import build_apex_template
from .synthesize import (
    _wrist_pose_to_joints,
    load_object_mesh_spec,
    refine_grasp_squeeze_pregrasp,
    synthesize_init_candidates,
)


def _make_finger_pose(
    finger_low: np.ndarray,
    finger_high: np.ndarray,
    finger_names: list[str],
    close_fraction: float,
    *,
    thumb_j0_rad: float = np.deg2rad(90.0),
    squeeze_delta: float = 0.0,
) -> np.ndarray:
    """Create a 16-DoF Rysen APEX finger pose matching S1GraspLiftCommand kinematics."""
    pose = np.zeros(len(finger_names), dtype=np.float32)
    t_idx = finger_names.index("right_thumb_j0")
    pose[t_idx] = np.clip(thumb_j0_rad, finger_low[t_idx], finger_high[t_idx])
    for idx, name in enumerate(finger_names):
        if name.endswith("_j0") or ("thumb" in name and name.endswith("_j2")):
            continue
        val = finger_low[idx] + close_fraction * (finger_high[idx] - finger_low[idx]) + squeeze_delta
        pose[idx] = np.clip(val, finger_low[idx], finger_high[idx])
    return pose


def _collect_candidates(
    object_name: str,
    *,
    scale: float,
    pose_index: int,
    mass: float,
    finger_low: np.ndarray,
    finger_high: np.ndarray,
    finger_names: list[str],
    z_offsets: tuple[float, ...],
    x_offsets: tuple[float, ...],
) -> list[dict[str, np.ndarray]]:
    """Combine Dexonomy-synthesized candidates with side-cradle candidates for mjlab GPU filtering."""
    obj_kwargs = {} if object_name == "cube" else {"scale": scale, "pose_index": pose_index, "mass": mass}
    mesh_spec = load_object_mesh_spec(object_name, scale=scale, pose_index=pose_index, mass=mass)
    R_base = Rotation.from_quat(
        [CONTACT_QUAT[1], CONTACT_QUAT[2], CONTACT_QUAT[3], CONTACT_QUAT[0]]
    ).as_matrix()
    wrist_origin = np.array(DEFAULT_WRIST_ORIGIN, dtype=np.float32)

    candidates: list[dict[str, np.ndarray]] = []

    # 1. Dexonomy Warp + QP + MuJoCo spring-contact refined candidates (adapted into CONTACT_QUAT frame)
    for tmpl_name in ("apex_pinch_tight", "apex_pinch_wide", "apex_power_wrap"):
        tmpl = build_apex_template(tmpl_name)
        inits = synthesize_init_candidates(mesh_spec, tmpl, device="cuda:0", n_keep=8)
        if len(inits["grasp_pose"]) == 0:
            continue
        refined = refine_grasp_squeeze_pregrasp(object_name, obj_kwargs, mesh_spec.mass, tmpl, inits)
        for cand in refined:
            try:
                gw = _wrist_pose_to_joints(cand["grasp_pose"], wrist_origin, R_base)
                pw = _wrist_pose_to_joints(cand["pregrasp_pose"], wrist_origin, R_base)
            except Exception:
                continue
            if np.max(np.abs(gw[3:5])) > 1.2:
                continue
            candidates.append(
                {
                    "pregrasp_wrist": pw,
                    "grasp_wrist": gw,
                    "pregrasp_fingers": cand["pregrasp_fingers"],
                    "grasp_fingers": cand["grasp_fingers"],
                    "squeeze_fingers": cand["squeeze_fingers"],
                }
            )

    # 2. Structured side-cradle Dexonomy-style pregrasp/grasp/squeeze candidates
    open_f = _make_finger_pose(finger_low, finger_high, finger_names, close_fraction=0.0)
    for cz in z_offsets:
        for cx in x_offsets:
            for cy in (-0.015, 0.0, 0.015):
                for ryaw in (-0.35, 0.0, 0.35):
                    for cf in (0.65, 0.78, 0.90):
                        gw = np.array([cx, cy, cz, 0.0, 0.0, ryaw], dtype=np.float32)
                        # Pull back 3.5 cm opposite approach direction along palm normal
                        ca, sa = np.cos(ryaw), np.sin(ryaw)
                        pw = np.array(
                            [cx + 0.035 * ca, cy + 0.035 * sa, cz + 0.010, 0.0, 0.0, ryaw],
                            dtype=np.float32,
                        )
                        gf = _make_finger_pose(finger_low, finger_high, finger_names, cf)
                        sf = _make_finger_pose(
                            finger_low, finger_high, finger_names, min(1.0, cf + 0.12), squeeze_delta=0.05
                        )
                        candidates.append(
                            {
                                "pregrasp_wrist": pw,
                                "grasp_wrist": gw,
                                "pregrasp_fingers": open_f.copy(),
                                "grasp_fingers": gf,
                                "squeeze_fingers": sf,
                            }
                        )
    return candidates


def filter_in_mjlab_gpu(
    object_name: str,
    output_path: Path,
    *,
    scale: float = 0.10,
    pose_index: int = 0,
    mass: float = 0.12,
    max_keep: int = 16,
) -> None:
    """Filter grasp candidates directly in mjlab GPU simulation with 619-pt tactile pads."""
    from mjlab.envs import ManagerBasedRlEnv

    obj_kwargs = {} if object_name == "cube" else {"scale": scale, "pose_index": pose_index, "mass": mass}
    cfg = rysen_grasp_lift_env_cfg(
        object_name=object_name,
        object_kwargs=obj_kwargs,
        pose_range={"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
        tactiles=True,
        play=True,
    )
    cfg.scene.num_envs = 128
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    cmd = env.command_manager.get_term("s1_ref")

    limits = cmd.robot.data.soft_joint_pos_limits[0, cmd.finger_joint_ids].cpu().numpy()
    finger_low, finger_high = limits[:, 0], limits[:, 1]
    _, finger_names = cmd.robot.find_joints(APEX_FINGER_JOINTS, preserve_order=True)

    if object_name == "cube":
        z_offsets = (-0.115, -0.105, -0.095)
        x_offsets = (-0.170, -0.158, -0.146)
    elif "bowl" in object_name:
        z_offsets = (-0.115, -0.105, -0.095)
        x_offsets = (-0.175, -0.160, -0.145)
    elif "mug" in object_name:
        z_offsets = (-0.095, -0.080, -0.065)
        x_offsets = (-0.165, -0.150, -0.135)
    else:
        z_offsets = (-0.085, -0.070, -0.055)
        x_offsets = (-0.165, -0.150, -0.135)

    all_cands = _collect_candidates(
        object_name,
        scale=scale,
        pose_index=pose_index,
        mass=mass,
        finger_low=finger_low,
        finger_high=finger_high,
        finger_names=finger_names,
        z_offsets=z_offsets,
        x_offsets=x_offsets,
    )
    print(f"[SYNTH] {object_name}: screening {len(all_cands)} candidates in mjlab GPU...")

    passing: list[dict[str, np.ndarray]] = []
    passing_lifts: list[float] = []
    zeros = torch.zeros((128, env.action_space.shape[-1]), device="cuda:0")
    tmask = cmd.thumb_mask.unsqueeze(0)

    for start in range(0, len(all_cands), 128):
        batch = all_cands[start : start + 128]
        b = len(batch)
        if b < 128:
            batch = batch + [batch[-1]] * (128 - b)

        pw = torch.tensor(np.stack([c["pregrasp_wrist"] for c in batch]), device="cuda:0")
        gw = torch.tensor(np.stack([c["grasp_wrist"] for c in batch]), device="cuda:0")
        pf = torch.tensor(np.stack([c["pregrasp_fingers"] for c in batch]), device="cuda:0")
        gf = torch.tensor(np.stack([c["grasp_fingers"] for c in batch]), device="cuda:0")
        sf = torch.tensor(np.stack([c["squeeze_fingers"] for c in batch]), device="cuda:0")
        lw = gw.clone()
        lw[:, 2] += 0.15
        lw[:, 1] += 0.06

        def _sched(t: torch.Tensor, pw=pw, gw=gw, lw=lw, pf=pf, gf=gf, sf=sf) -> None:
            def sm(x: torch.Tensor) -> torch.Tensor:
                x = x.clamp(0.0, 1.0)
                return x * x * (3.0 - 2.0 * x)

            t1, t2, t3, t4 = 0.7, 1.3, 2.2, 2.8
            a0 = sm(t / t1).unsqueeze(-1)
            a1 = sm((t - t1) / (t2 - t1)).unsqueeze(-1)
            a2 = sm((t - t2) / (t3 - t2)).unsqueeze(-1)
            a3 = sm((t - t3) / (t4 - t3)).unsqueeze(-1)
            a4 = sm((t - t4) / 1.6).unsqueeze(-1)

            w0 = a0 * pw
            w1 = pw + a1 * (gw - pw)
            w_lift = gw + a4 * (lw - gw)

            in0 = (t < t1).unsqueeze(-1)
            in1 = ((t >= t1) & (t < t2)).unsqueeze(-1)
            in_lift = (t >= t4).unsqueeze(-1)
            cmd.wrist_ref[:] = torch.where(in0, w0, torch.where(in1, w1, torch.where(in_lift, w_lift, gw)))

            tp = (a2 / 0.75).clamp(0.0, 1.0)
            prog = torch.where(tmask, tp, a2)
            f2 = pf + prog * (gf - pf)
            f3 = gf + a3 * (sf - gf)
            in_pre = (t < t2).unsqueeze(-1)
            in_cls = ((t >= t2) & (t < t3)).unsqueeze(-1)
            cmd.finger_ref[:] = torch.where(in_pre, pf, torch.where(in_cls, f2, f3))
            cmd.phase_id[:] = torch.where(
                t < t1, 0, torch.where(t < t3, 1, torch.where(t < t4, 2, 3))
            )

        cmd._compute_schedule = _sched  # type: ignore[method-assign]
        env.reset(seed=2026)
        dropped = torch.zeros(128, dtype=torch.bool, device="cuda:0")
        for _ in range(295):
            _, _, term, _, _ = env.step(zeros)
            dropped |= term

        lift_z = cmd.obj.data.root_link_pos_w[:, 2] - cmd.obj_init_z
        ok = (lift_z[:b] >= 0.10) & (~dropped[:b])
        for idx in torch.where(ok)[0].tolist():
            passing.append(batch[idx])
            passing_lifts.append(float(lift_z[idx].item()))

    env.close()
    if not passing:
        raise RuntimeError(f"No grasps passed mjlab GPU playback for {object_name}")

    # Keep top max_keep diverse highest-lift grasps
    order = np.argsort(passing_lifts)[::-1][:max_keep]
    saved = {
        k: torch.tensor(np.stack([passing[i][k] for i in order]), dtype=torch.float32)
        for k in ("pregrasp_wrist", "grasp_wrist", "pregrasp_fingers", "grasp_fingers", "squeeze_fingers")
    }
    saved["lift_height_m"] = torch.tensor([passing_lifts[i] for i in order], dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, output_path)
    print(
        f"[SYNTH] {object_name}: {len(passing)}/{len(all_cands)} passed mjlab GPU playback; "
        f"saved top {len(order)} (mean lift {np.mean([passing_lifts[i] for i in order]):.3f}m) -> {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object_name")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=0.10)
    parser.add_argument("--pose-index", type=int, default=0)
    parser.add_argument("--mass", type=float, default=0.12)
    parser.add_argument("--max-keep", type=int, default=16)
    args = parser.parse_args()
    filter_in_mjlab_gpu(
        args.object_name,
        args.output,
        scale=args.scale,
        pose_index=args.pose_index,
        mass=args.mass,
        max_keep=args.max_keep,
    )


if __name__ == "__main__":
    main()
