"""Quantitative checkpoint evaluation across pen-spin, cube-reorient, and rubik-turn."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..common.tactile import extract_tactile_619_normal
from ..registry import build_task_env_and_adapter, canonical_task_name
from ..skills.manager import load_policy_from_checkpoint


def _quat_rel_angle_rad(q_now: torch.Tensor, q_prev: torch.Tensor) -> torch.Tensor:
    """Unsigned incremental rotation angle [rad] between two wxyz quaternions."""
    dot = torch.sum(q_now * q_prev, dim=-1).abs().clamp(-1.0, 1.0)
    return 2.0 * torch.acos(dot)


@torch.inference_mode()
def evaluate_checkpoint(
    task: str,
    checkpoint: str | Path,
    *,
    num_envs: int = 64,
    max_steps: int = 400,
    device: str = "cuda:0",
    motion_dir: str | Path = "data/motion/apex_pen_spin",
    recipe_path: str | Path | None = None,
    tactiles_619: bool | None = None,
    goal_mode: str | None = None,
    disable_dr: bool = False,
) -> dict[str, Any]:
    """Run deterministic policy evaluation across ``num_envs`` parallel rollouts."""
    canon = canonical_task_name(task)
    policy, ckpt = load_policy_from_checkpoint(checkpoint, device=device)
    use_tactile = (
        True
        if (policy.kind == "student" or canon in {"pen-spin", "rubik-turn"}) and tactiles_619 is None
        else tactiles_619
    )
    env, _ = build_task_env_and_adapter(
        canon,
        num_envs=num_envs,
        device=device,
        play=True,
        motion_dir=motion_dir,
        recipe_path=recipe_path,
        tactiles_619=use_tactile,
        goal_mode=goal_mode or "so3",
        disable_dr=disable_dr,
    )

    obs, _ = env.reset()
    n_params = sum(p.numel() for p in policy.module.parameters())

    terminated_any = torch.zeros(num_envs, dtype=torch.bool, device=device)
    active_mask = torch.ones(num_envs, dtype=torch.bool, device=device)
    step_counts = torch.zeros(num_envs, dtype=torch.float32, device=device)

    cum_angle_rad = torch.zeros(num_envs, dtype=torch.float32, device=device)
    prev_quat = None
    obj = env.scene["object"]
    if canon == "pen-spin":
        prev_quat = obj.data.root_link_quat_w.clone()

    min_rot_err_deg = torch.full((num_envs,), 180.0, dtype=torch.float32, device=device)
    min_hinge_err_deg = torch.full((num_envs,), 180.0, dtype=torch.float32, device=device)
    final_hinge_err_deg = torch.full((num_envs,), 180.0, dtype=torch.float32, device=device)
    goals_reached = torch.zeros(num_envs, dtype=torch.float32, device=device)
    if canon == "cube-reorient":
        cmd_term = env.command_manager.get_term("reorient_command")
    elif canon == "rubik-turn":
        cmd_term = env.command_manager.get_term("rubik_command")
    else:
        cmd_term = None

    tac_active_counts: list[float] = []
    tac_max_forces: list[float] = []
    infer_ms_list: list[float] = []

    for _t in range(max_steps):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        action = policy.act(obs, env)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        infer_ms_list.append((time.perf_counter() - t0) * 1e3)

        obs, _rew, term, trunc, _extras = env.step(action)

        # Record metrics strictly for still-living initial rollouts before auto-reset wipes them.
        if canon == "pen-spin":
            cur_q = obj.data.root_link_quat_w
            assert prev_quat is not None
            d_ang = _quat_rel_angle_rad(cur_q, prev_quat) * active_mask.float()
            cum_angle_rad += d_ang
            prev_quat = cur_q.clone()
        elif canon == "cube-reorient":
            assert cmd_term is not None
            dot = torch.sum(obj.data.root_link_quat_w * cmd_term.goal_quat_w, dim=-1).abs().clamp(-1.0, 1.0)
            err_deg = (2.0 * torch.acos(dot)) * (180.0 / math.pi)
            min_rot_err_deg = torch.where(active_mask, torch.minimum(min_rot_err_deg, err_deg), min_rot_err_deg)
            goals_reached = torch.where(active_mask, cmd_term.goal_reach_count.float(), goals_reached)
        elif canon == "rubik-turn":
            assert cmd_term is not None
            err_deg = torch.abs(cmd_term.angle_error) * (180.0 / math.pi)
            min_hinge_err_deg = torch.where(active_mask, torch.minimum(min_hinge_err_deg, err_deg), min_hinge_err_deg)
            final_hinge_err_deg = torch.where(active_mask, err_deg, final_hinge_err_deg)
            goals_reached = torch.where(active_mask, cmd_term.turn_count.float(), goals_reached)

        if "tactile_619_obj" in env.scene.sensors:
            tac = extract_tactile_619_normal(env, sensor_name="tactile_619_obj")
            tac_active_counts.append(float((tac > 1e-3).sum(dim=-1).float().mean().item()))
            tac_max_forces.append(float(tac.max().item()))

        step_counts += active_mask.float()
        newly_done = term | trunc
        terminated_any |= term & active_mask
        active_mask &= ~newly_done
        if not torch.any(active_mask):
            break

    env.close()
    res: dict[str, Any] = {
        "task": canon,
        "checkpoint": str(checkpoint),
        "policy_kind": policy.kind,
        "tactile_mode": policy.tactile_mode,
        "num_envs": num_envs,
        "param_count": int(n_params),
        "mean_infer_ms": float(np.mean(infer_ms_list)) if infer_ms_list else 0.0,
        "mean_episode_steps": float(step_counts.mean().item()),
        "drop_rate": float(terminated_any.float().mean().item()),
        "survival_rate": float((~terminated_any).float().mean().item()),
        "ckpt_iteration": int(ckpt.get("iteration", -1)),
    }
    if tac_active_counts:
        res["tactile_mean_active_taxels"] = float(np.mean(tac_active_counts))
        res["tactile_mean_max_norm_force"] = float(np.mean(tac_max_forces))

    if canon == "pen-spin":
        turns = cum_angle_rad / (2.0 * math.pi)
        res["mean_turns"] = float(turns.mean().item())
        res["max_turns"] = float(turns.max().item())
        res["single_turn_success_rate"] = float(((turns >= 1.0) & (~terminated_any)).float().mean().item())
        res["continuous_3turn_success_rate"] = float(((turns >= 3.0) & (~terminated_any)).float().mean().item())
    elif canon == "cube-reorient":
        res["mean_min_rot_err_deg"] = float(min_rot_err_deg.mean().item())
        res["mean_goals_reached"] = float(goals_reached.mean().item())
        res["reach_rate_25deg"] = float(((min_rot_err_deg < 25.0) | (goals_reached >= 1.0)).float().mean().item())
        res["reach_rate_12deg"] = float(((min_rot_err_deg < 12.0) | (goals_reached >= 1.0)).float().mean().item())
    elif canon == "rubik-turn":
        res["mean_min_hinge_err_deg"] = float(min_hinge_err_deg.mean().item())
        res["mean_final_hinge_err_deg"] = float(final_hinge_err_deg.mean().item())
        res["mean_turns_completed"] = float(goals_reached.mean().item())
        res["turn_success_rate_20deg"] = float((((min_hinge_err_deg < 20.0) | (goals_reached >= 1.0)) & (~terminated_any)).float().mean().item())
    return res
