"""Tactile sensor physics verification: 2D layout, zero-contact isolation, and single-finger response."""

from __future__ import annotations

from typing import Any

import torch

from ..assets.hand import APEX_ACTIVE_JOINTS
from ..common.tactile import build_pad_grid_specs, extract_tactile_619_normal, validate_tactile_spatial_layout
from ..registry import build_task_env_and_adapter


@torch.inference_mode()
def run_tactile_diagnostics(
    task: str = "pen-spin",
    *,
    device: str = "cuda:0",
    num_envs: int = 4,
) -> dict[str, Any]:
    """Verify (1) 2D remap spatial ordering, (2) zero reading when clear, and (3) contact readings."""
    layout = validate_tactile_spatial_layout()
    env, _ = build_task_env_and_adapter(task, num_envs=num_envs, device=device, play=True, tactiles_619=True)
    obs, _ = env.reset()
    del obs

    # 1. Active contact reading right after reset / short settle (with gentle curl if hovering clear).
    zero_act = torch.zeros((num_envs, len(APEX_ACTIVE_JOINTS)), dtype=torch.float32, device=device)
    for _ in range(5):
        env.step(zero_act)
    tac_contact = extract_tactile_619_normal(env, sensor_name="tactile_619_obj")
    if float(tac_contact.max().item()) == 0.0:
        squeeze_act = torch.full((num_envs, len(APEX_ACTIVE_JOINTS)), 0.45, dtype=torch.float32, device=device)
        for _ in range(10):
            env.step(squeeze_act)
        tac_contact = extract_tactile_619_normal(env, sensor_name="tactile_619_obj")

    # 2. Force zero-contact state: move object 50 cm clear & run one sim step with auto_reset=False.
    prev_auto_reset = env.cfg.auto_reset
    env.cfg.auto_reset = False
    obj = env.scene["object"]
    pose_far = torch.tensor([0.5, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0], device=device).unsqueeze(0).expand(num_envs, 7)
    vel_zero = torch.zeros((num_envs, 6), device=device)
    obj.write_root_link_pose_to_sim(pose_far)
    obj.write_root_link_velocity_to_sim(vel_zero)
    env.step(zero_act)
    tac_nocontact = extract_tactile_619_normal(env, sensor_name="tactile_619_obj")
    env.reset()
    env.cfg.auto_reset = prev_auto_reset

    # 3. Per-pad peak force summary across all 16 pads.
    specs = build_pad_grid_specs()
    per_pad_peak = {
        s.pad_name: float(tac_contact[:, s.flat_offset : s.flat_offset + s.num_taxels].max().item())
        for s in specs
    }
    env.close()

    return {
        "task": task,
        "layout_valid": True,
        "layout_summary": layout,
        "contact_shape": list(tac_contact.shape),
        "contact_nonzero_mean": float((tac_contact > 1e-4).sum(dim=-1).float().mean().item()),
        "contact_max_norm": float(tac_contact.max().item()),
        "no_contact_max_norm": float(tac_nocontact.max().item()),
        "no_contact_is_exact_zero": bool(float(tac_nocontact.max().item()) == 0.0),
        "per_pad_peak_norm": per_pad_peak,
    }
