"""Task builder for Rysen APEX Cube Reorientation."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnv

from .adapter import ApexCubeReorientAdapter
from .env_cfg import make_cube_reorient_env_cfg


def build_cube_reorient_env(
    *,
    num_envs: int = 1024,
    device: str = "cuda:0",
    edge: float = 0.050,
    mass: float = 0.100,
    play: bool = False,
    tactiles_619: bool = False,
    goal_mode: str = "so3",
    disable_dr: bool = False,
    progress_weight: float = 0.0,
    render_mode: str | None = None,
) -> tuple[ManagerBasedRlEnv, ApexCubeReorientAdapter]:
    cfg = make_cube_reorient_env_cfg(
        num_envs=num_envs,
        edge=edge,
        mass=mass,
        play=play,
        tactiles_619=tactiles_619,
        goal_mode=goal_mode,
        disable_dr=disable_dr,
        progress_weight=progress_weight,
    )
    env = ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)
    adapter = ApexCubeReorientAdapter(env)
    return env, adapter
