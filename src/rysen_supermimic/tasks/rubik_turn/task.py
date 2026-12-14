"""Task builder for Rysen APEX Single-Axis Rubik Face Turn."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnv

from .adapter import ApexRubikTurnAdapter
from .env_cfg import make_rubik_turn_env_cfg


def build_rubik_turn_env(
    *,
    num_envs: int = 1024,
    device: str = "cuda:0",
    edge: float = 0.056,
    total_mass: float = 0.105,
    play: bool = False,
    tactiles_619: bool = True,
    render_mode: str | None = None,
) -> tuple[ManagerBasedRlEnv, ApexRubikTurnAdapter]:
    cfg = make_rubik_turn_env_cfg(
        num_envs=num_envs,
        edge=edge,
        total_mass=total_mass,
        play=play,
        tactiles_619=tactiles_619,
    )
    env = ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)
    adapter = ApexRubikTurnAdapter(env)
    return env, adapter
