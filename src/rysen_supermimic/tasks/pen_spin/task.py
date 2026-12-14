"""Task builder for Rysen APEX Pen Spin."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnv

from ...motion.motion_library import DEFAULT_RYSEN_MOTION_DIR
from .adapter import ApexPenSpinAdapter
from .env_cfg import make_pen_spin_env_cfg


def build_pen_spin_env(
    *,
    num_envs: int = 1024,
    device: str = "cuda:0",
    motion_dir: str = str(DEFAULT_RYSEN_MOTION_DIR),
    recipe_path: str | None = None,
    play: bool = False,
    tactiles_619: bool = True,
    render_mode: str | None = None,
) -> tuple[ManagerBasedRlEnv, ApexPenSpinAdapter]:
    cfg = make_pen_spin_env_cfg(
        num_envs=num_envs,
        motion_dir=motion_dir,
        recipe_path=recipe_path,
        play=play,
        tactiles_619=tactiles_619,
    )
    env = ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)
    adapter = ApexPenSpinAdapter(env)
    return env, adapter
