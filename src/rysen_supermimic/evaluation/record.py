"""MP4 rollout recording via MJLab offscreen renderer."""

from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

from ..registry import build_task_env_and_adapter, canonical_task_name
from ..skills.manager import load_policy_from_checkpoint


@torch.inference_mode()
def record_policy_video(
    task: str,
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    num_steps: int = 250,
    fps: int = 25,
    device: str = "cuda:0",
    motion_dir: str | Path = "data/motion/apex_pen_spin",
    recipe_path: str | Path | None = None,
    goal_mode: str = "so3",
    disable_dr: bool = False,
) -> Path:
    """Render single-env policy rollout to an .mp4 video."""
    canon = canonical_task_name(task)
    policy, _ = load_policy_from_checkpoint(checkpoint, device=device)
    env, _ = build_task_env_and_adapter(
        canon,
        num_envs=1,
        device=device,
        play=True,
        motion_dir=motion_dir,
        recipe_path=recipe_path,
        tactiles_619=True if policy.kind == "student" or canon in {"pen-spin", "rubik-turn"} else False,
        goal_mode=goal_mode,
        disable_dr=disable_dr,
        render_mode="rgb_array",
    )
    obs, _ = env.reset()
    frames: list[np.ndarray] = []
    stride = max(1, int(round(50.0 / max(fps, 1))))

    for t in range(num_steps):
        if t % stride == 0:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        act = policy.act(obs, env)
        obs, _, term, trunc, _ = env.step(act)
        if torch.any(term | trunc):
            obs, _ = env.reset()

    env.close()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        iio.imwrite(out, np.stack(frames, axis=0), fps=fps)
    return out
