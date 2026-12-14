"""Section 7.4 Tactile Encoder 3-arm ablation benchmark (Baseline none / Exp1 MLP / Exp2 CNN)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .evaluate import evaluate_checkpoint


def compare_tactile_ablation(
    task: str,
    baseline_ckpt: str | Path,
    mlp_ckpt: str | Path,
    cnn_ckpt: str | Path,
    *,
    num_envs: int = 64,
    max_steps: int = 400,
    device: str = "cuda:0",
    motion_dir: str | Path = "data/motion/apex_pen_spin",
    recipe_path: str | Path | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate Baseline (none), Exp 1 (MLP), and Exp 2 (CNN) under identical eval conditions."""
    results = {
        "baseline_none": evaluate_checkpoint(
            task, baseline_ckpt, num_envs=num_envs, max_steps=max_steps, device=device,
            motion_dir=motion_dir, recipe_path=recipe_path, tactiles_619=True,
        ),
        "exp1_mlp": evaluate_checkpoint(
            task, mlp_ckpt, num_envs=num_envs, max_steps=max_steps, device=device,
            motion_dir=motion_dir, recipe_path=recipe_path, tactiles_619=True,
        ),
        "exp2_cnn": evaluate_checkpoint(
            task, cnn_ckpt, num_envs=num_envs, max_steps=max_steps, device=device,
            motion_dir=motion_dir, recipe_path=recipe_path, tactiles_619=True,
        ),
    }
    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
