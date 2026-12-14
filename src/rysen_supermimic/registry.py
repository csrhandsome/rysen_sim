"""Task registry mapping task names to MJLab environments and SuperMimic TaskAdapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .tasks.cube_reorient.task import build_cube_reorient_env
from .tasks.pen_spin.task import build_pen_spin_env
from .tasks.rubik_turn.task import build_rubik_turn_env

TASK_ALIASES: dict[str, str] = {
    "pen-spin": "pen-spin",
    "pen_spin": "pen-spin",
    "cube-reorient": "cube-reorient",
    "cube_reorient": "cube-reorient",
    "rubik-turn": "rubik-turn",
    "rubik_turn": "rubik-turn",
}


def canonical_task_name(task: str) -> str:
    key = task.strip().lower()
    if key not in TASK_ALIASES:
        raise KeyError(f"Unknown SuperMimic task '{task}'. Available: {sorted(set(TASK_ALIASES.values()))}")
    return TASK_ALIASES[key]


def build_task_env_and_adapter(
    task: str,
    *,
    num_envs: int = 512,
    device: str = "cuda:0",
    play: bool = False,
    motion_dir: str | Path = "data/motion/apex_pen_spin",
    recipe_path: str | Path | None = None,
    tactiles_619: bool | None = None,
    edge: float | None = None,
    mass: float | None = None,
    goal_mode: str = "so3",
    disable_dr: bool = False,
    render_mode: str | None = None,
) -> tuple[Any, Any]:
    """Instantiate ``(ManagerBasedRlEnv, TaskAdapter)`` for the requested task."""
    name = canonical_task_name(task)
    if name == "pen-spin":
        use_tactile = True if tactiles_619 is None else bool(tactiles_619)
        return build_pen_spin_env(
            num_envs=num_envs,
            device=device,
            motion_dir=str(motion_dir),
            recipe_path=str(recipe_path) if recipe_path else None,
            play=play,
            tactiles_619=use_tactile,
            render_mode=render_mode,
        )

    if name == "cube-reorient":
        use_tactile = False if tactiles_619 is None else bool(tactiles_619)
        return build_cube_reorient_env(
            num_envs=num_envs,
            device=device,
            edge=0.050 if edge is None else float(edge),
            mass=0.100 if mass is None else float(mass),
            play=play,
            tactiles_619=use_tactile,
            goal_mode=goal_mode,
            disable_dr=disable_dr,
            render_mode=render_mode,
        )

    if name == "rubik-turn":
        use_tactile = True if tactiles_619 is None else bool(tactiles_619)
        return build_rubik_turn_env(
            num_envs=num_envs,
            device=device,
            edge=0.056 if edge is None else float(edge),
            total_mass=0.105 if mass is None else float(mass),
            play=play,
            tactiles_619=use_tactile,
            render_mode=render_mode,
        )

    raise AssertionError(f"Unhandled canonical task: {name}")
