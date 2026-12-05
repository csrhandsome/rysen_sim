"""Task registration for Rysen APEX Hand Grasp-Lift-Transfer."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import (
    rysen_grasp_lift_env_cfg,
    rysen_grasp_lift_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="Rysen0-GraspLift-Apex-v0",
    env_cfg=rysen_grasp_lift_env_cfg(tactiles=True, play=False),
    play_env_cfg=rysen_grasp_lift_env_cfg(tactiles=True, play=True),
    rl_cfg=rysen_grasp_lift_ppo_runner_cfg(),
    runner_cls=None,
)

register_mjlab_task(
    task_id="Rysen0-GraspLift-Apex-NoTactile-v0",
    env_cfg=rysen_grasp_lift_env_cfg(tactiles=False, play=False),
    play_env_cfg=rysen_grasp_lift_env_cfg(tactiles=False, play=True),
    rl_cfg=rysen_grasp_lift_ppo_runner_cfg(experiment_name="rysen0_grasp_lift_no_tactile"),
    runner_cls=None,
)
