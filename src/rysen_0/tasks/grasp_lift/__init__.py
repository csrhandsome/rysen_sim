"""Task registration for Rysen APEX Hand Grasp-Lift-Transfer."""

from pathlib import Path

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import (
    rysen_grasp_lift_env_cfg,
    rysen_grasp_lift_ppo_runner_cfg,
)

_GRASP_DIR = Path(__file__).resolve().parents[4] / "assets" / "grasps"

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

_DIVERSE_POSE_RANGE: dict[str, tuple[float, float]] = {
    "x": (-0.015, 0.015),
    "y": (-0.015, 0.015),
    "yaw": (-1.57, 1.57),
}

_DIVERSE_OBJECT_SPECS: tuple[tuple[str, str, str, dict[str, object], tuple[float, float, float], str], ...] = (
    (
        "Rysen0-GraspLift-Cube-v0",
        "rysen0_grasp_lift_cube",
        "cube",
        {},
        (-0.165, 0.0, -0.105),
        str(_GRASP_DIR / "rysen0_cube.pt"),
    ),
    (
        "Rysen0-GraspLift-Mug-v0",
        "rysen0_grasp_lift_mug",
        "dgn:core_mug_10f6e09036350e92b3f21f1137c3c347",
        {"scale": 0.10},
        (-0.149, 0.0, -0.075),
        str(_GRASP_DIR / "rysen0_mug.pt"),
    ),
    (
        "Rysen0-GraspLift-Camera-v0",
        "rysen0_grasp_lift_camera",
        "dgn:core_camera_4852ee95e7bd8556c60396a717ba6c7e",
        {"scale": 0.11},
        (-0.149, 0.0, -0.065),
        str(_GRASP_DIR / "rysen0_camera.pt"),
    ),
    (
        "Rysen0-GraspLift-Bowl-v0",
        "rysen0_grasp_lift_bowl",
        "dgn:core_bowl_64d7f5eb886cfa48ce6101c7990e61d4",
        {"scale": 0.10},
        (-0.155, 0.0, -0.115),
        str(_GRASP_DIR / "rysen0_bowl.pt"),
    ),
)

for _task_id, _exp_name, _obj_name, _obj_kwargs, _contact_pos, _cache_path in _DIVERSE_OBJECT_SPECS:
    _env_cfg = rysen_grasp_lift_env_cfg(
        object_name=_obj_name,
        object_kwargs=_obj_kwargs,
        contact_pos=_contact_pos,
        pose_range=_DIVERSE_POSE_RANGE,
        residual_scale=0.25,
        finger_ref_weight=-0.02,
        grasp_cache_path=_cache_path,
        perception_xy_noise=0.012,
        perception_yaw_noise=0.26,
        use_sustained_rewards=True,
        num_envs=256,
        tactiles=True,
        play=False,
    )
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=_env_cfg,
        play_env_cfg=rysen_grasp_lift_env_cfg(
            object_name=_obj_name,
            object_kwargs=_obj_kwargs,
            contact_pos=_contact_pos,
            pose_range=_DIVERSE_POSE_RANGE,
            residual_scale=0.25,
            finger_ref_weight=-0.02,
            grasp_cache_path=_cache_path,
            perception_xy_noise=0.012,
            perception_yaw_noise=0.26,
            use_sustained_rewards=True,
            tactiles=True,
            play=True,
        ),
        rl_cfg=rysen_grasp_lift_ppo_runner_cfg(
            experiment_name=_exp_name,
            init_std=0.10,
            num_steps_per_env=64,
            max_iterations=80,
            gamma=0.998,
            entropy_coef=0.002,
            learning_rate=5.0e-4,
        ),
        runner_cls=None,
    )
    _proprio_task_id = _task_id.replace("-v0", "-Proprio-v0")
    _proprio_env_cfg = rysen_grasp_lift_env_cfg(
        object_name=_obj_name,
        object_kwargs=_obj_kwargs,
        contact_pos=_contact_pos,
        pose_range=_DIVERSE_POSE_RANGE,
        residual_scale=0.25,
        finger_ref_weight=-0.02,
        grasp_cache_path=_cache_path,
        perception_xy_noise=0.012,
        perception_yaw_noise=0.26,
        use_sustained_rewards=True,
        use_tactile_obs=False,
        num_envs=256,
        tactiles=True,
        play=False,
    )
    register_mjlab_task(
        task_id=_proprio_task_id,
        env_cfg=_proprio_env_cfg,
        play_env_cfg=rysen_grasp_lift_env_cfg(
            object_name=_obj_name,
            object_kwargs=_obj_kwargs,
            contact_pos=_contact_pos,
            pose_range=_DIVERSE_POSE_RANGE,
            residual_scale=0.25,
            finger_ref_weight=-0.02,
            grasp_cache_path=_cache_path,
            perception_xy_noise=0.012,
            perception_yaw_noise=0.26,
            use_sustained_rewards=True,
            use_tactile_obs=False,
            tactiles=True,
            play=True,
        ),
        rl_cfg=rysen_grasp_lift_ppo_runner_cfg(
            experiment_name=f"{_exp_name}_proprio",
            init_std=0.10,
            num_steps_per_env=64,
            max_iterations=80,
            gamma=0.998,
            entropy_coef=0.002,
            learning_rate=5.0e-4,
        ),
        runner_cls=None,
    )
