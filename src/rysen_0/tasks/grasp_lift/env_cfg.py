"""Environment and RSL-RL PPO configs for Rysen APEX Hand Grasp-Lift-Transfer."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp import events as mdp_events
from mjlab.envs.mdp import last_action
from mjlab.envs.mdp import terminations as mdp_term
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from ...assets.apex_hand import APEX_FINGER_JOINTS, get_apex_hand_cfg
from ...assets.objects import get_object_cfg, get_table_spec
from ...sensors.tactile import (
    get_tactile_619_sensor_cfg,
    tactile_pad_forces,
    tactile_point_normal_forces,
)
from . import mdp


def _default_num_envs() -> int:
    """Scale default parallel environments based on GPU VRAM."""
    try:
        import torch

        if torch.cuda.is_available():
            vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gib >= 20.0:
                return 1024
            if vram_gib >= 12.0:
                return 256
    except Exception:
        pass
    return 128


def rysen_grasp_lift_env_cfg(
    *,
    object_name: str = "cylinder",
    object_kwargs: dict[str, object] | None = None,
    contact_pos: tuple[float, float, float] | None = None,
    pose_range: dict[str, tuple[float, float]] | None = None,
    residual_scale: float = 0.20,
    finger_ref_weight: float = -0.25,
    grasp_cache_path: str | None = None,
    perception_xy_noise: float = 0.0,
    perception_yaw_noise: float = 0.0,
    use_sustained_rewards: bool = False,
    use_tactile_obs: bool = True,
    num_envs: int | None = None,
    tactiles: bool = True,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create the Rysen APEX Hand tactile Grasp-Lift-Transfer ManagerBasedRlEnvCfg."""
    finger_cfg = SceneEntityCfg("robot", joint_names=APEX_FINGER_JOINTS, preserve_order=True)

    actor_terms: dict[str, ObservationTermCfg] = {
        "finger_pos_err": ObservationTermCfg(
            func=mdp.finger_tracking_error,
            params={"command_name": "s1_ref", "asset_cfg": finger_cfg},
            noise=Unoise(n_min=-0.02, n_max=0.02),
            history_length=5,
        ),
        "finger_pos": ObservationTermCfg(
            func=mdp.finger_pos,
            params={"asset_cfg": finger_cfg},
            noise=Unoise(n_min=-0.02, n_max=0.02),
            history_length=5,
        ),
        "finger_vel": ObservationTermCfg(
            func=mdp.finger_vel,
            params={"asset_cfg": finger_cfg},
            noise=Unoise(n_min=-0.2, n_max=0.2),
            scale=0.1,
            history_length=5,
        ),
        "s1_command": ObservationTermCfg(
            func=lambda env: env.command_manager.get_command("s1_ref"),
        ),
        "last_action": ObservationTermCfg(func=last_action),
    }

    if tactiles and use_tactile_obs:
        actor_terms["tactile_619"] = ObservationTermCfg(
            func=tactile_point_normal_forces,
            params={"sensor_name": "tactile_619", "max_force_n": 10.0},
            noise=Unoise(n_min=-0.02, n_max=0.02),
            clip=(0.0, 1.0),
        )

    critic_terms: dict[str, ObservationTermCfg] = {
        "finger_pos_err": ObservationTermCfg(
            func=mdp.finger_tracking_error,
            params={"command_name": "s1_ref", "asset_cfg": finger_cfg},
            history_length=5,
        ),
        "finger_pos": ObservationTermCfg(
            func=mdp.finger_pos,
            params={"asset_cfg": finger_cfg},
            history_length=5,
        ),
        "finger_vel": ObservationTermCfg(
            func=mdp.finger_vel,
            params={"asset_cfg": finger_cfg},
            scale=0.1,
            history_length=5,
        ),
        "s1_command": ObservationTermCfg(
            func=lambda env: env.command_manager.get_command("s1_ref"),
        ),
        "last_action": ObservationTermCfg(func=last_action),
        "object_rel_palm": ObservationTermCfg(
            func=mdp.object_rel_palm,
            params={"object_name": "object", "robot_name": "robot"},
        ),
        "object_vel": ObservationTermCfg(
            func=mdp.object_velocity,
            params={"object_name": "object"},
        ),
    }

    if tactiles and use_tactile_obs:
        critic_terms["tactile_619"] = ObservationTermCfg(
            func=tactile_point_normal_forces,
            params={"sensor_name": "tactile_619", "max_force_n": 10.0},
        )
        critic_terms["tactile_pads"] = ObservationTermCfg(
            func=tactile_pad_forces,
            params={"sensor_name": "tactile_619", "max_force_n": 20.0},
        )

    observations = {
        "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
        "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
    }

    actions: dict[str, ActionTermCfg] = {
        "finger_residual": mdp.S1ResidualHandActionCfg(
            entity_name="robot",
            command_name="s1_ref",
            residual_scale=residual_scale,
            ema_alpha=0.4,
        )
    }

    cmd_cfg = mdp.S1GraspLiftCommandCfg(
        robot_name="robot",
        object_name="object",
        grasp_cache_path=grasp_cache_path,
        perception_xy_noise=perception_xy_noise,
        perception_yaw_noise=perception_yaw_noise,
    )
    if contact_pos is not None:
        cmd_cfg.contact_pos = contact_pos
    commands: dict[str, CommandTermCfg] = {"s1_ref": cmd_cfg}

    effective_pose_range = pose_range or {
        "x": (-0.008, 0.008),
        "y": (-0.008, 0.008),
        "yaw": (-0.3, 0.3),
    }

    events: dict[str, EventTermCfg] = {
        "reset_scene_to_default": EventTermCfg(
            func=mdp_events.reset_scene_to_default,
            mode="reset",
        ),
        "randomize_object_pose": EventTermCfg(
            func=mdp.reset_object_pose_world_yaw,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("object"),
                "pose_range": effective_pose_range,
                "velocity_range": {},
            },
        ),
        "randomize_object_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("object", geom_names=".*"),
                "operation": "scale",
                "distribution": "uniform",
                "ranges": (0.5, 1.3),
            },
        ),
        "randomize_object_mass": EventTermCfg(
            func=dr.pseudo_inertia,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("object", body_names=".*"),
                "alpha_range": (-0.18, 0.18),
            },
        ),
    }

    rewards: dict[str, RewardTermCfg] = {
        "object_lift": RewardTermCfg(
            func=mdp.object_lift_reward,
            weight=3.0,
            params={"command_name": "s1_ref", "object_name": "object"},
        ),
        "hold_near_palm": RewardTermCfg(
            func=mdp.object_hold_near_palm_reward,
            weight=1.5,
            params={"command_name": "s1_ref", "object_name": "object", "robot_name": "robot"},
        ),
        "lift_success": RewardTermCfg(
            func=mdp.lift_success_reward,
            weight=5.0,
            params={"command_name": "s1_ref", "object_name": "object"},
        ),
        "finger_ref": RewardTermCfg(
            func=mdp.finger_reference_penalty,
            weight=finger_ref_weight,
            params={"command_name": "s1_ref", "asset_cfg": finger_cfg},
        ),
        "action_l2": RewardTermCfg(
            func=mdp.residual_action_l2_penalty,
            weight=-0.05,
        ),
    }
    if tactiles:
        rewards["tactile_coverage"] = RewardTermCfg(
            func=mdp.tactile_contact_coverage_reward,
            weight=1.0,
            params={"command_name": "s1_ref", "sensor_name": "tactile_619"},
        )
    if use_sustained_rewards:
        rewards["sustained_lift"] = RewardTermCfg(
            func=mdp.sustained_lift_reward,
            weight=4.0,
            params={"command_name": "s1_ref", "object_name": "object"},
        )
        rewards["action_rate"] = RewardTermCfg(
            func=mdp.residual_action_rate_penalty,
            weight=-0.01,
        )

    terminations: dict[str, TerminationTermCfg] = {
        "time_out": TerminationTermCfg(func=mdp_term.time_out, time_out=True),
        "nan_detection": TerminationTermCfg(func=mdp_term.nan_detection),
        "object_dropped": TerminationTermCfg(
            func=mdp.object_dropped,
            params={"command_name": "s1_ref", "object_name": "object"},
        ),
    }

    sensors = (
        (get_tactile_619_sensor_cfg("tactile_619", object_entity="object"),)
        if tactiles
        else ()
    )

    from mjlab.entity import EntityCfg

    scene = SceneCfg(
        num_envs=4 if play else (num_envs if num_envs is not None else _default_num_envs()),
        env_spacing=0.8,
        entities={
            "table": EntityCfg(spec_fn=get_table_spec),
            "robot": get_apex_hand_cfg(tactiles=tactiles, wrist_dof=True),
            "object": get_object_cfg(object_name, **(object_kwargs or {})),
        },
        sensors=sensors,
    )

    sim = SimulationCfg(
        nconmax=1024,
        njmax=4096,
        mujoco=MujocoCfg(
            timestep=0.002,
            integrator="implicitfast",
            cone="elliptic",
            impratio=10.0,
            iterations=100,
            ls_iterations=50,
        ),
    )

    viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD,
        lookat=(0.05, -0.05, 0.15),
        distance=0.55,
        elevation=-20.0,
        azimuth=135.0,
    )

    return ManagerBasedRlEnvCfg(
        decimation=10,  # 50 Hz S0 policy over 500 Hz physics
        episode_length_s=6.0,
        scene=scene,
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        sim=sim,
        viewer=viewer,
    )


def rysen_grasp_lift_ppo_runner_cfg(
    experiment_name: str = "rysen0_grasp_lift",
    *,
    init_std: float = 0.05,
    num_steps_per_env: int = 24,
    max_iterations: int = 500,
    gamma: float = 0.99,
    entropy_coef: float = 0.003,
    learning_rate: float = 5.0e-4,
) -> RslRlOnPolicyRunnerCfg:
    """Asymmetric Actor-Critic PPO config for Rysen APEX Grasp-Lift-Transfer."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": init_std,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=entropy_coef,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=learning_rate,
            schedule="adaptive",
            gamma=gamma,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name,
        logger="tensorboard",
        save_interval=50,
        num_steps_per_env=num_steps_per_env,
        max_iterations=max_iterations,
    )
