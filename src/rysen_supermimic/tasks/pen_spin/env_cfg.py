"""ManagerBasedRlEnvCfg for Rysen APEX Right Hand Pen Spin (50 Hz control, 200 Hz physics)."""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr, time_out
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from ...assets.apex_mjlab import get_apex_mjlab_cfg
from ...assets.hand import APEX_ACTIVE_JOINTS, APEX_HAND_LINK_NAMES, PALM_ORIGIN, PALM_QUAT
from ...assets.pen import get_pen_cfg
from ...common.contacts import get_finger_self_collision_sensor_cfg, get_pad_object_contact_sensor_cfg
from ...common.randomization import randomize_contact_params
from ...common.tactile import get_tactile_619_sensor_cfg
from ...motion.motion_library import DEFAULT_RYSEN_MOTION_DIR
from . import mdp
from .curriculum import linear_step_curriculum


def make_pen_spin_env_cfg(
    *,
    num_envs: int = 1024,
    motion_dir: str = str(DEFAULT_RYSEN_MOTION_DIR),
    recipe_path: str | None = None,
    play: bool = False,
    tactiles_619: bool = True,
    enable_disturbance: bool = True,
) -> ManagerBasedRlEnvCfg:
    """Create the Rysen APEX Right Hand Pen Spin MJLab environment config."""
    palm_cfg = SceneEntityCfg("robot", body_names=("right_palm_link",), preserve_order=True)
    active_joints_cfg = SceneEntityCfg("robot", joint_names=APEX_ACTIVE_JOINTS, preserve_order=True)
    hand_links_cfg = SceneEntityCfg("robot", body_names=APEX_HAND_LINK_NAMES, preserve_order=True)
    object_cfg = SceneEntityCfg("object")

    # Shared non-tactile policy observations (identical across Baseline, MLP, and CNN students).
    policy_terms: dict[str, ObservationTermCfg] = {
        "motion": ObservationTermCfg(func=lambda env: env.command_manager.get_command("motion")),
        "joint_pos": ObservationTermCfg(
            func=mdp.active_joint_pos_rel,
            params={"asset_cfg": active_joints_cfg, "biased": not play},
            noise=None if play else UniformNoiseCfg(n_min=-0.015, n_max=0.015),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.active_joint_vel_scaled,
            params={"asset_cfg": active_joints_cfg, "scale": 0.25},
            noise=None if play else UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        ),
        "object_pose": (
            ObservationTermCfg(
                func=mdp.object_axis_points_palm_local_bounded,
                params={"command_name": "motion", "robot_cfg": palm_cfg, "object_cfg": object_cfg},
            )
            if play
            else ObservationTermCfg(
                func=mdp.ObjectPoseCameraModel,
                params={
                    "command_name": "motion",
                    "robot_cfg": palm_cfg,
                    "object_cfg": object_cfg,
                    "bias_position_m": (-0.006, 0.006),
                    "bias_orientation_rad": (-0.04, 0.04),
                    "noise_position_m": (-0.002, 0.002),
                    "noise_orientation_rad": (-0.015, 0.015),
                    "lag_ticks": (1, 1),
                    "dropout_enter_prob": 0.02,
                    "dropout_continue_prob": 0.75,
                    "dropout_max_ticks": 30,
                },
            )
        ),
        "last_action": ObservationTermCfg(
            func=lambda env: env.action_manager.action,
        ),
    }

    # Privileged clean critic/teacher frame (unbiased, includes link pos & object vel).
    critic_terms: dict[str, ObservationTermCfg] = {
        "motion": ObservationTermCfg(func=lambda env: env.command_manager.get_command("motion")),
        "joint_pos": ObservationTermCfg(
            func=mdp.active_joint_pos_rel,
            params={"asset_cfg": active_joints_cfg, "biased": False},
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.active_joint_vel_scaled,
            params={"asset_cfg": active_joints_cfg, "scale": 0.25},
        ),
        "object_pose": ObservationTermCfg(
            func=mdp.object_axis_points_palm_local_bounded,
            params={"command_name": "motion", "robot_cfg": palm_cfg, "object_cfg": object_cfg},
        ),
        "last_action": ObservationTermCfg(func=lambda env: env.action_manager.action),
        "object_vel": ObservationTermCfg(
            func=mdp.object_vel_palm_local,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg},
        ),
        "link_pos": ObservationTermCfg(
            func=mdp.link_pos_palm_local,
            params={"link_cfg": hand_links_cfg, "robot_cfg": palm_cfg},
        ),
        "joint_position_error": ObservationTermCfg(
            func=mdp.joint_position_error,
            params={"joint_cfg": active_joints_cfg, "command_name": "motion"},
        ),
        "link_position_error": ObservationTermCfg(
            func=mdp.link_position_error,
            params={"link_cfg": hand_links_cfg, "robot_cfg": palm_cfg, "command_name": "motion"},
        ),
    }

    sensors = [
        get_pad_object_contact_sensor_cfg("pad_object_contact", object_entity="object"),
        get_finger_self_collision_sensor_cfg("finger_collision"),
    ]
    if tactiles_619:
        sensors.append(get_tactile_619_sensor_cfg("tactile_619_obj", object_entity="object"))

    events: dict[str, EventTermCfg] = {
        "reset_to_reference_state": EventTermCfg(
            func=mdp.reset_to_reference_state,
            mode="reset",
            params={
                "command_name": "motion",
                "object_reset_axial_slide_range": (0.0, 0.0) if play else (-0.015, 0.015),
                "object_reset_roll_range": (0.0, 0.0) if play else (-math.radians(15.0), math.radians(15.0)),
                "curriculum_term": None if play else "disturbance_curriculum",
            },
        ),
    }
    if not play:
        contact_geoms = SceneEntityCfg(
            "robot",
            geom_names=(
                r"^right_palm_tactile_collision$",
                r"^right_(thumb|index|middle|ring|pinky)_tactile[0-2]_collision$",
                r"^right_(thumb|index|middle|ring|pinky)_link[1-4]_collision_\d+$",
            ),
        )
        robot_joints = SceneEntityCfg("robot", joint_names=".*")
        events.update(
            {
                "object_com_axial": EventTermCfg(
                    func=dr.body_com_offset,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("object", body_names=("cube",)),
                        "operation": "add",
                        "ranges": (-0.03, 0.03),
                        "axes": (0,),
                    },
                ),
                "robot_friction": EventTermCfg(
                    func=dr.geom_friction,
                    mode="startup",
                    params={
                        "asset_cfg": contact_geoms,
                        "operation": "abs",
                        "distribution": "log_uniform",
                        "ranges": (0.5, 1.4),
                        "axes": [0],
                    },
                ),
                "contact_params": EventTermCfg(
                    func=randomize_contact_params,
                    mode="startup",
                    params={"robot_cfg": contact_geoms},
                ),
                "object_mass": EventTermCfg(
                    func=dr.pseudo_inertia,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("object", body_names=("cube",)),
                        "alpha_range": (0.5 * math.log(0.5), 0.5 * math.log(1.5)),
                    },
                ),
                "pen_dimensions": EventTermCfg(
                    func=mdp.randomize_pen_dimensions,
                    mode="startup",
                    params={
                        "diameter_range_m": (0.014, 0.016),
                        "total_length_range_m": (0.215, 0.260),
                    },
                ),
                "pd_gains": EventTermCfg(
                    func=dr.pd_gains,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("robot"),
                        "kp_range": (0.9, 1.1),
                        "kd_range": (0.85, 1.15),
                        "distribution": "log_uniform",
                        "operation": "scale",
                    },
                ),
                "encoder_bias": EventTermCfg(
                    func=dr.encoder_bias,
                    mode="startup",
                    params={"asset_cfg": robot_joints, "bias_range": (-0.008, 0.008)},
                ),
            }
        )
        if enable_disturbance:
            events["object_disturbance"] = EventTermCfg(
                func=mdp.apply_object_disturbance_wrench,
                mode="step",
                params={"curriculum_term": "disturbance_curriculum"},
            )

    rewards: dict[str, RewardTermCfg] = {
        "object_pos": RewardTermCfg(
            func=mdp.object_position_tracking_reward,
            weight=2.0,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg, "sigma": 0.05},
        ),
        "object_rot": RewardTermCfg(
            func=mdp.object_axis_point_tracking_reward,
            weight=8.0,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg, "sigma": 0.04},
        ),
        "link_pos": RewardTermCfg(
            func=mdp.link_position_tracking_reward,
            weight=1.0,
            params={"link_cfg": hand_links_cfg, "robot_cfg": palm_cfg, "sigma": 0.025},
        ),
        "joint_pos": RewardTermCfg(
            func=mdp.joint_position_tracking_reward,
            weight=1.0,
            params={"joint_cfg": active_joints_cfg, "sigma": 0.12},
        ),
        "spin_progress": RewardTermCfg(
            func=mdp.spin_progress_reward,
            weight=2.0,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg},
        ),
        "contact_tracking": RewardTermCfg(
            func=mdp.contact_tracking_reward,
            weight=1.0,
            params={"sensor_name": "pad_object_contact"},
        ),
        "action_rate": RewardTermCfg(
            func=mdp.action_rate_combined,
            weight=-0.08,
        ),
        "torque": RewardTermCfg(
            func=mdp.normalized_joint_torques_l2,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot", actuator_names=tuple(f"act_{j}" for j in APEX_ACTIVE_JOINTS), preserve_order=True)},
        ),
        "overcurrent": RewardTermCfg(
            func=mdp.sustained_overcurrent,
            weight=-2.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", actuator_names=tuple(f"act_{j}" for j in APEX_ACTIVE_JOINTS), preserve_order=True),
                "charge_s": 1.0,
                "leak_s": 2.0,
                "threshold": 0.8,
            },
        ),
        "finger_collision": RewardTermCfg(
            func=mdp.finger_self_collision_penalty,
            weight=-0.5,
            params={"sensor_name": "finger_collision"},
        ),
    }

    terminations: dict[str, TerminationTermCfg] = {
        "time_out": TerminationTermCfg(func=time_out, time_out=True),
        "unstable": TerminationTermCfg(func=mdp.numerical_instability, params={"object_cfg": object_cfg}),
        "object_position_error": TerminationTermCfg(
            func=mdp.object_position_error_exceeded,
            params={
                "robot_cfg": palm_cfg,
                "object_cfg": object_cfg,
                "threshold": 0.18 if play else 0.06,
            },
            time_out=False,
        ),
        "reference_end": TerminationTermCfg(func=mdp.reference_end, time_out=True),
    }
    if not play:
        terminations["object_orientation_error"] = TerminationTermCfg(
            func=mdp.object_shaft_direction_error_exceeded,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg, "threshold_deg": 65.0},
            time_out=False,
        )

    curriculum = (
        {}
        if play
        else {
            "disturbance_curriculum": CurriculumTermCfg(
                func=linear_step_curriculum,
                params={"total_env_steps": 180_000, "warmup_env_steps": 25_000},
            )
        }
    )

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                "robot": get_apex_mjlab_cfg(palm_pos=PALM_ORIGIN, palm_quat=PALM_QUAT, tactiles_619=tactiles_619, condim=4),
                "object": get_pen_cfg(mass=0.030),
            },
            sensors=tuple(sensors),
            num_envs=num_envs,
            env_spacing=0.0,
        ),
        observations={
            "policy": ObservationGroupCfg(policy_terms, concatenate_terms=True, enable_corruption=not play),
            "critic": ObservationGroupCfg(critic_terms, concatenate_terms=True, enable_corruption=False),
        },
        actions={
            "joint_pos": mdp.ApexResidualEMAActionCfg(
                entity_name="robot",
                actuator_names=APEX_ACTIVE_JOINTS,
                scale=0.45,
                residual_clip=(-0.6, 0.6),
                alpha=0.5,
                mask_prob=0.0 if play else 0.04,
                mask_num_dofs=2,
                mask_duration_min=1,
                mask_duration_max=4,
                mask_curriculum_term=None if play else "disturbance_curriculum",
            )
        },
        commands={
            "motion": mdp.ApexPenSpinCommandCfg(
                motion_dir=motion_dir,
                recipe_path=recipe_path,
                trajectory_sampling_mode="uniform" if play else "adaptive",
                first_frame_hold_prob=1.0 if play else 0.15,
                first_frame_hold_s=(0.4, 0.4) if play else (0.3, 1.5),
            )
        },
        events=events,
        curriculum=curriculum,
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(
            lookat=(0.12, 0.0, PALM_ORIGIN[2] + 0.06),
            distance=0.42,
            elevation=-22.0,
            azimuth=-40.0,
            origin_type=ViewerConfig.OriginType.WORLD,
        ),
        sim=SimulationCfg(
            nconmax=512,
            njmax=4096,
            contact_sensor_maxmatch=512,
            mujoco=MujocoCfg(timestep=0.005, integrator="implicitfast", impratio=2.0, iterations=12, ls_iterations=20),
        ),
        decimation=4,
        episode_length_s=30.0,
    )
    return cfg
