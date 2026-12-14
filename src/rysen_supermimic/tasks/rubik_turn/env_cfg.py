"""ManagerBasedRlEnvCfg for Rysen APEX Single-Axis Rubik Face Turn."""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr, is_terminated, time_out
from mjlab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from ...assets.apex_mjlab import get_apex_mjlab_cfg
from ...assets.hand import APEX_ACTIVE_JOINTS, PALM_ORIGIN, PALM_QUAT
from ...assets.rubik import get_single_axis_rubik_cfg
from ...common.contacts import PAD_OBJECT_PATTERN, get_finger_self_collision_sensor_cfg, get_pad_object_contact_sensor_cfg
from ...common.observations import active_joint_pos_norm, active_joint_vel_scaled, object_vel_palm_local
from ...common.tactile import get_tactile_619_sensor_cfg
from ..cube_reorient.mdp import target_pos_norm
from ..pen_spin.mdp.rewards import action_rate_combined, finger_self_collision_penalty, normalized_joint_torques_l2
from . import mdp


def make_rubik_turn_env_cfg(
    *,
    num_envs: int = 1024,
    edge: float = 0.056,
    total_mass: float = 0.105,
    play: bool = False,
    tactiles_619: bool = True,
) -> ManagerBasedRlEnvCfg:
    palm_cfg = SceneEntityCfg("robot", body_names=("right_palm_link",), preserve_order=True)
    active_cfg = SceneEntityCfg("robot", joint_names=APEX_ACTIVE_JOINTS, preserve_order=True)
    object_cfg = SceneEntityCfg("object")

    policy_terms = {
        "joint_pos": ObservationTermCfg(
            func=active_joint_pos_norm,
            params={"asset_cfg": active_cfg},
            noise=None if play else UniformNoiseCfg(n_min=-0.02, n_max=0.02),
        ),
        "joint_vel": ObservationTermCfg(
            func=active_joint_vel_scaled,
            params={"asset_cfg": active_cfg, "scale": 0.15},
            noise=None if play else UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        ),
        "target_pos": ObservationTermCfg(func=target_pos_norm),
        "rubik_base": ObservationTermCfg(
            func=mdp.rubik_base_pose_palm_local,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg},
            noise=None if play else UniformNoiseCfg(n_min=-0.02, n_max=0.02),
        ),
        "hinge": ObservationTermCfg(
            func=mdp.rubik_hinge_state,
            params={"object_cfg": object_cfg, "command_name": "rubik_command"},
            noise=None if play else UniformNoiseCfg(n_min=-0.03, n_max=0.03),
        ),
        "command": ObservationTermCfg(func=lambda env: env.command_manager.get_command("rubik_command")),
        "last_action": ObservationTermCfg(func=lambda env: env.action_manager.action),
    }

    critic_terms = {
        "joint_pos": ObservationTermCfg(func=active_joint_pos_norm, params={"asset_cfg": active_cfg}),
        "joint_vel": ObservationTermCfg(func=active_joint_vel_scaled, params={"asset_cfg": active_cfg, "scale": 0.15}),
        "target_pos": ObservationTermCfg(func=target_pos_norm),
        "rubik_base": ObservationTermCfg(
            func=mdp.rubik_base_pose_palm_local,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg},
        ),
        "base_vel": ObservationTermCfg(
            func=object_vel_palm_local,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg},
        ),
        "hinge": ObservationTermCfg(
            func=mdp.rubik_hinge_state,
            params={"object_cfg": object_cfg, "command_name": "rubik_command"},
        ),
        "command": ObservationTermCfg(func=lambda env: env.command_manager.get_command("rubik_command")),
        "last_action": ObservationTermCfg(func=lambda env: env.action_manager.action),
    }

    sensors = [
        get_pad_object_contact_sensor_cfg("pad_object_contact", object_entity="object"),
        get_finger_self_collision_sensor_cfg("finger_collision"),
        ContactSensorCfg(
            name="base_layer_contact",
            primary=ContactMatch(mode="geom", pattern=PAD_OBJECT_PATTERN, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="rubik_base", entity="object"),
            secondary_policy="first",
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="top_layer_contact",
            primary=ContactMatch(mode="geom", pattern=PAD_OBJECT_PATTERN, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="top_layer", entity="object"),
            secondary_policy="first",
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
    ]
    if tactiles_619:
        sensors.append(get_tactile_619_sensor_cfg("tactile_619_obj", object_entity="object"))

    start_w = (0.105, -0.005, PALM_ORIGIN[2] + 0.060)
    events: dict[str, EventTermCfg] = {
        "reset_rubik_grasp": EventTermCfg(
            func=mdp.reset_rubik_grasp,
            mode="reset",
            params={
                "cube_start_world": start_w,
                "pos_noise": 0.001 if play else 0.003,
                "yaw_noise_rad": 0.05 if play else 0.25,
            },
        ),
        "detent_torque": EventTermCfg(
            func=mdp.apply_rubik_detent_torque,
            mode="step",
            params={"detent_stiffness": 0.0025},
        ),
    }
    if not play:
        events.update(
            {
                "object_mass": EventTermCfg(
                    func=dr.pseudo_inertia,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("object", body_names=("rubik_base", "top_layer")),
                        "alpha_range": (0.5 * math.log(0.75), 0.5 * math.log(1.30)),
                    },
                ),
                "hinge_damping": EventTermCfg(
                    func=dr.dof_damping,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("object", joint_names=("face_hinge",)),
                        "operation": "scale",
                        "ranges": (0.7, 1.5),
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
            }
        )

    rewards = {
        "face_progress": RewardTermCfg(
            func=mdp.face_progress_reward,
            weight=600.0,  # * dt(0.02) = 12.0 per rad rotated
            params={"command_name": "rubik_command"},
        ),
        "face_angle": RewardTermCfg(
            func=mdp.face_angle_tracking_reward,
            weight=15.0,  # * dt(0.02) = 0.30 at err=0, ~0 far away
            params={"command_name": "rubik_command"},
        ),
        "turn_success": RewardTermCfg(
            func=mdp.face_turn_success_reward,
            weight=3000.0,  # * dt(0.02) = +60.0 per completed face turn
            params={"command_name": "rubik_command"},
        ),
        "base_drift": RewardTermCfg(
            func=mdp.rubik_base_stability_reward,
            weight=-0.25,  # gentle centering without preventing tangential push
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg, "command_name": "rubik_command"},
        ),
        "drop_penalty": RewardTermCfg(func=is_terminated, weight=-250.0),  # * dt(0.02) = -5.0
        "action_rate": RewardTermCfg(func=action_rate_combined, weight=-0.0002),
        "torque": RewardTermCfg(
            func=normalized_joint_torques_l2,
            weight=-0.005,
            params={"asset_cfg": SceneEntityCfg("robot", actuator_names=tuple(f"act_{j}" for j in APEX_ACTIVE_JOINTS), preserve_order=True)},
        ),
        "finger_collision": RewardTermCfg(
            func=finger_self_collision_penalty,
            weight=-0.02,
            params={"sensor_name": "finger_collision"},
        ),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=time_out, time_out=True),
        "nan_guard": TerminationTermCfg(func=mdp.rubik_nan_guard, params={"object_cfg": object_cfg}),
        "drop": TerminationTermCfg(
            func=mdp.rubik_dropped,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg},
            time_out=False,
        ),
    }

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                "robot": get_apex_mjlab_cfg(
                    palm_pos=PALM_ORIGIN,
                    palm_quat=PALM_QUAT,
                    init_joint_pos=None,
                    tactiles_619=tactiles_619,
                    condim=4,
                ),
                "object": get_single_axis_rubik_cfg(edge=edge, total_mass=total_mass),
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
            "joint_pos": mdp.ApexRubikActionCfg(
                entity_name="robot",
                actuator_names=APEX_ACTIVE_JOINTS,
                action_scale=1.05,
                alpha=0.50,
                max_speed_rad_s=4.5,
            )
        },
        commands={"rubik_command": mdp.RubikTurnCommandCfg()},
        events=events,
        curriculum={},
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(
            lookat=start_w,
            distance=0.40,
            elevation=-25.0,
            azimuth=-45.0,
            origin_type=ViewerConfig.OriginType.WORLD,
        ),
        sim=SimulationCfg(
            nconmax=512,
            njmax=4096,
            contact_sensor_maxmatch=512,
            mujoco=MujocoCfg(timestep=0.005, integrator="implicitfast", impratio=4.0, iterations=12, ls_iterations=20),
        ),
        decimation=4,
        episode_length_s=15.0,
    )
