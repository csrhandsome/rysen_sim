"""ManagerBasedRlEnvCfg for Rysen APEX Cube Reorientation (aligned with Dex-SuperMimic 50 Hz)."""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr, time_out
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
from ...assets.cube import get_cube_cfg
from ...assets.hand import APEX_ACTIVE_JOINTS, APEX_ALL_JOINTS, APEX_TIP_SITES, PALM_ORIGIN, expand_active_to_21
from ...common.contacts import get_finger_self_collision_sensor_cfg
from ...common.observations import (
    active_joint_pos_norm,
    active_joint_pos_rel,
    active_joint_vel_scaled,
    dr_summary_privileged,
    object_vel_palm_local,
)
from ...common.tactile import get_tactile_619_sensor_cfg
from ..pen_spin.mdp.rewards import finger_self_collision_penalty, normalized_joint_torques_l2
from . import mdp


def make_cube_reorient_env_cfg(
    *,
    num_envs: int = 1024,
    edge: float = 0.050,
    mass: float = 0.100,
    play: bool = False,
    tactiles_619: bool = False,
    goal_mode: str = "so3",
    disable_dr: bool = False,
    progress_weight: float = 0.0,
) -> ManagerBasedRlEnvCfg:
    palm_cfg = SceneEntityCfg("robot", body_names=("right_palm_link",), preserve_order=True)
    cage_cfg = SceneEntityCfg("robot", body_names=("right_palm_link", r"right_.*_link[1-4]"), preserve_order=True)
    tip_cfg = SceneEntityCfg("robot", site_names=APEX_TIP_SITES, preserve_order=True)
    active_cfg = SceneEntityCfg("robot", joint_names=APEX_ACTIVE_JOINTS, preserve_order=True)
    object_cfg = SceneEntityCfg("object")
    clean_eval = play or disable_dr
    hist = 3

    policy_terms = {
        "joint_pos": ObservationTermCfg(
            func=active_joint_pos_norm,
            params={"asset_cfg": active_cfg},
            noise=None if clean_eval else UniformNoiseCfg(n_min=-0.04, n_max=0.04),
            history_length=hist,
        ),
        "qpos_error": ObservationTermCfg(
            func=mdp.qpos_error,
            params={"asset_cfg": active_cfg},
            history_length=hist,
        ),
        "cube_pos": ObservationTermCfg(
            func=mdp.cube_pos_palm_local,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg},
            noise=None if clean_eval else UniformNoiseCfg(n_min=-0.006, n_max=0.006),
            history_length=hist,
        ),
        "cube_ori_err": ObservationTermCfg(
            func=mdp.cube_ori_error_6d,
            params={"command_name": "reorient_command", "robot_cfg": palm_cfg, "object_cfg": object_cfg},
            noise=None if clean_eval else UniformNoiseCfg(n_min=-0.04, n_max=0.04),
            history_length=hist,
        ),
        "last_action": ObservationTermCfg(
            func=lambda env: env.action_manager.action,
            history_length=hist,
        ),
    }

    critic_terms = {
        "joint_pos": ObservationTermCfg(func=active_joint_pos_norm, params={"asset_cfg": active_cfg}),
        "qpos_error": ObservationTermCfg(func=mdp.qpos_error, params={"asset_cfg": active_cfg}),
        "cube_pos": ObservationTermCfg(
            func=mdp.cube_pos_palm_local,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg},
        ),
        "cube_ori_err": ObservationTermCfg(
            func=mdp.cube_ori_error_6d,
            params={"command_name": "reorient_command", "robot_cfg": palm_cfg, "object_cfg": object_cfg},
        ),
        "last_action": ObservationTermCfg(func=lambda env: env.action_manager.action),
        "joint_pos_rel": ObservationTermCfg(func=active_joint_pos_rel, params={"asset_cfg": active_cfg}),
        "joint_vel": ObservationTermCfg(func=active_joint_vel_scaled, params={"asset_cfg": active_cfg, "scale": 0.15}),
        "fingertip_positions": ObservationTermCfg(
            func=mdp.fingertip_pos_palm_local,
            params={"tip_cfg": tip_cfg, "robot_cfg": palm_cfg},
            scale=5.0,
        ),
        "cube_vel": ObservationTermCfg(
            func=object_vel_palm_local,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg},
        ),
        "state_progress": ObservationTermCfg(
            func=mdp.command_state_progress,
            params={"command_name": "reorient_command"},
        ),
        "cage_counter": ObservationTermCfg(
            func=mdp.cage_counter_progress,
            params={"max_outside_steps": 25},
        ),
        "dr_params": ObservationTermCfg(
            func=dr_summary_privileged,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("object", body_names=("cube",), geom_names=("cube",)),
            },
        ),
    }

    sensors = [
        ContactSensorCfg(
            name="tip_object_contact",
            primary=ContactMatch(
                mode="geom",
                pattern=r"right_(thumb|index|middle|ring|pinky)_tactile2_collision",
                entity="robot",
            ),
            secondary=ContactMatch(mode="body", pattern="cube", entity="object"),
            secondary_policy="first",
            fields=("found",),
            reduce="mindist",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="palm_proximal_contact",
            primary=ContactMatch(
                mode="body",
                pattern=("right_palm_link", "right_palm_tactile", r"right_.*_link[01]", r"right_.*_tactile0"),
                entity="robot",
            ),
            secondary=ContactMatch(mode="body", pattern="cube", entity="object"),
            secondary_policy="first",
            fields=("found",),
            reduce="mindist",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="distal_object_contact",
            primary=ContactMatch(
                mode="body",
                pattern=(r"right_.*_link[234]", r"right_.*_tactile[12]"),
                entity="robot",
            ),
            secondary=ContactMatch(mode="body", pattern="cube", entity="object"),
            secondary_policy="first",
            fields=("found",),
            reduce="mindist",
            num_slots=1,
        ),
        get_finger_self_collision_sensor_cfg("finger_collision"),
    ]
    if tactiles_619:
        sensors.append(get_tactile_619_sensor_cfg("tactile_619_obj", object_entity="object"))

    start_w = mdp.CUBE_START_WORLD
    init_joint_pos = {
        name: float(val)
        for name, val in zip(APEX_ALL_JOINTS, expand_active_to_21(mdp.CUBE_GRASP_TARGET), strict=True)
    }
    fixed_init = disable_dr or (goal_mode == "single_z30" and not play)
    events: dict[str, EventTermCfg] = {
        "reset_cube_grasp": EventTermCfg(
            func=mdp.reset_cube_grasp,
            mode="reset",
            params={
                "cube_start_world": start_w,
                "pos_noise": 0.001 if play else 0.004,
                "fixed_init": fixed_init,
            },
        ),
        "palm_smooth_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(r"^right_palm_.*",)),
                "operation": "scale",
                "distribution": "uniform",
                "ranges": (0.35, 0.35),
            },
        ),
    }
    if not clean_eval:
        events.update(
            {
                "object_mass": EventTermCfg(
                    func=dr.pseudo_inertia,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("object", body_names=("cube",)),
                        "alpha_range": (0.5 * math.log(0.6), 0.5 * math.log(1.4)),
                    },
                ),
                "object_friction": EventTermCfg(
                    func=dr.geom_friction,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("object", geom_names=("cube",)),
                        "operation": "scale",
                        "distribution": "uniform",
                        "ranges": (0.7, 1.3),
                    },
                ),
                "pd_gains": EventTermCfg(
                    func=dr.pd_gains,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("robot"),
                        "kp_range": (0.85, 1.15),
                        "kd_range": (0.8, 1.2),
                        "distribution": "log_uniform",
                        "operation": "scale",
                    },
                ),
            }
        )

    rewards: dict[str, RewardTermCfg] = {
        "orientation_alignment": RewardTermCfg(
            func=mdp.orientation_alignment_linear,
            weight=15.0,
            params={"command_name": "reorient_command", "object_cfg": object_cfg, "bound": 0.20, "margin": math.pi},
        ),
        "hold_escalation": RewardTermCfg(
            func=mdp.hold_escalation_reward,
            weight=4.694,
            params={"command_name": "reorient_command"},
        ),
        "palm_detach": RewardTermCfg(
            func=mdp.palm_detach_reward,
            weight=2.0,
            params={"palm_sensor_name": "palm_proximal_contact", "distal_sensor_name": "distal_object_contact"},
        ),
        "tip_slide": RewardTermCfg(
            func=mdp.TipSlidePenalty,
            weight=-0.3,
            params={"robot_cfg": tip_cfg, "object_cfg": object_cfg, "sensor_name": "tip_object_contact"},
        ),
        "cage_escape": RewardTermCfg(
            func=mdp.CageEscapePenalty,
            weight=-500.0,
            params={
                "robot_cfg": cage_cfg,
                "object_cfg": object_cfg,
                "margin": 0.01,
                "up_margin": 0.03,
                "up_axis": 0,
                "max_outside_steps": 25,
                "drop_scale": 4.0,
                "counter_decay_rate": 0.5,
                "max_count": 37.5,
            },
        ),
        "hand_pose": RewardTermCfg(
            func=mdp.hand_pose_reg,
            weight=-0.2,
            params={"asset_cfg": active_cfg},
        ),
        "action_hf": RewardTermCfg(
            func=mdp.ActionHighFreqPenalty,
            weight=-20.0,
        ),
        "torque": RewardTermCfg(
            func=normalized_joint_torques_l2,
            weight=-2.0,
            params={"asset_cfg": SceneEntityCfg("robot", actuator_names=tuple(f"act_{j}" for j in APEX_ACTIVE_JOINTS), preserve_order=True)},
        ),
        "finger_collision": RewardTermCfg(
            func=finger_self_collision_penalty,
            weight=-1.0,
            params={"sensor_name": "finger_collision"},
        ),
    }
    if progress_weight != 0.0:
        rewards["orientation_progress"] = RewardTermCfg(
            func=mdp.orientation_progress_reward,
            weight=float(progress_weight),
            params={"command_name": "reorient_command", "object_cfg": object_cfg},
        )

    terminations = {
        "time_out": TerminationTermCfg(func=time_out, time_out=True),
        "nan_guard": TerminationTermCfg(func=mdp.cube_nan_guard, params={"object_cfg": object_cfg}),
        "cage_drop": TerminationTermCfg(
            func=mdp.cube_dropped,
            params={"robot_cfg": palm_cfg, "object_cfg": object_cfg, "max_outside_steps": 25},
            time_out=False,
        ),
    }

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                "robot": get_apex_mjlab_cfg(
                    palm_pos=PALM_ORIGIN,
                    palm_quat=mdp.CUBE_PALM_QUAT,
                    init_joint_pos=init_joint_pos,
                    tactiles_619=tactiles_619,
                    condim=4,
                    exclude_thumb_palm_collision=True,
                    actuator_kp=6.0,
                    actuator_kv=0.15,
                ),
                "object": get_cube_cfg(edge=edge, mass=mass),
            },
            sensors=tuple(sensors),
            num_envs=num_envs,
            env_spacing=0.0,
        ),
        observations={
            "policy": ObservationGroupCfg(policy_terms, concatenate_terms=True, enable_corruption=not clean_eval),
            "critic": ObservationGroupCfg(critic_terms, concatenate_terms=True, enable_corruption=False),
        },
        actions={
            "joint_pos": mdp.ApexCubeActionCfg(
                entity_name="robot",
                actuator_names=APEX_ACTIVE_JOINTS,
                action_scale=0.90,
                alpha=0.30,
                max_speed_rad_s=5.0,
                warmup_time_s=0.40,
            )
        },
        commands={
            "reorient_command": mdp.InHandCubeCommandCfg(
                success_threshold_rad=0.20,
                success_hold_steps=13,
                goal_switch_delay=50,
                goal_mode=goal_mode,
                goal_curriculum_steps=0 if play else 4000,
            )
        },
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
            njmax=6144,
            contact_sensor_maxmatch=512,
            mujoco=MujocoCfg(timestep=0.005, integrator="implicitfast", impratio=4.0, iterations=16, ls_iterations=24),
        ),
        decimation=4,  # 50 Hz
        episode_length_s=20.0,
    )
