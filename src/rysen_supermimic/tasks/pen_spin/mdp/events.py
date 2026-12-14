"""Reset, pen dimension DR, and disturbance events for Rysen APEX Pen Spin."""

from __future__ import annotations

import math

import torch
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
    combine_frame_transforms,
    quat_apply,
    quat_apply_inverse,
    quat_from_angle_axis,
    quat_mul,
    quat_unique,
    sample_uniform,
)

from ..curriculum import get_curriculum_value
from .observations import PEN_SHAFT_AXIS

_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")


def reset_to_reference_state(
    env,
    env_ids,
    command_name: str = "motion",
    object_reset_axial_slide_range: tuple[float, float] = (0.0, 0.0),
    object_reset_roll_range: tuple[float, float] = (0.0, 0.0),
    curriculum_term: str | None = None,
) -> None:
    """Reset all 21 hand joints and the pen pose/velocity to the sampled RSI frame."""
    env_ids = resolve_env_ids(env, env_ids).long()
    motion = env.command_manager.get_term(command_name)
    motion.prepare_reset(env_ids)

    scale = get_curriculum_value(env, curriculum_term, 0.0) if curriculum_term else 1.0
    slide_range = (object_reset_axial_slide_range[0] * scale, object_reset_axial_slide_range[1] * scale)
    roll_range = (object_reset_roll_range[0] * scale, object_reset_roll_range[1] * scale)

    robot = env.scene["robot"]
    obj = env.scene["object"]

    all_joint_ids, _ = robot.find_joints(tuple(robot.joint_names), preserve_order=True)
    j_ids = torch.tensor(all_joint_ids, device=env.device, dtype=torch.long)
    # Match canonical ALL_HAND_JOINTS order to robot.joint_names.
    from ....assets.hand import APEX_ALL_JOINTS

    canonical_ids, _ = robot.find_joints(APEX_ALL_JOINTS, preserve_order=True)
    robot.write_joint_state_to_sim(
        motion.all_joint_pos[env_ids],
        motion.all_joint_vel[env_ids],
        joint_ids=torch.tensor(canonical_ids, device=env.device, dtype=torch.long),
        env_ids=env_ids,
    )
    del j_ids

    palm_pose = motion.palm_pose_w.unsqueeze(0).expand(len(env_ids), -1).clone()
    palm_pose[:, :3] += env.scene.env_origins[env_ids]
    pose_l = motion.object_pose[env_ids]
    pos_w, quat_w = combine_frame_transforms(palm_pose[:, :3], palm_pose[:, 3:], pose_l[:, :3], pose_l[:, 3:])

    axis = torch.zeros_like(pos_w)
    axis[:, PEN_SHAFT_AXIS] = 1.0
    slide = torch.empty((len(env_ids), 1), device=env.device, dtype=pos_w.dtype).uniform_(*slide_range)
    roll = torch.empty((len(env_ids),), device=env.device, dtype=pos_w.dtype).uniform_(*roll_range)
    pos_w = pos_w + quat_apply(quat_w, axis * slide)
    quat_w = quat_unique(quat_mul(quat_w, quat_from_angle_axis(roll, axis)))

    root_state = torch.cat(
        (pos_w, quat_w, motion.object_linvel_w[env_ids], motion.object_angvel_w[env_ids]),
        dim=-1,
    )
    obj.write_root_state_to_sim(root_state, env_ids=env_ids)


@requires_model_fields(
    "geom_size",
    "geom_pos",
    "geom_rbound",
    "geom_aabb",
    "body_inertia",
    "body_iquat",
)
def randomize_pen_dimensions(
    env,
    env_ids,
    diameter_range_m: tuple[float, float] = (0.014, 0.016),
    total_length_range_m: tuple[float, float] = (0.205, 0.265),
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "object", geom_names=("cube", "A_bottom", "A_top"), body_names=("cube",), preserve_order=True
    ),
) -> None:
    env_ids = resolve_env_ids(env, env_ids).long()
    asset = env.scene[asset_cfg.name]
    gids = asset.indexing.geom_ids[asset_cfg.geom_ids].long()
    bids = asset.indexing.body_ids[asset_cfg.body_ids].long()
    model = env.sim.model
    radius = torch.empty(len(env_ids), device=env.device).uniform_(*diameter_range_m) / 2.0
    length = torch.empty_like(radius).uniform_(*total_length_range_m)
    shaft_length = length - 0.072
    half_shaft = shaft_length / 2.0
    end_center = length / 2.0 - 0.018
    shaft, bottom, top = gids.unbind()
    model.geom_size[env_ids, shaft, 0] = radius
    model.geom_size[env_ids, shaft, 1] = half_shaft
    model.geom_pos[env_ids, bottom, PEN_SHAFT_AXIS] = -end_center
    model.geom_pos[env_ids, top, PEN_SHAFT_AXIS] = end_center

    body = bids[0]
    mass = model.body_mass[env_ids % model.body_mass.shape[0], body]
    shaft_vol = torch.pi * radius.square() * shaft_length
    box_vol = 0.018 * 0.018 * 0.036
    density = mass / (shaft_vol + 2.0 * box_vol)
    shaft_m, box_m = density * shaft_vol, density * box_vol
    axial = shaft_m * radius.square() / 2.0 + 2.0 * box_m * (0.018**2 + 0.018**2) / 12.0
    trans = shaft_m * (3.0 * radius.square() + shaft_length.square()) / 12.0
    trans += 2.0 * box_m * ((0.018**2 + 0.036**2) / 12.0 + end_center.square())
    model.body_inertia[env_ids, body] = torch.stack((axial, trans, trans), dim=-1)
    model.body_iquat[env_ids, body] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)


class apply_object_disturbance_wrench:
    """Curriculum-scaled intermittent 6D wrench on the pen body."""

    def __init__(self, cfg, env) -> None:
        asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_OBJECT_CFG)
        asset = env.scene[asset_cfg.name]
        self._body_ids = asset_cfg.body_ids
        self._global_body_ids = asset.indexing.body_ids[self._body_ids].long()
        self._num_bodies = len(self._body_ids) if isinstance(self._body_ids, (list, tuple)) else asset.num_bodies
        self._num_envs = env.num_envs
        self._device = env.device
        shape = (self._num_envs, self._num_bodies, 3)
        self._force = torch.zeros(shape, device=self._device)
        self._torque = torch.zeros(shape, device=self._device)
        self._active = torch.zeros(self._num_envs, device=self._device, dtype=torch.bool)
        self._time_left = torch.zeros(self._num_envs, device=self._device)
        self._decay = torch.ones(self._num_envs, device=self._device)
        self._grav = float(torch.as_tensor(env.sim.model.opt.gravity).reshape(-1)[:3].norm())

    def __call__(
        self,
        env,
        env_ids,
        *,
        grav_mult_range: tuple[float, float] = (0.5, 1.5),
        angular_accel: float = 250.0,
        active_s_range: tuple[float, float] = (0.2, 0.4),
        silence_s_range: tuple[float, float] = (0.6, 1.4),
        decay_to_frac: float = 0.02,
        warmup_time_s: float = 1.0,
        curriculum_term: str = "disturbance_curriculum",
        asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    ) -> None:
        del env_ids
        step_dt = float(env.step_dt)
        scale = get_curriculum_value(env, curriculum_term, 0.0)
        if scale <= 0.0:
            return
        asset = env.scene[asset_cfg.name]
        ep_time = env.episode_length_buf.float() * step_dt
        disturb = ep_time >= warmup_time_s
        self._time_left[disturb] -= step_dt
        expired = disturb & (self._time_left <= 0.0)
        was_active = self._active.clone()

        cont = was_active & disturb
        if cont.any():
            r = self._decay[cont].view(-1, 1, 1)
            self._force[cont] *= r
            self._torque[cont] *= r

        to_act = expired & (~was_active)
        if to_act.any():
            ids = to_act.nonzero(as_tuple=False).squeeze(-1)
            eg, bg = torch.meshgrid(ids, self._global_body_ids, indexing="ij")
            mass = env.sim.model.body_mass[eg, bg]
            f_dir = torch.randn((len(ids), self._num_bodies, 3), device=self._device)
            f_dir = f_dir / f_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            lo, hi = grav_mult_range
            mult = torch.rand((len(ids), 1, 1), device=self._device) * (hi - lo) + lo
            self._force[ids] = f_dir * (mult * self._grav * scale * mass.unsqueeze(-1))

            inertia = env.sim.model.body_inertia[eg, bg]
            iquat = env.sim.model.body_iquat[eg, bg]
            wquat = asset.data.body_link_quat_w[ids][:, self._body_ids]
            p2w = quat_mul(wquat, iquat)
            t_dir = torch.randn((len(ids), self._num_bodies, 3), device=self._device)
            t_dir = t_dir / t_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            tgt_w = t_dir * ((mult / max(hi, 1e-6)) * angular_accel * scale)
            self._torque[ids] = quat_apply(p2w, inertia * quat_apply_inverse(p2w, tgt_w))
            self._active[ids] = True
            dur = sample_uniform(*active_s_range, len(ids), self._device)
            self._time_left[ids] = dur
            self._decay[ids] = decay_to_frac ** (step_dt / dur.clamp_min(step_dt))

        to_sil = expired & was_active
        if to_sil.any():
            ids = to_sil.nonzero(as_tuple=False).squeeze(-1)
            self._force[ids] = 0.0
            self._torque[ids] = 0.0
            self._active[ids] = False
            self._time_left[ids] = sample_uniform(*silence_s_range, len(ids), self._device)

        fout = self._force.clone()
        tout = self._torque.clone()
        fout[~disturb] = 0.0
        tout[~disturb] = 0.0
        asset.write_external_wrench_to_sim(fout, tout, env_ids=None, body_ids=asset_cfg.body_ids)

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self._force[idx] = 0.0
        self._torque[idx] = 0.0
        self._active[idx] = False
        self._time_left[idx] = 0.0
        self._decay[idx] = 1.0
