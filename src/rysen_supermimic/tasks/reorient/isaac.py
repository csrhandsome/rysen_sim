"""Isaac Sim 6.2 / Isaac Lab 3.0 PhysX implementation of the Apex task."""

import math
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
import torch

from ...assets.hand import JOINTS, PALM_ORIGIN, PALM_QUAT, cube_start
from . import mdp
from .task import ReorientTask


def official_hand_module(third_party):
    path = third_party / "rysen-description/apex_hand/usd/examples/lib/hand.py"
    if not path.is_file():
        raise FileNotFoundError(f"RYSEN USD example is missing: {path}")
    spec = spec_from_file_location("rysen_official_usd_hand", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def simulation_config(device):
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg

    return sim_utils.SimulationCfg(dt=0.002, device=device, physics=PhysxCfg())


def _rotation_columns_torch(quat):
    quat = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = quat.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
        2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
    ), dim=-1)


def _yaw_goal_torch(quat, angle_rad):
    w, x, y, z = quat.unbind(-1)
    c, s = math.cos(angle_rad / 2), math.sin(angle_rad / 2)
    return torch.stack((c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), dim=-1)


def _angle_error_torch(quat, goal):
    dot = (quat * goal).sum(dim=-1).abs().clamp(0.0, 1.0)
    return 2.0 * torch.arccos(dot)


def _observation_torch(q, dq, cube_pos, cube_quat, goal, target, low, high):
    span = high - low
    return torch.cat((
        2.0 * (q - low) / span - 1.0,
        torch.clamp(dq / 10.0, -5.0, 5.0),
        2.0 * (target - low) / span - 1.0,
        cube_pos / 0.15,
        _rotation_columns_torch(cube_quat),
        _rotation_columns_torch(goal),
    ), dim=-1).to(torch.float32)


def _position_target_torch(action, previous, low, high, center, scale, alpha, max_step):
    requested = torch.clamp(center + scale * torch.clamp(action, -1.0, 1.0), low, high)
    return torch.clamp(
        previous + torch.clamp(alpha * (requested - previous), -max_step, max_step),
        low,
        high,
    )


class IsaacReorientEnv(ReorientTask):
    backend = "isaac"

    def __init__(self, third_party, config, sim_cfg, *, randomize=False, render=False, num_envs=1):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
        from isaaclab.utils import configclass, instantiate

        hand = official_hand_module(third_party)
        manifest = hand.manifest("right")
        robot_cfg = hand.hand_cfg(
            "right", prim_path="{ENV_REGEX_NS}/Robot", pos=PALM_ORIGIN, rot=PALM_QUAT,
        )
        # The mount angles above use the vendor helper's WXYZ convention.
        robot_cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)
        mount_joints = manifest["mount_joints"]
        mount = robot_cfg.init_state.joint_pos
        # PhysX 6.2 mount translations match world coordinates; mount_ry has inverted sign.
        mount.update(zip(mount_joints[:3], PALM_ORIGIN))
        mount[mount_joints[4]] = -mount[mount_joints[4]]
        cube_cfg = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(config.cube_edge,) * 3,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=config.cube_mass),
                physics_material=UsdPhysicsRigidBodyMaterialCfg(
                    static_friction=0.8, dynamic_friction=0.65,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.4, 0.8)),
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=cube_start(config.cube_edge), rot=(0.0, 0.0, 0.0, 1.0),
            ),
        )

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(
                prim_path="/World/ground",
                spawn=sim_utils.CuboidCfg(
                    size=(100.0, 100.0, 0.10),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
            )
            light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
            robot = robot_cfg
            cube = cube_cfg
            # Use aggregate body contact reporting on the cube; collider-level
            # filter expressions fail in PhysX GPU mode, and the cube is >=36 cm
            # above the ground whenever not dropped.
            contact = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Cube",
                update_period=0.0,
            )

        self.sim = sim_utils.SimulationContext(sim_cfg)
        if render:
            self.sim.set_camera_view(eye=(0.50, -0.38, 0.63), target=(0.10, 0.02, 0.36))
        self.num_envs = int(num_envs)
        self.scene = instantiate(SceneCfg(num_envs=self.num_envs, env_spacing=0.6))
        if render:
            edge = config.cube_edge
            marker = sim_utils.CuboidCfg(
                size=(edge * 0.35, edge * 0.17, 0.0003),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.65, 0.08)),
            )
            marker.func("/World/envs/env_0/Cube/DirectionMark", marker,
                        translation=(edge * 0.17, 0, edge / 2 + 0.0002))
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.cube = self.scene["cube"]
        self.contact = self.scene["contact"]
        self.device = self.robot.device
        self.render = render
        self.randomize = randomize
        self.dt = self.sim.get_physics_dt()

        index = {name: idx for idx, name in enumerate(self.robot.joint_names)}
        joints = {joint["name"]: joint for joint in manifest["joints"]}
        names = [f"right_{joint}" for joint in JOINTS]
        if set(names) != {name for name, joint in joints.items() if not joint["mimic"]}:
            raise ValueError("The official USD manifest does not expose the expected 16 independent joints")
        self.drives = [index[name] for name in names]
        self._drives_t = torch.tensor(self.drives, dtype=torch.long, device=self.device)
        limits = np.array([(joints[name]["lower"], joints[name]["upper"]) for name in names])
        self.mimics = [(index[follower], index[driver], scale, offset)
                       for follower, driver, scale, offset in hand.mimic_pairs("right")]
        self._num_all_joints = len(index)
        self.targets = torch.zeros(
            (self.num_envs, self._num_all_joints), dtype=torch.float32, device=self.device,
        )
        for name, value in mount.items():
            self.targets[:, index[name]] = value
        super().__init__(config, limits, self.dt)

        self.palm_origin_t = torch.tensor(PALM_ORIGIN, dtype=torch.float32, device=self.device)
        self.low_t = torch.tensor(self.limits[:, 0], dtype=torch.float32, device=self.device)
        self.high_t = torch.tensor(self.limits[:, 1], dtype=torch.float32, device=self.device)
        self.center_t = torch.tensor(self.center, dtype=torch.float32, device=self.device)
        self.target_t = self.center_t.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.start_pos_t = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.goal_t = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self.error_t = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.steps_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.held_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.hold_target = int(np.ceil(config.success_hold_seconds * config.control_hz))
        self.max_episode_steps = round(config.episode_seconds * config.control_hz)
        self._yaw_rad = float(np.deg2rad(config.yaw_degrees))
        self._tol_rad = float(np.deg2rad(config.tolerance_degrees))
        self._all_env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self._settled_joint_pos = None
        self._settled_cube_rel_pos = None
        self._settled_cube_quat_xyzw = None
        self._calibrate_settled_state()

    def is_running(self):
        return self.sim.is_running()

    def _calibrate_settled_state(self):
        self.scene.reset()
        self.target_t[:] = self.center_t
        self._set_targets()
        self.robot.write_joint_position_to_sim_index(position=self.targets)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(self.targets))
        base_pos = torch.tensor(cube_start(self.cfg.cube_edge), dtype=torch.float32, device=self.device)
        pose = torch.zeros((self.num_envs, 7), dtype=torch.float32, device=self.device)
        pose[:, :3] = self.scene.env_origins + base_pos
        pose[:, 6] = 1.0
        self.cube.write_root_link_pose_to_sim_index(root_pose=pose)
        self.cube.write_root_com_velocity_to_sim_index(
            root_velocity=torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device),
        )
        self._advance(round(0.30 / self.dt))
        pos, _ = self._cube_pose_batch()
        contact = self._hand_contact_batch(pos)
        if not bool((pos[:, 2] > self.cfg.drop_height).all() and contact.all()):
            raise RuntimeError(f"Cube reset failed to settle in hand at {pos[0].tolist()}")
        self._settled_joint_pos = self.robot.data.joint_pos.torch[:1].clone()
        self._settled_cube_rel_pos = (
            self.cube.data.root_link_pose_w.torch[0, :3] - self.scene.env_origins[0]
        ).clone()
        self._settled_cube_quat_xyzw = self.cube.data.root_link_pose_w.torch[0, 3:7].clone()

    def _cube_pose_batch(self):
        pose = self.cube.data.root_link_pose_w.torch
        pos = pose[:, :3] - self.scene.env_origins - self.palm_origin_t
        quat = pose[:, [6, 3, 4, 5]]
        return pos, quat

    def _cube_pose(self):
        pos, quat = self._cube_pose_batch()
        return pos[0].cpu().numpy(), quat[0].cpu().numpy().astype(float)

    def _joint_state_batch(self):
        q = self.robot.data.joint_pos.torch[:, self._drives_t]
        dq = self.robot.data.joint_vel.torch[:, self._drives_t]
        return q, dq

    def _joint_state(self):
        q, dq = self._joint_state_batch()
        return q[0].cpu().numpy(), dq[0].cpu().numpy()

    def _hand_contact_batch(self, cube_pos=None):
        forces = self.contact.data.net_forces_w.torch
        in_contact = torch.linalg.vector_norm(forces, dim=-1).squeeze(-1) > 0.01
        if cube_pos is not None:
            in_contact = in_contact & (cube_pos[:, 2] >= self.cfg.drop_height)
        return in_contact

    def _hand_contact(self):
        pos, _ = self._cube_pose_batch()
        return bool(self._hand_contact_batch(pos)[0].item())

    def _set_targets(self):
        self.targets[:, self._drives_t] = self.target_t
        for follower, driver, scale, offset in self.mimics:
            self.targets[:, follower] = scale * self.targets[:, driver] + offset
        self.robot.actuators.target_command.set_position_index(value=self.targets, full_data=True)

    def _obs_batch(self):
        pos, quat = self._cube_pose_batch()
        q, dq = self._joint_state_batch()
        return _observation_torch(
            q, dq, pos, quat, self.goal_t, self.target_t, self.low_t, self.high_t,
        )

    def reset_envs(self, env_ids=None):
        if env_ids is None:
            env_ids = self._all_env_ids
        count = len(env_ids)
        if count == 0:
            return self._obs_batch()
        full_reset = count == self.num_envs
        if full_reset and self.randomize:
            self.scene.reset()
        self.target_t[env_ids] = self.center_t
        self._set_targets()

        if full_reset and self.randomize:
            self.robot.write_joint_position_to_sim_index(position=self.targets)
            self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(self.targets))
            base_pos = torch.tensor(cube_start(self.cfg.cube_edge), dtype=torch.float32, device=self.device)
            pose = torch.zeros((self.num_envs, 7), dtype=torch.float32, device=self.device)
            pose[:, :3] = self.scene.env_origins + base_pos
            noise = torch.empty((self.num_envs, 2), dtype=torch.float32, device=self.device).uniform_(
                -0.002, 0.002,
            )
            pose[:, :2] += noise
            pose[:, 6] = 1.0
            self.cube.write_root_link_pose_to_sim_index(root_pose=pose)
            self.cube.write_root_com_velocity_to_sim_index(
                root_velocity=torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device),
            )
            self._advance(round(0.30 / self.dt))
            pos, quat = self._cube_pose_batch()
            if not bool((pos[:, 2] > self.cfg.drop_height).all() and self._hand_contact_batch(pos).all()):
                raise RuntimeError(f"Cube reset failed to settle in hand at {pos[0].tolist()}")
            self.start_pos_t[:] = pos
            self.goal_t[:] = _yaw_goal_torch(quat, self._yaw_rad)
            self.error_t[:] = _angle_error_torch(quat, self.goal_t)
            self.steps_buf.zero_()
            self.held_buf.zero_()
            return self._obs_batch()

        joint_pos = self._settled_joint_pos.expand(count, -1)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(
            velocity=torch.zeros((count, self._num_all_joints), dtype=torch.float32, device=self.device),
            env_ids=env_ids,
        )
        cube_pos = self.scene.env_origins[env_ids] + self._settled_cube_rel_pos
        if self.randomize:
            cube_pos[:, :2] += torch.empty((count, 2), dtype=torch.float32, device=self.device).uniform_(
                -0.002, 0.002,
            )
            cube_pos[:, 2] += 0.0005
        cube_pose = torch.cat((cube_pos, self._settled_cube_quat_xyzw.expand(count, -1)), dim=-1)
        self.cube.write_root_link_pose_to_sim_index(root_pose=cube_pose, env_ids=env_ids)
        self.cube.write_root_com_velocity_to_sim_index(
            root_velocity=torch.zeros((count, 6), dtype=torch.float32, device=self.device),
            env_ids=env_ids,
        )
        rel_pos = cube_pos - self.scene.env_origins[env_ids] - self.palm_origin_t
        quat_wxyz = self._settled_cube_quat_xyzw[[3, 0, 1, 2]].expand(count, -1)
        goal = _yaw_goal_torch(quat_wxyz, self._yaw_rad)
        self.start_pos_t[env_ids] = rel_pos
        self.goal_t[env_ids] = goal
        self.error_t[env_ids] = _angle_error_torch(quat_wxyz, goal)
        self.steps_buf[env_ids] = 0
        self.held_buf[env_ids] = 0
        if full_reset:
            self._advance(2)
        return self._obs_batch()

    def step_batch(self, actions):
        cfg = self.cfg
        prev_target = self.target_t.clone()
        self.target_t = _position_target_torch(
            actions, prev_target, self.low_t, self.high_t, self.center_t,
            cfg.action_scale_rad, cfg.ema_alpha, cfg.max_step,
        )
        self._advance(self.frame_skip)
        self.steps_buf += 1

        pos, quat = self._cube_pose_batch()
        error = _angle_error_torch(quat, self.goal_t)
        travel = torch.linalg.vector_norm(pos - self.start_pos_t, dim=-1)
        dropped = (pos[:, 2] < cfg.drop_height) | (travel > cfg.max_cube_travel)
        contact = self._hand_contact_batch(pos)
        within = (error <= self._tol_rad) & contact & (~dropped)
        self.held_buf = torch.where(within, self.held_buf + 1, torch.zeros_like(self.held_buf))
        success = self.held_buf >= self.hold_target
        truncated = self.steps_buf >= self.max_episode_steps
        terminated = success | dropped
        done = terminated | truncated

        target_delta_norm = torch.linalg.vector_norm(self.target_t - prev_target, dim=-1)
        reward = mdp.compute_reward(
            self.error_t, error, travel, target_delta_norm,
            success.to(torch.float32), dropped.to(torch.float32), exp_fn=torch.exp,
        )
        self.error_t = error

        bootstrap_obs = self._obs_batch()
        info = {
            "success": success,
            "dropped": dropped,
            "angle_error_deg": torch.rad2deg(error),
        }
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            next_obs = self.reset_envs(done_ids)
        else:
            next_obs = bootstrap_obs
        return next_obs, bootstrap_obs, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            torch.manual_seed(seed)
        obs = self.reset_envs()
        self.steps = 0
        self.target = self.target_t[0].cpu().numpy()
        return obs[0].cpu().numpy(), {"angle_error_deg": float(np.rad2deg(self.error_t[0].item()))}

    def step(self, action):
        action_np = np.asarray(action, dtype=np.float32)
        if action_np.shape != (mdp.ACTION_SIZE,) or not np.all(np.isfinite(action_np)):
            raise ValueError(f"Expected {mdp.ACTION_SIZE} finite action values")
        prev_steps = int(self.steps_buf[0].item())
        action_t = torch.from_numpy(action_np).to(self.device).unsqueeze(0)
        _, bootstrap_obs, reward, terminated, truncated, info = self.step_batch(action_t)
        self.steps = prev_steps + 1
        self.target = self.target_t[0].cpu().numpy()
        return (
            bootstrap_obs[0].cpu().numpy(),
            float(reward[0].item()),
            bool(terminated[0].item()),
            bool(truncated[0].item()),
            {
                "success": bool(info["success"][0].item()),
                "dropped": bool(info["dropped"][0].item()),
                "angle_error_deg": float(info["angle_error_deg"][0].item()),
            },
        )

    def _advance(self, steps):
        self._set_targets()
        for index in range(steps):
            self.scene.write_data_to_sim()
            self.sim.step(render=self.render and index == steps - 1)
            self.scene.update(self.dt)
