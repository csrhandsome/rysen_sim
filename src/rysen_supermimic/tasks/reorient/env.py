"""Fixed-wrist reorientation with a marked cube and a single yaw target."""

from pathlib import Path

import mujoco as mj
import numpy as np

from ...assets.apex import actuator_ids, build_scene
from ...assets.hand import PALM_ORIGIN
from .config import ReorientConfig
from .task import ReorientTask


class ApexReorientEnv(ReorientTask):
    backend = "mujoco"

    def __init__(self, third_party=Path("third_party"), config=ReorientConfig(), *, randomize=False):
        self.randomize = randomize
        self.model = build_scene(Path(third_party), config.cube_edge, config.cube_mass)
        self.data = mj.MjData(self.model)
        self.drives = actuator_ids(self.model)
        joints = self.model.actuator_trnid[self.drives, 0]
        self.qadr = self.model.jnt_qposadr[joints]
        self.vadr = self.model.jnt_dofadr[joints]
        limits = self.model.actuator_ctrlrange[self.drives].copy()
        cube_joint = self.model.joint("object_cube_freejoint")
        self.cube_q = slice(cube_joint.qposadr.item(), cube_joint.qposadr.item() + 7)
        self.cube_geom = self.model.geom("object_cube").id
        self.cube_body = self.model.body("object_cube").id
        self.nominal_friction = self.model.geom_friction[self.cube_geom].copy()
        self.nominal_inertia = self.model.body_inertia[self.cube_body].copy()
        super().__init__(config, limits, self.model.opt.timestep)

    def _cube_pose(self):
        pose = self.data.qpos[self.cube_q]
        return pose[:3] - PALM_ORIGIN, pose[3:]

    def _joint_state(self):
        return self.data.qpos[self.qadr], self.data.qvel[self.vadr]

    def _hand_contact(self):
        return any(
            self.cube_geom in contact.geom
            and all(self.model.geom_bodyid[geom] > 0 for geom in contact.geom)
            for contact in self.data.contact
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mj.mj_resetData(self.model, self.data)
        if self.randomize:
            mass_scale, friction_scale = self.np_random.uniform(0.85, 1.15, size=2)
            self.model.body_mass[self.cube_body] = self.cfg.cube_mass * mass_scale
            self.model.body_inertia[self.cube_body] = self.nominal_inertia * mass_scale
            self.model.geom_friction[self.cube_geom] = self.nominal_friction * friction_scale
            mj.mj_setConst(self.model, self.data)
            mj.mj_resetData(self.model, self.data)
        # Keep each passive joint at the same offset as its driver at initialization.
        self.data.qpos[self.qadr] = self.center
        for equality in range(self.model.neq):
            if self.model.eq_type[equality] != mj.mjtEq.mjEQ_JOINT:
                continue
            follower, driver = self.model.eq_obj1id[equality], self.model.eq_obj2id[equality]
            if driver < 0:
                continue
            qa, qb = self.model.jnt_qposadr[[follower, driver]]
            delta = self.data.qpos[qb] - self.model.qpos0[qb]
            self.data.qpos[qa] = self.model.qpos0[qa] + np.polynomial.polynomial.polyval(
                delta, self.model.eq_data[equality, :5],
            )
        self.target = self.center.copy()
        if self.randomize:
            self.data.qpos[self.cube_q][:2] += self.np_random.uniform(-0.002, 0.002, size=2)
        mj.mj_forward(self.model, self.data)
        self._advance(100)

        return self._start_episode()

    def _advance(self, steps):
        self.data.ctrl[self.drives] = self.target
        mj.mj_step(self.model, self.data, nstep=steps)
        mj.mj_forward(self.model, self.data)
