"""mjlab Scene + MuJoCo-Warp Simulation builder for Rysen APEX physical execution."""

from __future__ import annotations

import mujoco

from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

from ..registry.object_registry import build_object_mjspec
from ..robot.apex_model import add_se3_wrist_weld, build_apex_entity_cfg
from ..robot.tactile_force import build_tactile_sensor_cfgs
from ..schemas import ObjectRecord


def build_table_entity_cfg(*, table_z: float = 0.0) -> EntityCfg:
    """Build a static tabletop collision box whose top surface sits at z = table_z."""

    def _make_table() -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        spec.modelname = "tabletop"
        body = spec.worldbody.add_body(name="table_link", pos=[0.0, 0.0, table_z - 0.05])
        body.add_geom(
            name="table_top",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.8, 0.8, 0.05],
            condim=3,
            friction=[1.0, 0.01, 0.001],
            rgba=[0.82, 0.80, 0.76, 1.0],
        )
        return spec

    return EntityCfg(spec_fn=_make_table)


def build_execution_scene_and_sim(
    obj: ObjectRecord,
    *,
    num_envs: int,
    device: str = "cuda:0",
    table_z: float = 0.0,
    physics_dt: float = 0.002,
    include_619: bool = True,
    nconmax: int = 4096,
    njmax: int = 16384,
) -> tuple[Scene, Simulation]:
    """Instantiate an mjlab Scene + MuJoCo-Warp Simulation for one DGN_5k object across num_envs."""
    entities = {
        "table": build_table_entity_cfg(table_z=table_z),
        "object": EntityCfg(spec_fn=lambda: build_object_mjspec(obj, static=False)),
        "robot": build_apex_entity_cfg(with_tactile=include_619),
    }
    sensors = build_tactile_sensor_cfgs(
        robot_entity="robot",
        object_entity="object",
        include_619=include_619,
    )
    scene_cfg = SceneCfg(
        num_envs=num_envs,
        env_spacing=2.0,
        entities=entities,
        sensors=sensors,
        spec_fn=lambda sc_spec: add_se3_wrist_weld(
            sc_spec,
            robot_prefix="robot/",
            init_pos=(0.0, 0.0, table_z + 0.35),
            init_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            solref=(0.01, 1.0),
        ),
    )
    scene = Scene(scene_cfg, device=device)
    mj_model = scene.compile()

    sim_cfg = SimulationCfg(
        nconmax=nconmax,
        njmax=njmax,
        mujoco=MujocoCfg(
            timestep=physics_dt,
            integrator="implicitfast",
            cone="elliptic",
            impratio=10.0,
            iterations=100,
            ls_iterations=50,
            gravity=(0.0, 0.0, -9.81),
        ),
    )
    sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=mj_model, device=device)
    scene.initialize(sim.mj_model, sim.model, sim.data)
    sim.add_data_listener(scene.invalidate_sensor_caches)
    sim.wp_model.opt.run_rne_postconstraint = True
    sim.wp_model.opt.contact_sensor_maxmatch = 1024
    sim.create_graph()
    return scene, sim
