"""Shared domain randomization helpers for Rysen APEX manipulation tasks."""

from __future__ import annotations

import torch
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg


@requires_model_fields("geom_solref", "geom_solimp")
def randomize_contact_params(
    env,
    env_ids,
    robot_cfg: SceneEntityCfg,
    solref_timeconst_range: tuple[float, float] = (1.0, 1.8),
    solref_dampratio_range: tuple[float, float] = (0.8, 1.2),
    solimp_width_range: tuple[float, float] = (1.0, 1.8),
    solimp_dmin_range: tuple[float, float] = (0.6, 1.0),
) -> None:
    """Scale contact solver solref/solimp parameters on selected robot geoms."""
    env_ids = resolve_env_ids(env, env_ids).long()
    robot = env.scene[robot_cfg.name]
    gids = robot.indexing.geom_ids[robot_cfg.geom_ids].long()
    if len(gids) == 0:
        return
    model = env.sim.model
    def_solref = env.sim.get_default_field("geom_solref")[gids].to(env.device)
    def_solimp = env.sim.get_default_field("geom_solimp")[gids].to(env.device)

    n = len(env_ids)
    tc = torch.empty((n, 1), device=env.device).uniform_(*solref_timeconst_range)
    dr = torch.empty((n, 1), device=env.device).uniform_(*solref_dampratio_range)
    w = torch.empty((n, 1), device=env.device).uniform_(*solimp_width_range)
    dm = torch.empty((n, 1), device=env.device).uniform_(*solimp_dmin_range)

    env_grid, geom_grid = torch.meshgrid(env_ids, gids, indexing="ij")
    model.geom_solref[env_grid, geom_grid, 0] = def_solref[:, 0].unsqueeze(0) * tc
    model.geom_solref[env_grid, geom_grid, 1] = def_solref[:, 1].unsqueeze(0) * dr
    model.geom_solimp[env_grid, geom_grid, 0] = (def_solimp[:, 0].unsqueeze(0) * dm).clamp(0.05, 0.99)
    model.geom_solimp[env_grid, geom_grid, 2] = def_solimp[:, 2].unsqueeze(0) * w
