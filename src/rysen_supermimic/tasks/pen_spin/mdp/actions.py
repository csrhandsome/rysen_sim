"""Reference-plus-EMA residual 16-DoF action term for Rysen APEX Pen Spin."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg

from ....assets.hand import APEX_ACTIVE_LOWER, APEX_ACTIVE_UPPER
from ..curriculum import get_curriculum_value


class ApexResidualEMAAction(BaseAction):
    """Applies 16-DoF EMA-smoothed residuals around the reference control target."""

    cfg: ApexResidualEMAActionCfg

    def __init__(self, cfg: ApexResidualEMAActionCfg, env) -> None:
        super().__init__(cfg, env)
        motion = env.command_manager.get_term(cfg.command_name)
        if tuple(self._target_names) != tuple(motion.cfg.joint_names):
            raise ValueError(f"Actuated joints {self._target_names} != reference {motion.cfg.joint_names}")
        self._lower = torch.as_tensor(APEX_ACTIVE_LOWER, dtype=torch.float32, device=self.device)
        self._upper = torch.as_tensor(APEX_ACTIVE_UPPER, dtype=torch.float32, device=self.device)
        self._targets = torch.zeros_like(self._raw_actions)
        self._targets_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._mask_enabled = float(cfg.mask_prob) > 0.0
        self._mask_num_dofs = min(int(cfg.mask_num_dofs), self.action_dim)
        self._mask_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._mask_remaining = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._mask_dofs = torch.zeros_like(self._raw_actions, dtype=torch.bool)

    @property
    def processed_action(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        residual = (self._raw_actions.clamp(-1.0, 1.0) * self._scale)
        if self.cfg.residual_clip is not None:
            residual = residual.clamp(*self.cfg.residual_clip)
        self._processed_actions[:] = self.cfg.alpha * residual + (1.0 - self.cfg.alpha) * self._processed_actions
        self._update_action_mask()

        motion = self._env.command_manager.get_term(self.cfg.command_name)
        encoder_bias = (
            self._entity.data.encoder_bias[:, self._target_ids]
            if hasattr(self._entity.data, "encoder_bias")
            else 0.0
        )
        target = (motion.joint_pos + self._processed_actions - encoder_bias).clamp(self._lower, self._upper)
        if self._mask_enabled:
            frozen = (self._mask_active & self._targets_valid).unsqueeze(-1) & self._mask_dofs
            target = torch.where(frozen, self._targets, target)
        self._targets[:] = target
        self._targets_valid[:] = True

    def _update_action_mask(self) -> None:
        if not self._mask_enabled:
            return
        active_at_start = self._mask_active.clone()
        self._mask_remaining[active_at_start] -= 1
        expired = active_at_start & (self._mask_remaining <= 0)
        self._mask_active[expired] = False
        self._mask_dofs[expired] = False
        term = self.cfg.mask_curriculum_term
        scale = get_curriculum_value(self._env, term, 0.0) if term else 1.0
        fire = (~active_at_start) & (torch.rand(self.num_envs, device=self.device) < float(self.cfg.mask_prob) * scale)
        ids = fire.nonzero(as_tuple=True)[0]
        if len(ids):
            chosen = torch.rand(len(ids), self.action_dim, device=self.device).topk(self._mask_num_dofs, dim=1).indices
            self._mask_dofs[ids] = False
            self._mask_dofs[ids.unsqueeze(1), chosen] = True
            dmin = int(self.cfg.mask_duration_min)
            dmax = max(int(round(dmin + (int(self.cfg.mask_duration_max) - dmin) * scale)), dmin)
            self._mask_remaining[ids] = torch.randint(dmin, dmax + 1, (len(ids),), device=self.device)
            self._mask_active[ids] = True

    def apply_actions(self) -> None:
        self._entity.set_joint_position_target(self._targets, joint_ids=self._target_ids)

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        for buf in (
            self._raw_actions,
            self._processed_actions,
            self._targets,
            self._targets_valid,
            self._mask_active,
            self._mask_remaining,
            self._mask_dofs,
        ):
            buf[idx] = 0


@dataclass(kw_only=True)
class ApexResidualEMAActionCfg(BaseActionCfg):
    command_name: str = "motion"
    scale: float | dict[str, float] = 0.45
    residual_clip: tuple[float, float] | None = (-0.6, 0.6)
    alpha: float = 0.5
    mask_prob: float = 0.0
    mask_num_dofs: int = 2
    mask_duration_min: int = 1
    mask_duration_max: int = 4
    mask_curriculum_term: str | None = None

    def build(self, env) -> ApexResidualEMAAction:
        return ApexResidualEMAAction(self, env)
