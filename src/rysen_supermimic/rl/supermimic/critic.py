"""Critic network for SuperMimic and PPO."""

from __future__ import annotations

import torch
from torch import nn

from .actor import EmpiricalNorm, RunningNorm, make_mlp


class Critic(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden: tuple[int, ...] = (512, 512, 256, 128),
        *,
        amp: bool = True,
        empirical_norm: bool = False,
        layer_norm: bool = False,
        clip_obs: float | None = None,
    ) -> None:
        super().__init__()
        self.amp = amp
        self.clip_obs = clip_obs
        self.norm = EmpiricalNorm(input_dim) if empirical_norm else RunningNorm(input_dim)
        self.net = make_mlp(input_dim, hidden, 1, act=nn.ELU, layer_norm=layer_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.norm(x)
        if self.clip_obs is not None:
            features = features.clamp(-self.clip_obs, self.clip_obs)
        if isinstance(self.norm, EmpiricalNorm):
            return self.net(features).squeeze(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda):
            return self.net(features).float().squeeze(-1)
