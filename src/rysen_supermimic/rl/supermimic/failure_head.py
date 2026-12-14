"""Dreamer-style failure probability predictor for imagined rollouts."""

from __future__ import annotations

import torch
from torch import nn

from .actor import RunningNorm, make_mlp


class FailureHead(nn.Module):
    def __init__(self, state_dim: int, context_dim: int, hidden: tuple[int, ...] = (256, 128)) -> None:
        super().__init__()
        dim = state_dim + context_dim
        self.norm = RunningNorm(dim)
        self.net = make_mlp(dim, hidden, 1, act=nn.ELU)
        with torch.no_grad():
            self.net[-1].bias.fill_(-3.0)

    def features(self, x1: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return torch.cat((x1, context), dim=-1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(feat)).squeeze(-1)
