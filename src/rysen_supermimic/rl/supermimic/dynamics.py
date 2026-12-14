"""Task-agnostic World Model predicting delta physical state and contact logits."""

from __future__ import annotations

import torch
from torch import nn

from .actor import RunningNorm, make_mlp
from .task_adapter import TaskAdapter


class WorldModel(nn.Module):
    """Learns ``x_{t+1}, contact_logits = f_theta(x_t, u_t, xi, disturbance)``."""

    def __init__(
        self,
        adapter: TaskAdapter,
        *,
        hidden: tuple[int, ...] = (512, 512, 512),
        amp: bool = True,
    ) -> None:
        super().__init__()
        self.adapter = adapter
        self.delta_dim = adapter.delta_dim
        self.contact_dim = adapter.contact_dim
        self.action_dim = adapter.action_dim
        self.amp = amp

        inp_dim = adapter.dynamics_dim + adapter.action_dim
        self.norm = RunningNorm(inp_dim)
        self.net = make_mlp(
            inp_dim,
            hidden,
            self.delta_dim + self.contact_dim,
            act=nn.SiLU,
            layer_norm=True,
        )
        self.delta_norm = RunningNorm(self.delta_dim, eps=1e-4)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[self.delta_dim :] = -3.0
        self.register_buffer("error_floor", adapter.delta_error_floor().clone())

    def inputs(self, dynamics: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return torch.cat((dynamics, u), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        dynamics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.norm(self.inputs(dynamics, u))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda):
            y = self.net(features)
        y = y.float()
        raw_delta, contact_logits = y.split((self.delta_dim, self.contact_dim), dim=-1)
        raw_delta = raw_delta.clamp(-10.0, 10.0)
        delta = raw_delta * self.delta_norm.std() + self.delta_norm.mean
        return self.adapter.integrate(x, delta), contact_logits
