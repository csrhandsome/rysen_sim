"""Actor and normalization networks for SuperMimic and PPO."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal


def make_mlp(in_dim: int, hidden: list[int] | tuple[int, ...], out_dim: int, *, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for h in hidden:
        layers.append(nn.Linear(dim, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        dim = h
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Differentiable running mean/std normalizer (Welford-style batch update)."""

    def __init__(self, dim: int, eps: float = 1e-4) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(0.0))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x = x.reshape(-1, self.mean.shape[0]).float()
        batch_count = float(x.shape[0])
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / total.clamp_min(1.0))
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / total.clamp_min(1.0))
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / total.clamp_min(1.0))
        self.count.copy_(total)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std()


class EmpiricalNorm(RunningNorm):
    """Alias matching rsl-rl/Dex-Supermimic checkpoint naming."""


class DeterministicActor(nn.Module):
    """Tanh-bounded deterministic actor for SuperMimic BPTT imagination."""

    def __init__(self, obs_dim: int, action_dim: int = 16, hidden: tuple[int, ...] = (512, 256, 128)) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.norm = EmpiricalNorm(obs_dim)
        self.net = make_mlp(obs_dim, hidden, action_dim, act=nn.ELU)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(self.norm(obs)))


class GaussianPPOActor(nn.Module):
    """State-dependent diagonal Gaussian actor for on-policy PPO."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 16,
        hidden: tuple[int, ...] = (512, 256, 128),
        init_std: float = 0.4,
        std_range: tuple[float, float] = (0.05, 1.5),
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.init_std = init_std
        self.std_range = std_range
        self.norm = EmpiricalNorm(obs_dim)
        self.net = make_mlp(obs_dim, hidden, 2 * action_dim, act=nn.ELU)
        with torch.no_grad():
            self.net[-1].weight[action_dim:].zero_()
            self.net[-1].bias[action_dim:] = init_std

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean, std = self.net(self.norm(obs)).unflatten(-1, (2, self.action_dim)).unbind(-2)
        return Normal(mean, std.clamp(*self.std_range))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.distribution(obs).sample()

    @torch.no_grad()
    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.distribution(obs).mean
