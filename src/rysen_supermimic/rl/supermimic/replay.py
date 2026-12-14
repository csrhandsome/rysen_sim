"""Circular GPU replay buffer with train/holdout split and failure-weighted window sampling."""

from __future__ import annotations

import torch


class ReplayBuffer:
    def __init__(self, capacity: int, num_envs: int, device: str | torch.device, holdout_fraction: float = 0.1) -> None:
        self.capacity = capacity
        self.num_envs = num_envs
        self.device = torch.device(device)
        holdout = int(round(num_envs * holdout_fraction)) if holdout_fraction > 0 else 0
        self.train_end = max(1, num_envs - holdout)
        self.ptr = 0
        self.size = 0
        self.data: dict[str, torch.Tensor] = {}

    def add(self, step: dict[str, torch.Tensor]) -> None:
        if not self.data:
            for key, value in step.items():
                self.data[key] = torch.empty(
                    (self.capacity, self.num_envs, *value.shape[1:]),
                    dtype=value.dtype,
                    device=self.device,
                )
        for key, value in step.items():
            clean = torch.nan_to_num(value) if value.is_floating_point() else value
            self.data[key][self.ptr].copy_(clean)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _window(self, starts: torch.Tensor, envs: torch.Tensor, window: int) -> dict[str, torch.Tensor]:
        offsets = torch.arange(window, device=self.device)
        rows = (starts[:, None] + offsets[None, :]) % self.capacity
        env_idx = envs[:, None].expand(-1, window)
        out = {key: value[rows, env_idx] for key, value in self.data.items()}
        invalid = ~out["valid"]
        done = out["done"]
        if window > 1:
            ended = torch.cat((torch.zeros_like(done[:, :1]), done[:, :-1].cumsum(1) > 0), dim=1)
        else:
            ended = torch.zeros_like(done)
        corrupted = invalid | ended
        first_bad = corrupted.float().cumsum(1) > 0
        out["mask"] = (~first_bad).float()
        out["env"] = envs
        return out

    def sample(
        self,
        batch_size: int,
        window: int,
        holdout: bool = False,
        *,
        failure_frac: float = 0.0,
        failure_horizon: int = 16,
    ) -> dict[str, torch.Tensor]:
        if self.size < window:
            raise RuntimeError(f"Replay buffer has {self.size} steps < window {window}")
        count = self.size - window + 1
        start_base = (self.ptr - self.size) % self.capacity
        env_lo = self.train_end if holdout else 0
        env_hi = self.num_envs if holdout else self.train_end
        n_env = max(1, env_hi - env_lo)
        total = count * n_env

        ids = torch.randint(0, total, (batch_size,), device=self.device)
        importance = torch.ones(batch_size, device=self.device)

        if failure_frac > 0.0 and not holdout:
            chronological = (start_base + torch.arange(self.size, device=self.device)) % self.capacity
            term = (
                self.data["terminated"][chronological, env_lo:env_hi]
                & self.data["valid"][chronological, env_lo:env_hi]
            ).int()
            cumulative = torch.nn.functional.pad(term.cumsum(0), (0, 0, 1, 0))
            starts_grid = torch.arange(count, device=self.device)
            ends_grid = (starts_grid + max(1, failure_horizon)).clamp(max=self.size)
            failure = ((cumulative[ends_grid] - cumulative[starts_grid]) > 0).flatten()
            pool = failure.nonzero(as_tuple=True)[0]
            n_failure = int(pool.numel())
            n_draw = int(round(batch_size * failure_frac))
            if n_draw > 0 and n_failure > 0:
                ids[:n_draw] = pool[torch.randint(n_failure, (n_draw,), device=self.device)]
                ids = ids[torch.randperm(batch_size, device=self.device)]
                q = float(n_draw) / float(batch_size)
                selected_prob = (1.0 - q) / float(total) + q * failure[ids].float() / float(n_failure)
                importance = (1.0 / (float(total) * selected_prob.clamp_min(1e-12))).clamp(0.1, 10.0)

        t = ids // n_env
        envs = ids % n_env + env_lo
        starts = (start_base + t) % self.capacity
        out = self._window(starts, envs, window)
        out["importance"] = importance[:, None].expand(-1, window)
        return out
