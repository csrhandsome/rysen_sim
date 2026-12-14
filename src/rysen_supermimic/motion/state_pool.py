"""Reference State Pool and adaptive bin sampling for PenSpin RSI."""

from __future__ import annotations

import math

import torch

from .motion_library import MotionLibrary


class PenSpinStatePool:
    """Manages uniform and adaptive failure-weighted RSI start bins across reference clips."""

    def __init__(
        self,
        library: MotionLibrary,
        *,
        bin_seconds: float = 0.5,
        ema_decay: float = 0.99,
        uniform_mix: float = 0.20,
        update_steps: int = 40,
        kernel_size: int = 1,
        kernel_decay: float = 0.8,
        device: str | torch.device = "cpu",
    ) -> None:
        self.library = library
        self.device = torch.device(device)
        self.ema_decay = ema_decay
        self.uniform_mix = uniform_mix
        self.update_steps = update_steps
        self.steps_since_update = 0

        lengths = library.trajectory_lengths
        bin_size = max(1, round(bin_seconds / library.frame_dt))
        self.bin_size_frames = bin_size
        start_slots = (lengths - 1).clamp_min(1)
        self.traj_bin_counts = torch.div(start_slots + bin_size - 1, bin_size, rounding_mode="floor")
        self.traj_bin_offsets = torch.cat((self.traj_bin_counts.new_zeros(1), self.traj_bin_counts.cumsum(0)[:-1]))

        traj_ids = torch.arange(lengths.numel(), device=self.device, dtype=torch.long)
        self.bin_traj_ids = torch.repeat_interleave(traj_ids, self.traj_bin_counts)
        bin_ids = torch.arange(self.bin_traj_ids.numel(), device=self.device, dtype=torch.long)
        local_bins = bin_ids - self.traj_bin_offsets[self.bin_traj_ids]
        self.bin_starts = local_bins * bin_size
        self.bin_stops = torch.minimum(self.bin_starts + bin_size, start_slots[self.bin_traj_ids])

        kernel_offsets = torch.arange(kernel_size, device=self.device, dtype=torch.long)
        final_bins = self.traj_bin_offsets[self.bin_traj_ids] + self.traj_bin_counts[self.bin_traj_ids] - 1
        self.kernel_indices = torch.minimum(bin_ids[:, None] + kernel_offsets[None, :], final_bins[:, None])
        kernel = kernel_decay ** kernel_offsets.float()
        self.kernel = kernel / kernel.sum()

        self.bin_failure_scores = torch.zeros(self.bin_traj_ids.numel(), dtype=torch.float32, device=self.device)
        self.pending_outcomes = torch.zeros((2, self.bin_traj_ids.numel()), dtype=torch.float32, device=self.device)

    def bin_ids_at(self, traj_ids: torch.Tensor, local_steps: torch.Tensor) -> torch.Tensor:
        lengths = self.library.trajectory_lengths[traj_ids]
        max_start = (lengths - 2).clamp_min(0)
        clamped = local_steps.clamp_min(0).minimum(max_start)
        local_bin = torch.div(clamped, self.bin_size_frames, rounding_mode="floor").minimum(
            self.traj_bin_counts[traj_ids] - 1
        )
        return self.traj_bin_offsets[traj_ids] + local_bin

    def record_outcomes(
        self,
        traj_ids: torch.Tensor,
        start_steps: torch.Tensor,
        end_steps: torch.Tensor,
        failed: torch.Tensor,
    ) -> None:
        if len(traj_ids) == 0:
            return
        first_bins = self.bin_ids_at(traj_ids, start_steps)
        final_bins = self.bin_ids_at(traj_ids, end_steps)
        num_bins = self.bin_failure_scores.numel()
        entered = torch.bincount(first_bins, minlength=num_bins + 1)
        entered -= torch.bincount(final_bins + 1, minlength=num_bins + 1)
        counts = entered.cumsum(0)[:num_bins].float()
        failures = torch.bincount(final_bins, weights=failed.float(), minlength=num_bins)
        self.pending_outcomes[0] += counts
        self.pending_outcomes[1] += failures

    def step_update(self) -> None:
        self.steps_since_update += 1
        if self.steps_since_update < self.update_steps:
            return
        self.steps_since_update = 0
        counts, failures = self.pending_outcomes
        updated = counts > 0
        if updated.any():
            rates = failures[updated] / counts[updated]
            decay = self.ema_decay ** counts[updated]
            self.bin_failure_scores[updated] = decay * self.bin_failure_scores[updated] + (1.0 - decay) * rates
        self.pending_outcomes.zero_()

    def probabilities(self) -> torch.Tensor:
        scores = (self.bin_failure_scores[self.kernel_indices] * self.kernel).sum(dim=-1)
        uniform = torch.full_like(scores, 1.0 / scores.numel())
        s_sum = scores.sum()
        prop = torch.where(s_sum > 0.0, scores / s_sum.clamp_min(1e-8), uniform)
        return self.uniform_mix * uniform + (1.0 - self.uniform_mix) * prop

    def sample(self, count: int, *, mode: str = "adaptive") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample ``(traj_ids, local_steps, sample_probs)`` for ``count`` environments."""
        if mode == "adaptive":
            probs = self.probabilities()
            bins = torch.multinomial(probs, count, replacement=True)
            traj_ids = self.bin_traj_ids[bins]
            starts = self.bin_starts[bins]
            widths = self.bin_stops[bins] - starts
            offsets = (torch.rand(count, device=self.device) * widths.float()).long()
            return traj_ids, starts + offsets, probs[bins]
        num_traj = self.library.num_trajectories
        traj_ids = torch.randint(num_traj, (count,), device=self.device)
        steps = torch.zeros(count, dtype=torch.long, device=self.device)
        probs = torch.full((count,), 1.0 / max(num_traj, 1), device=self.device)
        return traj_ids, steps, probs
