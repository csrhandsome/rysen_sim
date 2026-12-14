"""Tactile Encoder ablation architectures (None / MLP / Masked 2D CNN) for Section 7.4."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from ...common.tactile import TactilePadSpec, build_pad_grid_specs
from .actor import EmpiricalNorm, make_mlp

TactileEncoderMode = Literal["none", "mlp", "cnn"]


class NullTactileEncoder(nn.Module):
    """Baseline: ignores all tactile channels (zero embedding)."""

    def __init__(self, embed_dim: int = 0) -> None:
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, tactile_619: torch.Tensor) -> torch.Tensor:
        return tactile_619.new_zeros((tactile_619.shape[0], self.embed_dim))


class MLPTactileEncoder(nn.Module):
    """Exp 1: MLP over flattened 619-point (optionally stacked history) normal forces."""

    def __init__(
        self,
        tactile_dim: int = 619,
        history_len: int = 1,
        embed_dim: int = 64,
        hidden: tuple[int, ...] = (256, 128),
    ) -> None:
        super().__init__()
        self.tactile_dim = tactile_dim
        self.history_len = history_len
        self.embed_dim = embed_dim
        in_dim = tactile_dim * history_len
        self.norm = EmpiricalNorm(in_dim)
        self.net = make_mlp(in_dim, hidden, embed_dim, act=nn.ELU)

    def forward(self, tactile_619: torch.Tensor) -> torch.Tensor:
        flat = tactile_619.reshape(tactile_619.shape[0], -1)
        return self.net(self.norm(flat))


class PadConvBlock(nn.Module):
    """Masked 2D convolutional encoder for one pad grid (or shared across same-shape pads)."""

    def __init__(self, in_channels: int, hidden_channels: int = 24, out_dim: int = 16) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ELU(),
        )
        # Global masked mean + global masked max -> 2 * hidden_channels -> out_dim
        self.proj = nn.Sequential(
            nn.Linear(hidden_channels * 2, out_dim),
            nn.ELU(),
        )

    def forward(self, grid: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # grid: [N, C, H, W], valid_mask: [1, 1, H, W]
        feat = self.conv(grid) * valid_mask
        denom = valid_mask.sum(dim=(-2, -1)).clamp_min(1.0)
        mean_pool = feat.sum(dim=(-2, -1)) / denom
        masked_for_max = feat.masked_fill(valid_mask < 0.5, -1e4)
        max_pool = masked_for_max.amax(dim=(-2, -1))
        return self.proj(torch.cat((mean_pool, max_pool), dim=-1))


class CNNTactileEncoder(nn.Module):
    """Exp 2: Per-pad 2D spatial CNN using remap.json layouts with explicit valid-cell masks.

    Each of the 16 pads is scattered onto its exact ``(H, W)`` spatial grid with an
    explicit binary valid mask channel so padded ``-1`` cells never mix into neighbors.
    Pads with identical geometry (4 fingers x 3 segments) share weights or fuse cleanly.
    """

    def __init__(
        self,
        history_len: int = 1,
        embed_dim: int = 64,
        pad_out_dim: int = 16,
        pad_specs: tuple[TactilePadSpec, ...] | None = None,
    ) -> None:
        super().__init__()
        self.history_len = history_len
        self.embed_dim = embed_dim
        self.specs = build_pad_grid_specs() if pad_specs is None else pad_specs

        # Group pads by (height, width) so identical finger pads share spatial conv kernels,
        # while palm and thumb pads get dedicated kernels for their distinct grids.
        in_channels = history_len + 1  # H force channels + 1 spatial valid-mask channel
        shape_groups: dict[tuple[int, int], list[int]] = {}
        for idx, spec in enumerate(self.specs):
            shape_groups.setdefault((spec.height, spec.width), []).append(idx)

        self.blocks = nn.ModuleDict()
        for idx, spec in enumerate(self.specs):
            key = f"pad_{idx}"
            self.blocks[key] = PadConvBlock(in_channels, hidden_channels=24, out_dim=pad_out_dim)
            # Precompute scatter index map and binary valid mask on device.
            grid = torch.tensor(spec.grid_indices, dtype=torch.long)
            valid = (grid >= 0).float()
            safe_local_idx = grid.clamp_min(0)
            self.register_buffer(f"idx_{idx}", safe_local_idx)
            self.register_buffer(f"mask_{idx}", valid.unsqueeze(0).unsqueeze(0))  # [1, 1, H, W]

        self.fusion = make_mlp(len(self.specs) * pad_out_dim, (128,), embed_dim, act=nn.ELU)

    def forward(self, tactile_619: torch.Tensor) -> torch.Tensor:
        # tactile_619: [B, 619] or [B, H, 619]
        if tactile_619.ndim == 2:
            seq = tactile_619.unsqueeze(1)
        else:
            seq = tactile_619
        b, h_len, _ = seq.shape
        if h_len != self.history_len:
            raise ValueError(f"Expected history_len={self.history_len}, got {h_len}")

        pad_feats = []
        for idx, spec in enumerate(self.specs):
            local_vals = seq[:, :, spec.flat_offset : spec.flat_offset + spec.num_taxels]  # [B, H, N_p]
            idx_map = getattr(self, f"idx_{idx}")  # [H_p, W_p]
            mask = getattr(self, f"mask_{idx}")    # [1, 1, H_p, W_p]
            # Gather into [B, H, H_p, W_p] and zero out invalid (-1) cells.
            gathered = local_vals[:, :, idx_map] * mask
            grid_in = torch.cat((gathered, mask.expand(b, -1, -1, -1)), dim=1)
            pad_feats.append(self.blocks[f"pad_{idx}"](grid_in, mask))
        return self.fusion(torch.cat(pad_feats, dim=-1))


def build_tactile_encoder(
    mode: TactileEncoderMode,
    *,
    history_len: int = 1,
    embed_dim: int = 64,
) -> nn.Module:
    if mode == "none":
        return NullTactileEncoder(embed_dim=0)
    if mode == "mlp":
        return MLPTactileEncoder(tactile_dim=619, history_len=history_len, embed_dim=embed_dim)
    if mode == "cnn":
        return CNNTactileEncoder(history_len=history_len, embed_dim=embed_dim)
    raise ValueError(f"Unknown tactile encoder mode: {mode!r}")


class StudentActor(nn.Module):
    """Distilled Student policy taking non-tactile proprio obs + optional TactileEncoder."""

    def __init__(
        self,
        proprio_dim: int,
        action_dim: int = 16,
        *,
        encoder_mode: TactileEncoderMode = "none",
        tactile_history: int = 1,
        tactile_embed_dim: int = 64,
        hidden: tuple[int, ...] = (512, 256, 128),
    ) -> None:
        super().__init__()
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.encoder_mode = encoder_mode
        self.proprio_norm = EmpiricalNorm(proprio_dim)
        self.tactile_encoder = build_tactile_encoder(
            encoder_mode,
            history_len=tactile_history,
            embed_dim=tactile_embed_dim,
        )
        tactile_out = 0 if encoder_mode == "none" else tactile_embed_dim
        self.policy_head = make_mlp(proprio_dim + tactile_out, hidden, action_dim, act=nn.ELU)
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy_head[-1].bias)

    def forward(self, proprio: torch.Tensor, tactile_619: torch.Tensor | None = None) -> torch.Tensor:
        p = self.proprio_norm(proprio)
        if self.encoder_mode == "none":
            feat = p
        else:
            if tactile_619 is None:
                raise ValueError(f"tactile_619 input is required for encoder_mode={self.encoder_mode!r}")
            t_feat = self.tactile_encoder(tactile_619)
            feat = torch.cat((p, t_feat), dim=-1)
        return torch.tanh(self.policy_head(feat))
