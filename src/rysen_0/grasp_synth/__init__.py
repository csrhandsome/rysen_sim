"""Dexonomy-inspired grasp synthesis and physical playback filtering for Rysen APEX."""

from __future__ import annotations

from pathlib import Path
import sys
import types

import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[3]
DEXONOMY_ROOT = REPO_ROOT / "third_party" / "Dexonomy"


def ensure_dexonomy_on_path() -> None:
    """Expose third_party/Dexonomy utilities and Warp >= 1.12 torch shim."""
    if not hasattr(wp, "torch"):
        wp_torch = types.ModuleType("warp.torch")
        wp_torch.device_from_torch = wp.device_from_torch
        wp_torch.from_torch = wp.from_torch
        wp_torch.stream_from_torch = wp.stream_from_torch
        wp.torch = wp_torch
    path_str = str(DEXONOMY_ROOT)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
