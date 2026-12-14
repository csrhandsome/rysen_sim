"""Download, organize, and load Wuji source clips and Rysen retargeted motion libraries."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import torch

from .reference import PenSpinReference

WUJI_ASSETS_URL = (
    "https://github.com/wuji-technology/wuji-mjlab/releases/download/"
    "v2026.10.22/wuji-mjlab-v2026.10.22-assets.zip"
)
DEFAULT_WUJI_CLIPS_DIR = Path("data/motion/wuji_pen_spin/clips")
DEFAULT_RYSEN_MOTION_DIR = Path("data/motion/apex_pen_spin")
DEFAULT_RECIPES_DIR = Path("third_party/Dex-Supermimic/src/dex_supermimic/tasks/pen_spin/data/recipe")


def download_wuji_pen_spin_clips(destination: Path | str = DEFAULT_WUJI_CLIPS_DIR) -> Path:
    """Download and verify the upstream Wuji pen-spin clips into ``destination``."""
    root = Path(destination).expanduser().resolve()
    if root.exists() and any(root.rglob("*.npz")):
        print(f"Wuji clips already present at {root} ({len(list(root.rglob('*.npz')))} files)")
        return root
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "assets.zip"
        print(f"Downloading Wuji pen-spin assets from {WUJI_ASSETS_URL}...", flush=True)
        urlretrieve(WUJI_ASSETS_URL, archive)
        with ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                marker = "/pen_spin/data/rawdata/clips/"
                if marker not in entry.filename or entry.is_dir():
                    continue
                rel = Path(entry.filename.split(marker, 1)[1])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unsafe archive path: {entry.filename}")
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(bundle.read(entry))
    count = len(list(root.rglob("*.npz")))
    if count == 0:
        raise RuntimeError("Downloaded archive contained no pen_spin clips")
    print(f"Installed {count} Wuji clips at {root}")
    return root


def discover_wuji_clips(
    clips_root: Path | str = DEFAULT_WUJI_CLIPS_DIR,
    *,
    recipe_path: Path | str | None = None,
) -> list[tuple[str, str, Path]]:
    """Return list of ``(group_id, clip_id, npz_path)`` from Wuji clip catalog."""
    root = Path(clips_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Wuji clips root not found: {root}")
    groups_filter = None
    clips_filter = None
    exclude_filter = None
    if recipe_path is not None:
        recipe = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
        groups_filter = set(recipe["groups"]) if "groups" in recipe else None
        clips_filter = set(recipe["clips"]) if "clips" in recipe else None
        exclude_filter = set(recipe["exclude_clips"]) if "exclude_clips" in recipe else None

    out: list[tuple[str, str, Path]] = []
    for group_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        gid = group_dir.name
        if groups_filter is not None and gid not in groups_filter:
            continue
        for npz in sorted(group_dir.glob("*.npz")):
            cid = f"{gid}/{npz.stem}"
            if clips_filter is not None and cid not in clips_filter:
                continue
            if exclude_filter is not None and cid in exclude_filter:
                continue
            out.append((gid, cid, npz))
    if not out:
        raise ValueError(f"No clips found in {root} (recipe={recipe_path})")
    return out


@dataclass
class MotionLibrary:
    """Concatenated GPU tensor library of retargeted Rysen PenSpinReference clips."""

    frame_dt: float
    trajectory_starts: torch.Tensor   # [M]
    trajectory_ends: torch.Tensor     # [M]
    clip_ids: tuple[str, ...]
    phase: torch.Tensor               # [N]
    hand_qpos: torch.Tensor           # [N, 21]
    hand_qvel: torch.Tensor           # [N, 21]
    hand_ctrl: torch.Tensor           # [N, 16]
    pen_pos: torch.Tensor             # [N, 3]
    pen_quat: torch.Tensor            # [N, 4]
    pen_linvel: torch.Tensor          # [N, 3]
    pen_angvel: torch.Tensor          # [N, 3]
    fingertip_pos: torch.Tensor       # [N, 5, 3]
    contact_mask: torch.Tensor        # [N, 5]
    link_pos: torch.Tensor            # [N, L, 3]

    @property
    def num_trajectories(self) -> int:
        return int(self.trajectory_ends.numel())

    @property
    def trajectory_lengths(self) -> torch.Tensor:
        return self.trajectory_ends - self.trajectory_starts

    @classmethod
    def from_directory(
        cls,
        motion_dir: Path | str = DEFAULT_RYSEN_MOTION_DIR,
        *,
        recipe_path: Path | str | None = None,
        device: str | torch.device = "cpu",
    ) -> MotionLibrary:
        root = Path(motion_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Rysen motion directory not found: {root}")

        groups_filter = None
        clips_filter = None
        exclude_filter = None
        if recipe_path is not None:
            recipe = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
            groups_filter = set(recipe["groups"]) if "groups" in recipe else None
            clips_filter = set(recipe["clips"]) if "clips" in recipe else None
            exclude_filter = set(recipe["exclude_clips"]) if "exclude_clips" in recipe else None

        refs: list[PenSpinReference] = []
        for path in sorted(root.rglob("*.npz")):
            rel = path.relative_to(root)
            gid = rel.parts[0] if len(rel.parts) > 1 else "default"
            cid = f"{gid}/{path.stem}" if len(rel.parts) > 1 else path.stem
            if groups_filter is not None and gid not in groups_filter:
                continue
            if clips_filter is not None and cid not in clips_filter:
                continue
            if exclude_filter is not None and cid in exclude_filter:
                continue
            refs.append(PenSpinReference.load_npz(path))

        if not refs:
            raise ValueError(f"No Rysen reference .npz clips matched in {root}")

        dev = torch.device(device)
        lengths = torch.tensor([r.time.shape[0] for r in refs], dtype=torch.long, device=dev)
        ends = torch.cumsum(lengths, dim=0)
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))

        def _cat(attr: str) -> torch.Tensor:
            arrays = [getattr(r, attr) for r in refs]
            if any(a is None for a in arrays):
                raise ValueError(f"Missing required field {attr} in reference clips")
            return torch.from_numpy(np.concatenate(arrays, axis=0)).to(device=dev, dtype=torch.float32)

        import numpy as np  # local for _cat

        return cls(
            frame_dt=refs[0].frame_dt,
            trajectory_starts=starts,
            trajectory_ends=ends,
            clip_ids=tuple(r.clip_id for r in refs),
            phase=_cat("phase"),
            hand_qpos=_cat("hand_qpos"),
            hand_qvel=_cat("hand_qvel"),
            hand_ctrl=_cat("hand_ctrl"),
            pen_pos=_cat("pen_pos"),
            pen_quat=_cat("pen_quat"),
            pen_linvel=_cat("pen_linvel"),
            pen_angvel=_cat("pen_angvel"),
            fingertip_pos=_cat("fingertip_pos"),
            contact_mask=_cat("contact_mask"),
            link_pos=_cat("link_pos"),
        )
