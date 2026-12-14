"""Unified metrics tracking and SwanLab/TensorBoard logging helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class ExperimentLogger:
    """Lightweight unified logger supporting SwanLab, TensorBoard, or console-only."""

    def __init__(
        self,
        backend: str,
        *,
        log_dir: Path,
        project: str = "rysen-supermimic",
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.backend = backend
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._tb = None
        self._swanlab = None
        if backend == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(str(self.log_dir))
        elif backend == "swanlab":
            import swanlab
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(str(self.log_dir))
            mode = os.environ.get("SWANLAB_MODE", "online").strip().lower()
            self._swanlab = swanlab.init(
                project=os.environ.get("SWANLAB_PROJECT_NAME", project),
                name=run_name or self.log_dir.name,
                mode=mode,
                log_dir=str(self.log_dir / "swanlog"),
                config=config or {},
                reinit=True,
            )
        elif backend != "none":
            raise ValueError(f"Unsupported logger backend: {backend!r}")

    def log(self, metrics: dict[str, float], step: int) -> None:
        if not metrics:
            return
        clean = {k: float(v) for k, v in metrics.items()}
        if self._tb is not None:
            for k, v in clean.items():
                self._tb.add_scalar(k, v, step)
        if self._swanlab is not None:
            import swanlab

            swanlab.log(clean, step=step)

    def log_video(self, tag: str, video_path: Path, step: int) -> None:
        if self._swanlab is not None and Path(video_path).is_file():
            import swanlab

            try:
                swanlab.log({tag: swanlab.Video(str(video_path))}, step=step)
            except Exception:
                pass

    def close(self) -> None:
        if self._tb is not None:
            self._tb.flush()
            self._tb.close()
            self._tb = None
        if self._swanlab is not None:
            import swanlab

            try:
                swanlab.finish()
            except Exception:
                pass
            self._swanlab = None
