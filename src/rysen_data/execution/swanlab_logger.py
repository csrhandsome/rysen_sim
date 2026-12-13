"""SwanLab logging integration and smoke-test detection for RSL-RL teacher training."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import os
from pathlib import Path
from typing import Any

from rsl_rl.utils.log_writer import LogWriter
from torch.utils.tensorboard import SummaryWriter

try:
    import swanlab  # type: ignore
except ModuleNotFoundError:
    swanlab = None  # type: ignore

DEFAULT_SWANLAB_PROJECT = "rysen-rl-teacher"
SMOKE_MAX_ITERATIONS = 20
SMOKE_MAX_NUM_ENVS = 32


def detect_smoke_test(
    out_dir: Path,
    *,
    num_envs: int,
    max_iterations: int,
    smoke_test: bool | None = None,
) -> tuple[bool, str | None]:
    """Return (is_smoke, reason) for an rl_teacher training run.

    Note: Checks the leaf ``out_dir.name`` for ``"smoke"`` and exact ``"smoke"`` path
    segments rather than arbitrary parent substrings so dataset folders such as
    ``data/runs/m1_smoke/rl_teacher_phys_rsi`` are not misclassified.
    """
    if smoke_test is True:
        return True, "explicit --smoke-test"
    if smoke_test is False:
        return False, None

    leaf_lower = out_dir.name.lower()
    if "smoke" in leaf_lower:
        return True, f"output directory name '{out_dir.name}' contains 'smoke'"
    if any(part.lower() in {"smoke", "smoke_test", "smoke-test"} for part in out_dir.parts):
        return True, "output path contains a 'smoke' directory"
    if max_iterations <= SMOKE_MAX_ITERATIONS:
        return True, f"max_iterations={max_iterations} <= {SMOKE_MAX_ITERATIONS}"
    if num_envs <= SMOKE_MAX_NUM_ENVS:
        return True, f"num_envs={num_envs} <= {SMOKE_MAX_NUM_ENVS}"
    return False, None


def to_json_compatible(value: Any) -> Any:
    """Convert nested config objects into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return to_json_compatible(asdict(value))
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return to_json_compatible(value.to_dict())
    if isinstance(value, dict):
        return {str(k): to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_compatible(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return value.tolist()
        except Exception:
            pass
    return str(value)


class SwanlabLogWriter(SummaryWriter, LogWriter):
    """RSL-RL LogWriter that mirrors TensorBoard scalars and configs to SwanLab."""

    def __init__(
        self,
        log_dir: str,
        project_name: str | None = None,
        run_name: str | None = None,
        mode: str | None = None,
        tags: list[str] | tuple[str, ...] | None = None,
        group: str | None = None,
        description: str | None = None,
        config: dict[str, Any] | None = None,
        auto_finish: bool = True,
    ) -> None:
        if swanlab is None:
            raise ModuleNotFoundError(
                "swanlab package is required for SwanLab logging. "
                "Install it with `uv sync --project env/mjlab --locked`."
            )
        super().__init__(log_dir, flush_secs=10)

        resolved_name = run_name or Path(log_dir).name
        resolved_mode = (mode or os.environ.get("SWANLAB_MODE") or "online").strip().lower()
        resolved_project = (
            project_name
            or os.environ.get("SWANLAB_PROJECT_NAME")
            or os.environ.get("SWANLAB_PROJ_NAME")
            or DEFAULT_SWANLAB_PROJECT
        )
        swanlog_dir = str(Path(log_dir) / "swanlog")
        init_config = to_json_compatible(config or {})
        if isinstance(init_config, dict):
            init_config.setdefault("log_dir", str(log_dir))

        self.project_name = resolved_project
        self.run_name = resolved_name
        self.mode = resolved_mode
        self._auto_finish = auto_finish
        self._pending_step: int | None = None
        self._pending_metrics: dict[str, float] = {}
        self._finished = False

        self._run = swanlab.init(
            project=resolved_project,
            name=resolved_name,
            description=description,
            tags=list(tags) if tags else None,
            group=group,
            mode=resolved_mode,
            log_dir=swanlog_dir,
            config=init_config,
            reinit=True,
        )
        self.run_id: str | None = getattr(self._run, "id", None)

    def _flush_pending(self) -> None:
        if self._pending_metrics and not self._finished:
            swanlab.log(self._pending_metrics, step=self._pending_step)
            self._pending_metrics = {}
            self._pending_step = None

    def add_scalar(
        self,
        tag: str,
        scalar_value: float,
        global_step: int | None = None,
        walltime: float | None = None,
        new_style: bool = False,
    ) -> None:
        val = float(scalar_value.item()) if hasattr(scalar_value, "item") else float(scalar_value)
        super().add_scalar(
            tag,
            val,
            global_step=global_step,
            walltime=walltime,
            new_style=new_style,
        )
        if self._finished:
            return
        if global_step is None:
            self._flush_pending()
            swanlab.log({tag: val})
            return

        step = int(global_step)
        if self._pending_step is not None and step != self._pending_step:
            self._flush_pending()
        self._pending_step = step
        self._pending_metrics[tag] = val

    def log_dict(self, data: dict[str, Any], step: int | None = None) -> None:
        """Flush buffered scalars and log an extra metric dict to SwanLab."""
        if self._finished or not data:
            return
        self._flush_pending()
        swanlab.log(to_json_compatible(data), step=step)

    def store_config(self, env_cfg: dict | object, train_cfg: dict) -> None:
        """Upload environment and training configuration to SwanLab."""
        if self._finished:
            return
        payload = {
            "env_cfg": to_json_compatible(env_cfg),
            "train_cfg": to_json_compatible(train_cfg),
        }
        self._run.config.update(payload)

    def save_model(self, model_path: str, it: int) -> None:
        """Flush metrics when a checkpoint is saved."""
        self._flush_pending()

    def save_file(self, path: str) -> None:
        """No-op for arbitrary files (git diffs remain stored under log_dir/git)."""

    def save_video(self, video: Path, it: int) -> None:
        """Upload an .mp4 rollout video to SwanLab if generated in log_dir."""
        if self._finished:
            return
        self._flush_pending()
        try:
            swanlab.log({"video": swanlab.Video(str(video))}, step=it)
        except Exception as exc:
            print(f"[SwanlabLogWriter] Warning: failed to log video {video}: {exc}")

    def stop(self) -> None:
        """Flush pending metrics and finish the run when auto_finish is enabled."""
        self._flush_pending()
        super().flush()
        if self._auto_finish:
            self.finish(state="success")

    def finish(self, state: str = "success", error: str | None = None) -> None:
        """Flush, close TensorBoard writer, and finalize the SwanLab run."""
        self._flush_pending()
        super().flush()
        super().close()
        if not self._finished:
            self._finished = True
            swanlab.finish(state=state, error=error)

    def abort(self) -> None:
        """Finalize the SwanLab run as crashed after an exception or interrupt."""
        self.finish(state="crashed", error="Training interrupted or failed")
