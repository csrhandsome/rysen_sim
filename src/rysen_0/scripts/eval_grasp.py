"""Evaluate grasp-lift-hold accuracy for Rysen System-0 tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

import torch
import tyro

import mjlab
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder

import rysen_0.tasks  # noqa: F401


@dataclass(frozen=True)
class EvalGraspConfig:
    agent: Literal["zero", "trained"] = "trained"
    checkpoint_file: str | None = None
    num_envs: int = 128
    seed: int = 2026
    device: str | None = None
    eval_step: int = 295
    clean_s1: bool = False
    video: bool = False
    video_dir: str | None = None
    video_length: int = 300
    output_json: str | None = None


def evaluate_task(task_id: str, cfg: EvalGraspConfig) -> dict[str, float | int | str]:
    """Run deterministic parallel evaluation before timeout reset and report grasp metrics."""
    configure_torch_backends()
    torch.manual_seed(cfg.seed)
    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = cfg.num_envs
    if cfg.clean_s1 and "s1_ref" in env_cfg.commands:
        env_cfg.commands["s1_ref"].perception_xy_noise = 0.0
        env_cfg.commands["s1_ref"].perception_yaw_noise = 0.0
    agent_cfg = load_rl_cfg(task_id)

    render_mode = "rgb_array" if cfg.video else None
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

    if cfg.video:
        out_dir = Path(cfg.video_dir) if cfg.video_dir else Path("logs/eval_videos") / task_id
        out_dir.mkdir(parents=True, exist_ok=True)
        env = VideoRecorder(
            env,
            video_folder=out_dir,
            step_trigger=lambda step: step == 0,
            video_length=cfg.video_length,
            disable_logger=True,
        )

    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    raw_env: ManagerBasedRlEnv = vec_env.unwrapped
    cmd = raw_env.command_manager.get_term("s1_ref")

    if cfg.agent == "zero":
        action_shape = raw_env.action_space.shape

        def policy(obs) -> torch.Tensor:
            del obs
            return torch.zeros(action_shape, device=device)

    else:
        if not cfg.checkpoint_file:
            raise ValueError("--checkpoint-file is required when --agent trained")
        runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
        runner = runner_cls(vec_env, asdict(agent_cfg), device=device)
        runner.load(
            cfg.checkpoint_file,
            load_cfg={"actor": True},
            strict=True,
            map_location=device,
        )
        policy = runner.get_inference_policy(device=device)

    vec_env.seed(cfg.seed)
    vec_env.reset()
    action_dim = raw_env.action_space.shape[-1]
    n = raw_env.num_envs

    ever_lifted = torch.zeros(n, dtype=torch.bool, device=device)
    dropped_early = torch.zeros(n, dtype=torch.bool, device=device)

    with torch.no_grad():
        for step in range(cfg.eval_step):
            obs = vec_env.get_observations()
            actions = policy(obs)
            assert actions.shape[-1] == action_dim
            _, _, dones, extras = vec_env.step(actions)
            # Only non-timeout terminations indicate drops/failures before eval_step.
            time_outs = extras.get(
                "time_outs", torch.zeros_like(dones, dtype=torch.bool)
            ).bool()
            non_timeout_term = dones.bool() & (~time_outs)
            dropped_early |= non_timeout_term
            ever_lifted |= (cmd.episode_success > 0.5) & (~dropped_early)
            reset_fn = getattr(policy, "reset", None)
            if reset_fn is not None:
                reset_fn(dones)

        final_lift_z = cmd.obj.data.root_link_pos_w[:, 2] - cmd.obj_init_z
        hold_success = (final_lift_z >= cmd.cfg.lift_success_delta_z) & (~dropped_early)

    metrics: dict[str, float | int | str] = {
        "task_id": task_id,
        "agent": cfg.agent,
        "clean_s1": cfg.clean_s1,
        "num_episodes": n,
        "eval_step": cfg.eval_step,
        "ever_lifted_rate": float(ever_lifted.float().mean().item()),
        "hold_success_rate": float(hold_success.float().mean().item()),
        "drop_rate": float(dropped_early.float().mean().item()),
        "mean_final_lift_m": float(
            torch.where(dropped_early, torch.zeros_like(final_lift_z), final_lift_z)
            .mean()
            .item()
        ),
    }

    vec_env.close()

    print(
        f"[EVAL] {task_id} ({cfg.agent}, N={n}) | "
        f"hold_success={metrics['hold_success_rate'] * 100:.1f}% | "
        f"ever_lifted={metrics['ever_lifted_rate'] * 100:.1f}% | "
        f"drop={metrics['drop_rate'] * 100:.1f}% | "
        f"mean_lift={metrics['mean_final_lift_m']:.3f}m"
    )
    if cfg.output_json:
        out_path = Path(cfg.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )
    cfg = tyro.cli(
        EvalGraspConfig,
        args=remaining_args,
        default=EvalGraspConfig(),
        prog="rysen0-eval " + chosen_task,
        config=mjlab.TYRO_FLAGS,
    )
    evaluate_task(chosen_task, cfg)


if __name__ == "__main__":
    main()
