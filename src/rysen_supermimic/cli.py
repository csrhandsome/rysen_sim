"""Run simulation checks, train policies, and play back actors."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .deploy.policy import Policy
from .tasks.reorient.config import ReorientConfig
from .train_config import BACKENDS, DEFAULT_TRAIN_CONFIG, load_train_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument("--third-party", type=Path, default=Path("third_party"))
    # Select the backend before importing and adding Isaac-specific launcher options.
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument("--backend", choices=BACKENDS)
    bootstrap.add_argument("--third-party")
    bootstrap.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    selected, remaining = bootstrap.parse_known_args()
    modes = ("smoke", "train", "play")
    mode = next((arg for arg in remaining if arg in modes), None)
    help_requested = any(arg in ("-h", "--help") for arg in remaining)
    settings = None
    if mode == "train" and not help_requested:
        try:
            settings = load_train_config(selected.config)
        except (OSError, ValueError) as error:
            parser.error(f"{selected.config}: {error}")
    backend = selected.backend or (settings["backend"] if settings else "mujoco")
    if backend == "isaacsim":
        backend = "isaac"
    if backend == "isaac":
        try:
            from isaaclab.app import add_launcher_args
        except ImportError as error:
            if not help_requested:
                parser.error(f"Isaac Sim 6.2 / Isaac Lab 3.0 environment required ({error})")
        else:
            add_launcher_args(parser)

    commands = parser.add_subparsers(dest="mode", required=True)
    train_parser = commands.add_parser("train", allow_abbrev=False)
    train_parser.add_argument(
        "--config", type=Path, default=DEFAULT_TRAIN_CONFIG,
        help=f"training YAML (default: {DEFAULT_TRAIN_CONFIG})",
    )
    train_parser.add_argument("--algorithm", choices=("ppo", "bptt"))
    train_parser.add_argument("--yaw-degrees", type=float)
    train_parser.add_argument("--steps", type=int)
    train_parser.add_argument("--num-envs", type=int)
    train_parser.add_argument("--output", type=Path)
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--randomize", action=argparse.BooleanOptionalAction)
    smoke_parser = commands.add_parser("smoke")
    play_parser = commands.add_parser("play")
    play_parser.add_argument("actor", type=Path)
    play_parser.add_argument("--viewer", action="store_true")
    for command in (smoke_parser, play_parser):
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--randomize", action="store_true")
        command.add_argument("--episodes", type=int, default=1)
    args = parser.parse_args()
    args.backend = backend

    policy = Policy(args.actor) if args.mode == "play" else None
    config = policy.cfg if policy else ReorientConfig()
    if args.mode == "train":
        num_envs_override = args.num_envs is not None
        for key in ("algorithm", "steps", "num_envs", "seed", "randomize", "output"):
            if getattr(args, key) is None:
                setattr(args, key, settings[key])
        if args.steps <= 0:
            train_parser.error("steps must be positive")
        if args.num_envs <= 0:
            train_parser.error("num_envs must be positive")
        if args.algorithm == "bptt" and args.steps < 1024:
            train_parser.error("BPTT needs at least 1024 real transitions for model warmup")
        task_settings = settings["task"]
        if args.yaw_degrees is not None:
            task_settings["yaw_degrees"] = args.yaw_degrees
        if not 0 < abs(task_settings["yaw_degrees"]) <= 180:
            train_parser.error("yaw_degrees must have a magnitude between 0 and 180")
        config = ReorientConfig(**task_settings)
        args.trainer_settings = settings[args.algorithm]
    if args.backend == "isaac":
        from isaaclab.app import launch_simulation

        from .tasks.reorient.isaac import IsaacReorientEnv, simulation_config

        if args.visualizer is None and getattr(args, "viewer", False):
            args.visualizer = "kit"
        args.physics = "isaacsim_physx"
        device = getattr(args, "device", None) or "cuda:0"
        sim_cfg = simulation_config(device)
        if args.mode == "train" and args.algorithm == "ppo":
            num_envs = args.num_envs if (num_envs_override or not device.startswith("cpu")) else 1
        else:
            num_envs = 1
        with launch_simulation(sim_cfg, args):
            env = IsaacReorientEnv(
                args.third_party, config, sim_cfg, randomize=args.randomize,
                render=bool(args.visualizer), num_envs=num_envs,
            )
            run(env, policy, args, parser)
        return
    from .tasks.reorient.env import ApexReorientEnv

    run(ApexReorientEnv(args.third_party, config, randomize=args.randomize), policy, args, parser)


def run(env, policy, args, parser):
    if policy and (
        policy.backend != env.backend
        or not np.array_equal(policy.limits, env.limits)
        or not np.array_equal(policy.center, env.center)
    ):
        raise ValueError("Actor controller parameters differ from the simulation scene")
    if args.mode == "train":
        import torch

        if args.algorithm == "ppo":
            from .rl.ppo import train
        else:
            from .rl.world_model import train

        torch.set_num_threads(1)
        name = f"isaac-{args.algorithm}" if args.backend == "isaac" else args.algorithm
        output = Path(args.output) if args.output else Path("logs") / name
        train(env, args.third_party, output, args.steps, args.seed, **args.trainer_settings)
        return

    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.backend == "mujoco" and getattr(args, "viewer", False):
        import mujoco.viewer

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            rollouts(env, policy, args, viewer)
    else:
        rollouts(env, policy, args)


def rollouts(env, policy, args, viewer=None):
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        total_reward = 0.0
        best_error = abs(env.cfg.yaw_degrees)
        while (viewer is None or viewer.is_running()) and (
            args.backend != "isaac" or env.is_running()
        ):
            t0 = time.monotonic()
            action = policy(obs) if policy else np.zeros(env.action_space.shape)
            obs, reward, terminated, truncated, info = env.step(action)
            if not np.all(np.isfinite(obs)) or not np.isfinite(reward):
                raise RuntimeError("Non-finite simulation output")
            total_reward += reward
            best_error = min(best_error, info["angle_error_deg"])
            if viewer:
                viewer.sync()
                time.sleep(max(0, 1 / env.cfg.control_hz - (time.monotonic() - t0)))
            if terminated or truncated:
                print(json.dumps(dict(
                    episode=episode, steps=env.steps, reward=total_reward,
                    best_angle_error_deg=best_error, **info,
                )))
                break
        else:
            break


if __name__ == "__main__":
    main()
