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


def _load_yaml_defaults(cfg_path: str | None) -> dict:
    if not cfg_path:
        return {}
    import yaml

    data = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def sm_main(argv: list[str] | None = None) -> None:
    """Unified SuperMimic CLI (`rysen-sm`) covering motion, train, distill, eval, play, skill-rubik, validate-tactile."""
    import argparse
    import dataclasses
    import os

    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")

    parser = argparse.ArgumentParser(prog="rysen-sm", description="Rysen APEX SuperMimic CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. motion
    p_mot = sub.add_parser("motion", help="Retarget / validate Wuji pen-spin clips or build continuous recipes")
    p_mot.add_argument("action", choices=["retarget", "validate", "recipe"])
    p_mot.add_argument("--src", default="data/motion/wuji_pen_spin/clips")
    p_mot.add_argument("--dst", default="data/motion/apex_pen_spin")
    p_mot.add_argument("--groups", nargs="*", default=None)
    p_mot.add_argument("--steps", type=int, default=450)
    p_mot.add_argument("--device", default="cuda:0")
    p_mot.add_argument("--video-dir", default=None)
    p_mot.add_argument("--recipe-out", default="config/train/supermimic/pen_spin_continuous.json")
    p_mot.add_argument("--loops", type=int, default=5)

    # 2. train
    p_tr = sub.add_parser("train", help="Train SuperMimic or PPO policy on a task")
    p_tr.add_argument("--task", required=True, choices=["pen-spin", "cube-reorient", "rubik-turn"])
    p_tr.add_argument("--config", default=None)
    p_tr.add_argument("--algorithm", default="supermimic", choices=["supermimic", "ppo"])
    p_tr.add_argument("--num-envs", type=int, default=512)
    p_tr.add_argument("--max-iterations", type=int, default=None)
    p_tr.add_argument("--device", default="cuda:0")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--log-dir", default=None)
    p_tr.add_argument("--logger", default="none", choices=["none", "tensorboard", "swanlab"])
    p_tr.add_argument("--checkpoint", default=None)
    p_tr.add_argument("--motion-dir", default="data/motion/apex_pen_spin")
    p_tr.add_argument("--recipe", default=None)
    p_tr.add_argument("--tactiles-619", action="store_true", default=None)
    p_tr.add_argument("--no-tactiles-619", action="store_false", dest="tactiles_619")
    p_tr.add_argument("--log-interval", type=int, default=None)
    p_tr.add_argument("--save-interval", type=int, default=None)
    p_tr.add_argument("--goal-mode", default=None, choices=["so3", "curriculum", "single_z30", "single_z90", "six_axis_90"])
    p_tr.add_argument("--no-dr", action="store_true", dest="disable_dr")

    # 3. distill (Section 7.4 Tactile Encoder)
    p_dis = sub.add_parser("distill", help="Distill frozen WM + Teacher to Student (none/mlp/cnn)")
    p_dis.add_argument("--task", required=True, choices=["pen-spin", "cube-reorient", "rubik-turn"])
    p_dis.add_argument("--teacher-checkpoint", required=True)
    p_dis.add_argument("--tactile-mode", required=True, choices=["none", "mlp", "cnn"])
    p_dis.add_argument("--num-envs", type=int, default=512)
    p_dis.add_argument("--max-iterations", type=int, default=400)
    p_dis.add_argument("--device", default="cuda:0")
    p_dis.add_argument("--seed", type=int, default=42)
    p_dis.add_argument("--log-dir", default=None)
    p_dis.add_argument("--logger", default="none", choices=["none", "tensorboard", "swanlab"])
    p_dis.add_argument("--motion-dir", default="data/motion/apex_pen_spin")
    p_dis.add_argument("--recipe", default=None)

    # 4. eval
    p_ev = sub.add_parser("eval", help="Evaluate trained checkpoint or compare tactile ablation")
    p_ev.add_argument("--task", required=True, choices=["pen-spin", "cube-reorient", "rubik-turn"])
    p_ev.add_argument("--checkpoint", default=None)
    p_ev.add_argument("--ablation", nargs=3, metavar=("NONE_CKPT", "MLP_CKPT", "CNN_CKPT"), default=None)
    p_ev.add_argument("--num-envs", type=int, default=64)
    p_ev.add_argument("--max-steps", type=int, default=400)
    p_ev.add_argument("--device", default="cuda:0")
    p_ev.add_argument("--motion-dir", default="data/motion/apex_pen_spin")
    p_ev.add_argument("--recipe", default=None)
    p_ev.add_argument("--out-json", default=None)
    p_ev.add_argument("--goal-mode", default=None, choices=["so3", "curriculum", "single_z30", "single_z90", "six_axis_90"])
    p_ev.add_argument("--no-dr", action="store_true", dest="disable_dr")

    # 5. play (video)
    p_pl = sub.add_parser("play", help="Render rollout MP4 video from checkpoint")
    p_pl.add_argument("--task", required=True, choices=["pen-spin", "cube-reorient", "rubik-turn"])
    p_pl.add_argument("--checkpoint", required=True)
    p_pl.add_argument("--video-out", required=True)
    p_pl.add_argument("--steps", type=int, default=250)
    p_pl.add_argument("--fps", type=int, default=25)
    p_pl.add_argument("--device", default="cuda:0")
    p_pl.add_argument("--motion-dir", default="data/motion/apex_pen_spin")
    p_pl.add_argument("--recipe", default=None)
    p_pl.add_argument("--goal-mode", default="so3", choices=["so3", "curriculum", "single_z30", "single_z90", "six_axis_90"])
    p_pl.add_argument("--no-dr", action="store_true", dest="disable_dr")

    # 6. skill-rubik
    p_rk = sub.add_parser("skill-rubik", help="Run sequential multi-move Rubik skill chain")
    p_rk.add_argument("--reorient-ckpt", required=True)
    p_rk.add_argument("--turn-ckpt", required=True)
    p_rk.add_argument("--moves", default="U R' U2")
    p_rk.add_argument("--num-envs", type=int, default=8)
    p_rk.add_argument("--device", default="cuda:0")
    p_rk.add_argument("--video-out", default=None)

    # 7. validate-tactile
    p_vt = sub.add_parser("validate-tactile", help="Run 619-pt tactile spatial layout & isolation diagnostics")
    p_vt.add_argument("--task", default="pen-spin", choices=["pen-spin", "cube-reorient", "rubik-turn"])
    p_vt.add_argument("--device", default="cuda:0")
    p_vt.add_argument("--num-envs", type=int, default=4)

    args = parser.parse_args(argv)

    if args.cmd == "motion":
        from .motion import (
            ApexHandFK,
            PenSpinReference,
            refine_contacts_mujoco,
            retarget_wuji_clip_to_apex,
            validate_pen_reference_physics,
        )

        src = Path(args.src)
        dst = Path(args.dst)
        if args.action == "retarget":
            fk = ApexHandFK(device=args.device)
            clips = sorted(src.rglob("*.npz"))
            if args.groups:
                gset = set(args.groups)
                clips = [c for c in clips if c.parent.name in gset]
            summary = []
            for cp in clips:
                rel = cp.relative_to(src)
                out_path = dst / rel
                ref = retarget_wuji_clip_to_apex(cp, fk=fk, steps=args.steps, device=args.device)
                refined, cstats = refine_contacts_mujoco(ref)
                refined.save_npz(out_path)
                summary.append({"clip": str(rel), **cstats})
                print(json.dumps({"retargeted": str(rel), **{k: round(v, 4) for k, v in cstats.items()}}), flush=True)
            print(
                json.dumps(
                    {
                        "total_clips": len(summary),
                        "mean_pen_after": float(np.mean([s["penetrations_after"] for s in summary])) if summary else 0.0,
                        "worst_min_dist_mm": float(min(s["min_dist_mm"] for s in summary)) if summary else 0.0,
                    },
                    indent=2,
                )
            )
            return

        if args.action == "validate":
            refs = sorted(dst.rglob("*.npz"))
            if args.groups:
                gset = set(args.groups)
                refs = [r for r in refs if r.parent.name in gset]
            vdir = Path(args.video_dir) if args.video_dir else None
            results = []
            for idx, rp in enumerate(refs):
                ref = PenSpinReference.load_npz(rp)
                vpath = (vdir / f"{rp.parent.name}_{rp.stem}.mp4") if (vdir is not None and idx < 5) else None
                st = validate_pen_reference_physics(ref, video_path=vpath)
                results.append({"clip": f"{rp.parent.name}/{rp.stem}", **st})
                print(json.dumps({"validated": results[-1]["clip"], **{k: round(v, 4) for k, v in st.items()}}), flush=True)
            print(
                json.dumps(
                    {
                        "validated_clips": len(results),
                        "mean_first_1s_pos_err_cm": float(np.mean([r["first_1s_pos_err_cm"] for r in results])) if results else 0.0,
                        "mean_survived_steps": float(np.mean([r["survived_steps"] for r in results])) if results else 0.0,
                        "mean_shaft_err_deg": float(np.mean([r["mean_shaft_err_deg"] for r in results])) if results else 0.0,
                    },
                    indent=2,
                )
            )
            return

        if args.action == "recipe":
            out_r = Path(args.recipe_out)
            out_r.parent.mkdir(parents=True, exist_ok=True)
            clips = [f"{p.parent.name}/{p.stem}" for p in sorted(dst.rglob("*.npz"))]
            groups = sorted({Path(c).parent.name for c in clips})
            if args.groups:
                gset = set(args.groups)
                groups = [g for g in groups if g in gset]
                clips = [c for c in clips if Path(c).parent.name in gset]
            recipe = {"groups": groups, "clips": clips}
            out_r.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
            print(f"Wrote recipe ({len(clips)} clips across {groups}) to {out_r}")
            return

    if args.cmd == "train":
        from .registry import build_task_env_and_adapter
        from .rl.supermimic.runner import SuperMimicRunner, SuperMimicTrainCfg

        ycfg = _load_yaml_defaults(args.config)
        cfg_fields = {f.name for f in dataclasses.fields(SuperMimicTrainCfg)}
        init_kw = {k: v for k, v in ycfg.items() if k in cfg_fields}
        init_kw.update(
            {
                "task": args.task,
                "algorithm": args.algorithm,
                "device": args.device,
                "seed": args.seed,
                "logger": args.logger,
            }
        )
        if args.max_iterations is not None:
            init_kw["max_iterations"] = args.max_iterations
        if args.log_dir is not None:
            init_kw["log_dir"] = args.log_dir
        else:
            init_kw.setdefault("log_dir", f"logs/{args.task}_{args.algorithm}")
        if args.checkpoint is not None:
            init_kw["checkpoint"] = args.checkpoint
        if args.log_interval is not None:
            init_kw["log_interval"] = args.log_interval
        if args.save_interval is not None:
            init_kw["save_interval"] = args.save_interval
        if args.goal_mode is not None:
            init_kw["goal_mode"] = args.goal_mode
        if args.disable_dr:
            init_kw["disable_dr"] = True
        for tup_key in ("wm_hidden", "critic_hidden", "actor_hidden"):
            if tup_key in init_kw and isinstance(init_kw[tup_key], list):
                init_kw[tup_key] = tuple(init_kw[tup_key])

        tcfg = SuperMimicTrainCfg(**init_kw)
        env, adapter = build_task_env_and_adapter(
            args.task,
            num_envs=args.num_envs,
            device=args.device,
            play=False,
            motion_dir=args.motion_dir,
            recipe_path=args.recipe,
            tactiles_619=args.tactiles_619,
            goal_mode=tcfg.goal_mode,
            disable_dr=tcfg.disable_dr,
        )
        runner = SuperMimicRunner(env, adapter, tcfg)
        try:
            runner.learn()
        finally:
            runner.close()
            env.close()
        return

    if args.cmd == "distill":
        from .registry import build_task_env_and_adapter
        from .rl.supermimic.runner import SuperMimicRunner, SuperMimicTrainCfg

        log_dir = args.log_dir or f"logs/{args.task}_distill_{args.tactile_mode}"
        tcfg = SuperMimicTrainCfg(
            task=args.task,
            algorithm="distill",
            device=args.device,
            seed=args.seed,
            max_iterations=args.max_iterations,
            log_interval=max(1, min(25, args.max_iterations // 5)),
            save_interval=max(50, args.max_iterations // 2),
            logger=args.logger,
            log_dir=log_dir,
            teacher_checkpoint=args.teacher_checkpoint,
            tactile_mode=args.tactile_mode,
        )
        env, adapter = build_task_env_and_adapter(
            args.task,
            num_envs=args.num_envs,
            device=args.device,
            play=False,
            motion_dir=args.motion_dir,
            recipe_path=args.recipe,
            tactiles_619=True,
        )
        runner = SuperMimicRunner(env, adapter, tcfg)
        try:
            runner.learn()
        finally:
            runner.close()
            env.close()
        return

    if args.cmd == "eval":
        from .evaluation import compare_tactile_ablation, evaluate_checkpoint

        if args.ablation is not None:
            res = compare_tactile_ablation(
                args.task,
                args.ablation[0],
                args.ablation[1],
                args.ablation[2],
                num_envs=args.num_envs,
                max_steps=args.max_steps,
                device=args.device,
                motion_dir=args.motion_dir,
                recipe_path=args.recipe,
                output_json=args.out_json,
            )
        else:
            if not args.checkpoint:
                parser.error("eval requires --checkpoint or --ablation")
            res = evaluate_checkpoint(
                args.task,
                args.checkpoint,
                num_envs=args.num_envs,
                max_steps=args.max_steps,
                device=args.device,
                motion_dir=args.motion_dir,
                recipe_path=args.recipe,
                goal_mode=args.goal_mode,
                disable_dr=args.disable_dr,
            )
            if args.out_json:
                out_p = Path(args.out_json)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "play":
        from .evaluation import record_policy_video

        out = record_policy_video(
            args.task,
            args.checkpoint,
            args.video_out,
            num_steps=args.steps,
            fps=args.fps,
            device=args.device,
            motion_dir=args.motion_dir,
            recipe_path=args.recipe,
            goal_mode=args.goal_mode,
            disable_dr=args.disable_dr,
        )
        print(f"Saved rollout video to {out}")
        return

    if args.cmd == "skill-rubik":
        from .skills import SkillManager

        mgr = SkillManager(args.reorient_ckpt, args.turn_ckpt, device=args.device)
        res = mgr.run_sequence(
            args.moves,
            num_envs=args.num_envs,
            video_path=args.video_out,
        )
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "validate-tactile":
        from .evaluation import run_tactile_diagnostics

        res = run_tactile_diagnostics(task=args.task, device=args.device, num_envs=args.num_envs)
        print(json.dumps(res, indent=2))
        return

