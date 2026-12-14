"""Stage D2: Multi-object privileged RL teacher training and RLTrackingExecutor rollout backend."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import gc
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import check_nan, resolve_class
from tensordict import TensorDict
import torch

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from ..robot.apex_model import (
    ACTIVE_FINGER_JOINTS,
    ACTIVE_JOINT_LOWER,
    ACTIVE_JOINT_UPPER,
    ALL_HAND_JOINTS,
    COUPLED_FINGER_JOINTS,
    FINGER_NAMES,
    FINGER_PAD_MAP,
    TACTILE_PAD_BODIES,
    active_to_all_21_qpos,
)
from ..robot.tactile_force import extract_tactile_and_forces, get_canonical_619_names
from ..schemas import PHASE_TO_ID, ExecutionResult, ObjectRecord, ReferenceTrajectory
from .base import ExecutionRequest, TrajectoryExecutor
from .mapo import MAPOPPO, MoEActorModel
from .metrics import EvalCriteriaConfig, compute_execution_metrics
from .swanlab_logger import DEFAULT_SWANLAB_PROJECT, SwanlabLogWriter, detect_smoke_test
from .rl_env import (
    MultiObjectTrackingEnv,
    ResidualActionSpec,
    ShardedMultiObjectTrackingEnv,
    apply_residual_action,
    restrict_residual,
    build_tracking_observations,
    build_tracking_observations_v2,
    build_tracking_observations_v3,
    compute_expected_object_trajectory,
    compute_object_geometry_features,
    compute_region_force_mags_torch,
    compute_steps_to_next_phase,
    compute_tip_to_surface_torch,
)
from .scene_builder import build_execution_scene_and_sim


class ShardedOnPolicyRunner(OnPolicyRunner):
    """OnPolicyRunner supporting clean inter-iteration shard rotation on ShardedMultiObjectTrackingEnv."""

    def __init__(
        self,
        env: Any,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        *,
        shard_rotate_iters: int = 0,
    ) -> None:
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        self.shard_rotate_iters = max(0, int(shard_rotate_iters))
        self.rotation_history: list[dict[str, Any]] = []

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations().to(self.device)
        self.alg.train_mode()

        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        self.logger.init_logging_writer()

        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations
        try:
            for it in range(start_it, total_it):
                start = time.time()
                with torch.inference_mode():
                    for _ in range(self.cfg["num_steps_per_env"]):
                        actions = self.alg.act(obs)
                        obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                        if self.cfg.get("check_for_nan", True):
                            check_nan(obs, rewards, dones)
                        obs, rewards, dones = (
                            obs.to(self.device),
                            rewards.to(self.device),
                            dones.to(self.device),
                        )
                        self.alg.process_env_step(obs, rewards, dones, extras)
                        intrinsic_rewards = (
                            self.alg.intrinsic_rewards if self.cfg["algorithm"].get("rnd_cfg") else None
                        )
                        self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards)

                    stop = time.time()
                    collect_time = stop - start
                    start = stop
                    self.alg.compute_returns(obs)

                loss_dict = self.alg.update()
                stop = time.time()
                learn_time = stop - start
                self.current_learning_iteration = it

                self.logger.log(
                    it=it,
                    start_it=start_it,
                    total_it=total_it,
                    collect_time=collect_time,
                    learn_time=learn_time,
                    loss_dict=loss_dict,
                    learning_rate=self.alg.learning_rate,
                    action_std=self.alg.get_policy().output_std,
                    rnd_weight=self.alg.rnd.weight if self.cfg["algorithm"].get("rnd_cfg") else None,
                )

                if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
                    self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))  # type: ignore

                if (
                    self.shard_rotate_iters > 0
                    and hasattr(self.env, "rotate_shard")
                    and (it + 1) % self.shard_rotate_iters == 0
                    and (it + 1) < total_it
                ):
                    rot_info = self.env.rotate_shard()
                    rot_info["after_iter"] = it
                    self.rotation_history.append(rot_info)
                    print(
                        f"[ShardedRunner] Rotated after iter {it + 1}/{total_it}: "
                        f"epoch={rot_info['epoch']} shard={rot_info['shard_idx'] + 1}/{rot_info['num_shards']} "
                        f"(objs={rot_info['shard_num_objects']}, refs={rot_info['shard_num_references']}, "
                        f"build={rot_info['build_time_s']}s)",
                        flush=True,
                    )
                    obs = self.env.get_observations().to(self.device)

            if self.logger.writer is not None:
                self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))  # type: ignore
        except BaseException:
            self.logger.abort_logging_writer()
            raise

        self.logger.stop_logging_writer()


def train_rl_teacher(
    objects_by_id: dict[str, ObjectRecord],
    references: list[ReferenceTrajectory],
    out_dir: Path,
    *,
    num_envs: int = 128,
    max_iterations: int = 200,
    state_pool_dir: Path | str | None = None,
    successful_state_pool_dir: Path | str | None = None,
    t0_prob: float = 0.50,
    residual_mode: str = "full",
    reverse_curriculum: bool = False,
    force619: bool = False,
    grasp_acquisition_reward: bool = False,
    initial_checkpoint: Path | str | None = None,
    exploration_std: float = 0.10,
    privileged_actor: bool = False,
    recipe: str = "legacy",
    num_experts: int = 6,
    averaged_mapo: bool = False,
    max_objects_per_shard: int | None = None,
    shard_rotate_iters: int = 10,
    lr_schedule: str | None = None,
    learning_rate: float | None = None,
    desired_kl: float | None = None,
    save_interval: int | None = None,
    device: str = "cuda:0",
    seed: int = 42,
    swanlab_enabled: bool | None = None,
    smoke_test: bool | None = None,
    swanlab_project: str | None = None,
    swanlab_run_name: str | None = None,
    swanlab_mode: str | None = None,
    swanlab_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Train a single multi-object privileged PPO teacher jointly across all references."""
    if not np.isfinite(exploration_std) or exploration_std <= 0.0:
        raise ValueError("exploration_std must be finite and positive.")
    supported_recipes = (
        "legacy",
        "local_priv_fixed_lr",
        "dexx_geom_only",
        "dexx_imitation",
        "dexx_geom_only_moe6",
        "dexx_geom_only_mapo6",
    )
    if recipe not in supported_recipes:
        raise ValueError(f"Unsupported rl_teacher recipe: {recipe}")
    checkpoint = Path(initial_checkpoint).resolve(strict=True) if initial_checkpoint is not None else None
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    is_moe_recipe = recipe in ("dexx_geom_only_moe6", "dexx_geom_only_mapo6")
    is_mapo = recipe == "dexx_geom_only_mapo6"

    if recipe in (
        "local_priv_fixed_lr",
        "dexx_geom_only",
        "dexx_imitation",
        "dexx_geom_only_moe6",
        "dexx_geom_only_mapo6",
    ):
        obs_version = "v2_local_priv" if recipe == "local_priv_fixed_lr" else "v3_dexx_geom"
        reward_mode = "dexx_imitation" if recipe == "dexx_imitation" else "aligned_v2"
        filter_degraded_pool = True
        action_spec = ResidualActionSpec(
            wrist_pos_scale=0.05,
            wrist_rot_scale=0.35,
            finger_q_scale=0.60,
            ema_alpha=0.60,
        )
        num_steps_per_env = 64
        hidden_dims: tuple[int, ...] = (512, 256) if is_moe_recipe else (512, 256, 128)
        dist_cfg: dict[str, Any] = {
            "class_name": "GaussianDistribution",
            "init_std": exploration_std,
            "std_type": "log",
            "std_range": (0.03, 0.35),
        }
        algo_cfg = RslRlPpoAlgorithmCfg(
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3e-4,
            schedule="fixed",
            gamma=0.99,
            lam=0.95,
            entropy_coef=0.0,
            desired_kl=0.01,
            max_grad_norm=1.0,
            value_loss_coef=0.5,
            use_clipped_value_loss=False,
            clip_param=0.2,
            normalize_advantage_per_mini_batch=True,
        )
        obs_groups = {"actor": ("actor",), "critic": ("critic",)}
        default_save_interval = 50
    else:
        obs_version = "v1"
        reward_mode = "phys_rsi"
        filter_degraded_pool = False
        action_spec = None
        num_steps_per_env = 48
        hidden_dims = (256, 256, 128)
        dist_cfg = {
            "class_name": "GaussianDistribution",
            "init_std": exploration_std,
            "std_type": "scalar",
        }
        algo_cfg = RslRlPpoAlgorithmCfg(
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=5e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            entropy_coef=0.001,
            desired_kl=0.01,
            max_grad_norm=1.0,
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
        )
        obs_groups = {"actor": ("critic",) if privileged_actor else ("actor",), "critic": ("critic",)}
        default_save_interval = max(50, max_iterations // 2)

    if lr_schedule is not None:
        algo_cfg.schedule = str(lr_schedule)
    if learning_rate is not None:
        algo_cfg.learning_rate = float(learning_rate)
    if desired_kl is not None:
        algo_cfg.desired_kl = float(desired_kl)
    resolved_save_interval = int(save_interval) if save_interval is not None else default_save_interval

    unique_obj_ids = sorted({r.object_id for r in references})
    use_sharded = max_objects_per_shard is not None and len(unique_obj_ids) > int(max_objects_per_shard)
    if force619:
        if obs_version != "v3_dexx_geom":
            raise ValueError("force619 requires a geometry recipe")
        obs_version = "v4_force619"
    if residual_mode not in ("full", "finger", "contact", "contact22"):
        raise ValueError("Invalid residual_mode")
    if reverse_curriculum and (not state_pool_dir or not Path(state_pool_dir).is_dir()):
        raise ValueError("Reverse curriculum requires a PD state pool")
    curriculum_steps = max(1, int(num_envs * num_steps_per_env * max_iterations * (1 if reverse_curriculum else 0.8)))
    if use_sharded:
        env: MultiObjectTrackingEnv | ShardedMultiObjectTrackingEnv = ShardedMultiObjectTrackingEnv(
            objects_by_id=objects_by_id,
            references=references,
            max_objects_per_shard=int(max_objects_per_shard),  # type: ignore[arg-type]
            num_envs=num_envs,
            action_spec=action_spec,
            state_pool_dir=state_pool_dir,
            successful_state_pool_dir=successful_state_pool_dir,
            t0_prob=t0_prob,
            residual_mode=residual_mode,
            reverse_curriculum=reverse_curriculum,
            curriculum_total_steps=curriculum_steps,
            grasp_acquisition_reward=grasp_acquisition_reward,
            obs_version=obs_version,
            reward_mode=reward_mode,
            filter_degraded_pool=filter_degraded_pool,
            device=device,
            seed=seed,
        )
    else:
        env = MultiObjectTrackingEnv(
            objects_by_id=objects_by_id,
            references=references,
            num_envs=num_envs,
            action_spec=action_spec,
            state_pool_dir=state_pool_dir,
            successful_state_pool_dir=successful_state_pool_dir,
            t0_prob=t0_prob,
            residual_mode=residual_mode,
            reverse_curriculum=reverse_curriculum,
            curriculum_total_steps=curriculum_steps,
            grasp_acquisition_reward=grasp_acquisition_reward,
            obs_version=obs_version,
            reward_mode=reward_mode,
            filter_degraded_pool=filter_degraded_pool,
            device=device,
            seed=seed,
        )

    actor_cfg = RslRlModelCfg(
        hidden_dims=hidden_dims,
        activation="elu",
        obs_normalization=True,
        distribution_cfg=dist_cfg,
    )
    critic_cfg = RslRlModelCfg(
        hidden_dims=(512, 256, 128) if is_moe_recipe else hidden_dims,
        activation="elu",
        obs_normalization=True,
        distribution_cfg=None,
    )
    runner_cfg = RslRlOnPolicyRunnerCfg(
        seed=seed,
        num_steps_per_env=num_steps_per_env,
        max_iterations=max_iterations,
        save_interval=resolved_save_interval,
        experiment_name="rysen_rl_teacher",
        run_name="multi_object",
        logger="tensorboard",
        obs_groups=obs_groups,
        actor=actor_cfg,
        critic=critic_cfg,
        algorithm=algo_cfg,
    )
    train_cfg = asdict(runner_cfg)
    train_cfg["obs_groups"] = {k: list(v) for k, v in train_cfg["obs_groups"].items()}
    for key in ("actor", "critic"):
        for opt in ("cnn_cfg", "distribution_cfg"):
            if train_cfg[key].get(opt) is None:
                train_cfg[key].pop(opt, None)
        if train_cfg[key].get("rnn_type") is None:
            for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                train_cfg[key].pop(opt, None)
    if is_moe_recipe:
        train_cfg["actor"] = {
            "class_name": "rysen_data.execution.mapo:MoEActorModel",
            "hidden_dims": [512, 256],
            "router_hidden_dims": [256, 128],
            "expert_hidden_dims": [128, 128],
            "num_experts": int(num_experts),
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": dist_cfg,
            "detach_router_encoder": is_mapo,
        }
        train_cfg["algorithm"]["class_name"] = "rysen_data.execution.mapo:MAPOPPO"
        train_cfg["algorithm"]["use_mapo"] = is_mapo
        train_cfg["algorithm"]["averaged_mapo"] = bool(averaged_mapo)

    is_smoke, smoke_reason = detect_smoke_test(
        out_dir=out_dir,
        num_envs=num_envs,
        max_iterations=max_iterations,
        smoke_test=smoke_test,
    )
    resolved_mode = (swanlab_mode or os.environ.get("SWANLAB_MODE") or "online").strip().lower()
    resolved_project = (
        swanlab_project
        or os.environ.get("SWANLAB_PROJECT_NAME")
        or os.environ.get("SWANLAB_PROJ_NAME")
        or DEFAULT_SWANLAB_PROJECT
    )
    resolved_run_name = swanlab_run_name or out_dir.name
    if swanlab_enabled is False or resolved_mode == "disabled":
        use_swanlab = False
        skip_reason = "disabled via flag/SWANLAB_MODE"
    elif swanlab_enabled is True:
        use_swanlab = True
        skip_reason = None
    else:
        use_swanlab = not is_smoke
        skip_reason = smoke_reason

    auto_tags = [
        f"recipe:{recipe}",
        f"obs:{obs_version}",
        f"reward:{reward_mode}",
    ]
    if privileged_actor:
        auto_tags.append("privileged_actor")
    if checkpoint is not None:
        auto_tags.append("finetune")
    if grasp_acquisition_reward:
        auto_tags.append("grasp_acq_reward")
    resolved_tags = list(dict.fromkeys([*auto_tags, *(swanlab_tags or [])]))

    if use_swanlab:
        print(
            f"[rl_teacher] SwanLab logging enabled: project={resolved_project}, "
            f"name={resolved_run_name}, mode={resolved_mode}"
        )
        train_cfg["logger"] = {
            "class_name": "rysen_data.execution.swanlab_logger:SwanlabLogWriter",
            "project_name": resolved_project,
            "run_name": resolved_run_name,
            "mode": resolved_mode,
            "tags": resolved_tags,
            "config": {
                "recipe": recipe,
                "obs_version": obs_version,
                "residual_mode": residual_mode,
                "reverse_curriculum": reverse_curriculum,
                "reward_mode": reward_mode,
                "num_envs": num_envs,
                "max_iterations": max_iterations,
                "num_steps_per_env": num_steps_per_env,
                "total_env_steps": num_envs * num_steps_per_env * max_iterations,
                "num_objects": len(env.variant_obj_ids),
                "num_references": len(references),
                "max_objects_per_shard": max_objects_per_shard,
                "shard_rotate_iters": shard_rotate_iters if use_sharded else None,
                "num_shards": env.num_shards if isinstance(env, ShardedMultiObjectTrackingEnv) else 1,
                "lr_schedule": algo_cfg.schedule,
                "learning_rate": algo_cfg.learning_rate,
                "desired_kl": algo_cfg.desired_kl,
                "t0_prob": float(t0_prob),
                "grasp_acquisition_reward": grasp_acquisition_reward,
                "initial_checkpoint": str(checkpoint) if checkpoint is not None else None,
                "exploration_std": exploration_std,
                "privileged_actor": privileged_actor,
                "filter_degraded_pool": filter_degraded_pool,
                "state_pool_summary": env._state_pool.summary if env._state_pool is not None else None,
                "device": device,
                "seed": seed,
                "out_dir": str(out_dir),
            },
            "auto_finish": False,
        }
    else:
        print(
            f"[rl_teacher] Skipping SwanLab logging ({skip_reason}); using TensorBoard only."
        )

    if use_sharded:
        runner: OnPolicyRunner = ShardedOnPolicyRunner(
            env,
            train_cfg,
            log_dir=str(out_dir),
            device=device,
            shard_rotate_iters=shard_rotate_iters,
        )
    else:
        runner = OnPolicyRunner(env, train_cfg, log_dir=str(out_dir), device=device)
    # Near-zero residual initialization so iter 0 tracks D1 open-loop baseline instead of perturbing grasps.
    actor_mod = getattr(runner.alg, "actor", None) or getattr(runner.alg, "policy", None)
    if checkpoint is not None:
        weights = torch.load(str(checkpoint), weights_only=True, map_location=device)
        actor_state = weights["actor_state_dict"]
        # Keep the learned mean and observation normalizer, with fresh exploration.
        target_actor_state = actor_mod.state_dict()
        for std_key in ("distribution.std_param", "distribution.log_std_param"):
            if std_key in target_actor_state:
                actor_state[std_key] = target_actor_state[std_key]
            else:
                actor_state.pop(std_key, None)
        if privileged_actor and actor_state["mlp.0.weight"].shape != target_actor_state["mlp.0.weight"].shape:
            old_dim = actor_state["mlp.0.weight"].shape[-1]
            if old_dim != env.get_observations()["actor"].shape[-1]:
                raise ValueError("The initial checkpoint is incompatible with the privileged actor.")
            # Critic observations start with the exact original actor features.
            expanded_weight = torch.zeros_like(target_actor_state["mlp.0.weight"])
            expanded_weight[:, :old_dim] = actor_state["mlp.0.weight"]
            actor_state["mlp.0.weight"] = expanded_weight
            for name in ("_mean", "_var", "_std"):
                key = f"obs_normalizer.{name}"
                expanded_stat = target_actor_state[key].clone()
                expanded_stat[..., :old_dim] = actor_state[key]
                actor_state[key] = expanded_stat
        actor_mod.load_state_dict(actor_state)
        runner.alg.critic.load_state_dict(weights["critic_state_dict"])
    elif isinstance(actor_mod, MoEActorModel):
        actor_mod.init_near_zero_residual(0.01)
    elif actor_mod is not None and hasattr(actor_mod, "mlp"):
        linears = [m for m in actor_mod.mlp.modules() if isinstance(m, torch.nn.Linear)]
        if linears:
            with torch.no_grad():
                linears[-1].weight.mul_(0.01)
                if linears[-1].bias is not None:
                    linears[-1].bias.zero_()
    train_start_t = time.time()
    try:
        runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=False)
        train_wall_time_s = time.time() - train_start_t

        ckpt_path = out_dir / "model_final.pt"
        runner.save(str(ckpt_path))

        sample_obs = env.get_observations()
        def _dq_mean(dq) -> float:
            return float(sum(dq) / len(dq)) if dq else 0.0

        writer = runner.logger.writer
        swanlab_writer = writer if isinstance(writer, SwanlabLogWriter) else None
        swanlab_meta = {
            "enabled": swanlab_writer is not None,
            "smoke_test": is_smoke,
            "skip_reason": skip_reason,
            "project": swanlab_writer.project_name if swanlab_writer is not None else resolved_project,
            "run_name": swanlab_writer.run_name if swanlab_writer is not None else resolved_run_name,
            "run_id": swanlab_writer.run_id if swanlab_writer is not None else None,
            "mode": swanlab_writer.mode if swanlab_writer is not None else resolved_mode,
        }

        actor_num_params = sum(p.numel() for p in runner.alg.get_policy().parameters() if p.requires_grad)
        critic_mod = getattr(runner.alg, "_raw_critic", getattr(runner.alg, "critic", None))
        critic_num_params = (
            sum(p.numel() for p in critic_mod.parameters() if p.requires_grad)
            if critic_mod is not None
            else 0
        )
        eval_by_skill = {k: _dq_mean(v) for k, v in sorted(env._hist_by_skill.items()) if v}
        valid_eps_per_hr = float(env._total_valid_episodes / max(train_wall_time_s / 3600.0, 1e-6))

        meta = {
            "checkpoint": str(ckpt_path),
            "num_envs": num_envs,
            "max_iterations": max_iterations,
            "num_objects": len(env.variant_obj_ids),
            "num_references": len(references),
            "actor_obs_dim": int(sample_obs["actor"].shape[-1]),
            "critic_obs_dim": int(sample_obs["critic"].shape[-1]),
            "num_actions": env.num_actions,
            "residual_mode": residual_mode,
            "reverse_curriculum": reverse_curriculum,
            "actor_cfg": train_cfg["actor"],
            "algo_cfg": train_cfg["algorithm"],
            "obs_groups": train_cfg["obs_groups"],
            "action_spec": asdict(env.action_spec),
            "t0_prob": float(t0_prob),
            "grasp_acquisition_reward": grasp_acquisition_reward,
            "initial_checkpoint": str(checkpoint) if checkpoint is not None else None,
            "exploration_std": exploration_std,
            "privileged_actor": privileged_actor,
            "recipe": recipe,
            "num_experts": int(num_experts) if is_moe_recipe else None,
            "averaged_mapo": bool(averaged_mapo) if is_mapo else False,
            "actor_num_params": int(actor_num_params),
            "critic_num_params": int(critic_num_params),
            "obs_version": obs_version,
            "reward_mode": reward_mode,
            "filter_degraded_pool": filter_degraded_pool,
            "num_steps_per_env": num_steps_per_env,
            "max_objects_per_shard": max_objects_per_shard,
            "shard_rotate_iters": shard_rotate_iters if use_sharded else None,
            "num_shards": env.num_shards if isinstance(env, ShardedMultiObjectTrackingEnv) else 1,
            "lr_schedule": algo_cfg.schedule,
            "learning_rate": algo_cfg.learning_rate,
            "desired_kl": algo_cfg.desired_kl,
            "final_learning_rate": float(runner.alg.learning_rate),
            "shard_rotations": (
                len(runner.rotation_history) if isinstance(runner, ShardedOnPolicyRunner) else 0
            ),
            "train_wall_time_s": round(train_wall_time_s, 2),
            "total_valid_episodes": int(env._total_valid_episodes),
            "valid_episodes_per_gpu_hour": round(valid_eps_per_hr, 2),
            "state_pool_summary": env._state_pool.summary if env._state_pool is not None else None,
            "eval_success_100": _dq_mean(env._hist_eval_succ),
            "eval_success_t0_100": _dq_mean(env._hist_eval_succ_t0),
            "eval_success_rsi_100": _dq_mean(env._hist_eval_succ_rsi),
            "eval_rsi_by_phase_100": {k: _dq_mean(v) for k, v in env._hist_rsi_by_phase.items()},
            "eval_success_by_skill": eval_by_skill,
            "last_episode_success_rate": env._last_success_rate,
            "swanlab": swanlab_meta,
        }
        (out_dir / "rl_teacher_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        if swanlab_writer is not None:
            final_metrics = {
                "final/eval_success_100": meta["eval_success_100"],
                "final/eval_success_t0_100": meta["eval_success_t0_100"],
                "final/eval_success_rsi_100": meta["eval_success_rsi_100"],
                "final/last_episode_success_rate": meta["last_episode_success_rate"],
            }
            for phase_tag, val in meta["eval_rsi_by_phase_100"].items():
                final_metrics[f"final/rsi_{phase_tag}_100"] = val
            swanlab_writer.log_dict(final_metrics, step=max_iterations)
            swanlab_writer.finish(state="success")
        return meta
    except BaseException as exc:
        writer = runner.logger.writer
        if isinstance(writer, SwanlabLogWriter):
            writer.finish(state="crashed", error=str(exc))
        raise
    finally:
        env.close()


@dataclass
class RLExecConfig:
    checkpoint_path: str | None = None
    meta_path: str | None = None
    zero_residual: bool = False
    device: str = "cuda:0"
    physics_dt: float = 0.002
    table_z: float = 0.0
    max_batch_envs: int = 16
    include_619: bool = True
    criteria: EvalCriteriaConfig = field(default_factory=EvalCriteriaConfig)
    residual_mode: str | None = None
    approach_residual_gain: float = 1.0
    track_tabletop_displacement: bool = False


class RLTrackingExecutor(TrajectoryExecutor):
    """Stage D2 executor running closed-loop trained RL teacher in full 619-taxel physics."""

    def __init__(self, cfg: RLExecConfig) -> None:
        if not 0.0 <= cfg.approach_residual_gain <= 1.0:
            raise ValueError("approach_residual_gain must be between 0 and 1.")
        self.cfg = cfg
        self.residual_mode = cfg.residual_mode or "full"
        if cfg.zero_residual:
            self._meta = {}
            self._action_spec = ResidualActionSpec()
            self._actor = None
            self._is_moe = False
            self._num_experts = 0
            self._routing_acc = None
            return

        if not cfg.checkpoint_path:
            raise ValueError("RLExecConfig.checkpoint_path is required when zero_residual=False.")
        ckpt_path = Path(cfg.checkpoint_path).resolve()
        meta_path = (
            Path(cfg.meta_path).resolve()
            if cfg.meta_path is not None
            else ckpt_path.parent / "rl_teacher_meta.json"
        )
        self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.residual_mode = cfg.residual_mode or self._meta.get("residual_mode", "full")
        if self._meta.get("obs_version") == "v4_force619" and not cfg.include_619:
            raise ValueError("This policy requires 619 force sensors. Remove --no-619.")
        if self._meta["num_actions"] == 16 and self.residual_mode in ("full", "contact22"):
            raise ValueError("A 16-D policy cannot produce wrist actions")
        if self.residual_mode != "full" and cfg.track_tabletop_displacement:
            raise ValueError("Wrist tracking offsets conflict with fixed wrist mode")
        self._action_spec = ResidualActionSpec(**self._meta["action_spec"])

        dummy_obs = TensorDict(
            {
                "actor": torch.zeros((1, self._meta["actor_obs_dim"]), device=cfg.device),
                "critic": torch.zeros((1, self._meta["critic_obs_dim"]), device=cfg.device),
            },
            batch_size=[1],
        )
        actor_cfg = dict(self._meta["actor_cfg"])
        actor_cfg.pop("rnn_type", None)
        actor_cfg.pop("rnn_hidden_dim", None)
        actor_cfg.pop("rnn_num_layers", None)
        actor_cfg.pop("cnn_cfg", None)
        cls_name = actor_cfg.get("class_name")
        if cls_name and cls_name != "MLPModel":
            actor_cls, actor_kwargs = resolve_class(actor_cfg)
        else:
            actor_cfg.pop("class_name", None)
            actor_cls, actor_kwargs = MLPModel, actor_cfg
        self._actor = actor_cls(
            dummy_obs,
            self._meta["obs_groups"],
            "actor",
            self._meta["num_actions"],
            **actor_kwargs,
        ).to(cfg.device)
        loaded = torch.load(str(ckpt_path), weights_only=True, map_location=cfg.device)
        self._actor.load_state_dict(loaded["actor_state_dict"])
        self._actor.eval()
        self._is_moe = isinstance(self._actor, MoEActorModel)
        self._num_experts = self._actor.num_experts if self._is_moe else 0
        self._routing_acc = self._new_routing_acc() if self._is_moe else None

    def _new_routing_acc(self) -> dict[str, Any]:
        return {
            "num_experts": self._num_experts,
            "steps": 0,
            "entropy_sum": 0.0,
            "pairwise_dist_sum": 0.0,
            "weight_sum": [0.0] * self._num_experts,
            "argmax_counts": [0] * self._num_experts,
            "by_grasp_type": {},
        }

    def reset_routing_accumulators(self) -> None:
        if self._is_moe:
            self._routing_acc = self._new_routing_acc()

    def get_routing_accumulators(self) -> dict[str, Any] | None:
        return self._routing_acc

    @staticmethod
    def summarize_routing_accumulators(acc: dict[str, Any]) -> dict[str, Any]:
        k_cnt = int(acc["num_experts"])
        steps = int(acc["steps"])
        max_ent = float(np.log(max(k_cnt, 1)))
        mean_ent = (acc["entropy_sum"] / steps) if steps > 0 else 0.0
        mean_pdist = (acc["pairwise_dist_sum"] / steps) if steps > 0 else 0.0
        mean_w = [float(w / steps) if steps > 0 else 0.0 for w in acc["weight_sum"]]
        argmax_frac = [float(c / steps) if steps > 0 else 0.0 for c in acc["argmax_counts"]]

        by_type_summary: dict[str, Any] = {}
        for gtype, gacc in sorted(acc.get("by_grasp_type", {}).items()):
            g_steps = int(gacc["steps"])
            if g_steps <= 0:
                continue
            g_ent = gacc["entropy_sum"] / g_steps
            g_w = [float(w / g_steps) for w in gacc["weight_sum"]]
            g_arg = [float(c / g_steps) for c in gacc["argmax_counts"]]
            by_type_summary[gtype] = {
                "steps": g_steps,
                "mean_routing_entropy": round(g_ent, 5),
                "normalized_routing_entropy": round(g_ent / max_ent, 5) if max_ent > 0 else 0.0,
                "mean_expert_pairwise_dist": round(gacc["pairwise_dist_sum"] / g_steps, 5),
                "mean_router_weights": [round(x, 5) for x in g_w],
                "argmax_expert_fracs": [round(x, 5) for x in g_arg],
                "dominant_expert": int(np.argmax(g_w)),
            }

        return {
            "num_experts": k_cnt,
            "total_steps": steps,
            "max_entropy": round(max_ent, 5),
            "mean_routing_entropy": round(mean_ent, 5),
            "normalized_routing_entropy": round(mean_ent / max_ent, 5) if max_ent > 0 else 0.0,
            "mean_expert_pairwise_dist": round(mean_pdist, 5),
            "mean_router_weights": [round(x, 5) for x in mean_w],
            "argmax_expert_fracs": [round(x, 5) for x in argmax_frac],
            "by_grasp_type": by_type_summary,
        }

    def execute_batch(
        self,
        requests: list[ExecutionRequest],
        *,
        on_chunk_complete: Callable[[list[ExecutionResult]], None] | None = None,
    ) -> list[ExecutionResult]:
        if not requests:
            return []

        results_by_ep: dict[str, ExecutionResult] = {}
        grouped: dict[str, list[ExecutionRequest]] = defaultdict(list)
        for req in requests:
            grouped[req.obj.object_id].append(req)

        t0 = time.time()
        total_objs = len(grouped)
        done_eps = 0
        for obj_i, (_, obj_reqs) in enumerate(grouped.items(), start=1):
            obj = obj_reqs[0].obj
            for start in range(0, len(obj_reqs), self.cfg.max_batch_envs):
                chunk = obj_reqs[start : start + self.cfg.max_batch_envs]
                chunk_results = self._execute_object_chunk(obj, chunk)
                done_eps += len(chunk_results)
                if on_chunk_complete is not None:
                    on_chunk_complete(chunk_results)
                else:
                    for res in chunk_results:
                        results_by_ep[res.episode_id] = res
            if obj_i == 1 or obj_i % 20 == 0 or obj_i == total_objs:
                print(
                    f"[execute-rl] obj {obj_i}/{total_objs} | eps={done_eps}/{len(requests)} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        if on_chunk_complete is not None:
            return []
        return [results_by_ep[r.episode_id] for r in requests]

    def _execute_object_chunk(
        self,
        obj: ObjectRecord,
        chunk: list[ExecutionRequest],
    ) -> list[ExecutionResult]:
        n_envs = len(chunk)
        dev = self.cfg.device
        scene, sim = build_execution_scene_and_sim(
            obj,
            num_envs=n_envs,
            device=dev,
            table_z=self.cfg.table_z,
            physics_dt=self.cfg.physics_dt,
            include_619=self.cfg.include_619,
        )
        robot = scene["robot"]
        obj_ent = scene["object"]
        mocap_id = int(sim.mj_model.body_mocapid[sim.mj_model.body("wrist_mocap").id])
        assert mocap_id >= 0

        ent_j_names = [n.split("/")[-1] for n in robot.joint_names]
        ent_to_canon = [ent_j_names.index(j) for j in ALL_HAND_JOINTS]
        canon_to_ent = [ALL_HAND_JOINTS.index(j) for j in ent_j_names]
        active_16_in_canon = [ALL_HAND_JOINTS.index(j) for j in ACTIVE_FINGER_JOINTS]
        site_names = [n.split("/")[-1] for n in robot.site_names]
        tip_site_indices = [site_names.index(f"right_{f}_tip") for f in FINGER_NAMES]
        body_names_clean = [n.split("/")[-1] for n in robot.body_names]
        pad_idx_map = {pad: idx for idx, pad in enumerate(TACTILE_PAD_BODIES)}
        palm_pad_col = pad_idx_map["right_palm_tactile"]
        finger_pad_cols = [[pad_idx_map[p] for p in FINGER_PAD_MAP[f]] for f in FINGER_NAMES]
        obs_version = self._meta.get("obs_version", "v1")
        taxel_619_names = (
            get_canonical_619_names(scene["tactile_619_obj"])
            if self.cfg.include_619
            else []
        )

        control_hz = float(chunk[0].reference.control_hz)
        decimation = max(1, int(round(1.0 / (control_hz * self.cfg.physics_dt))))
        lengths = [req.reference.num_states for req in chunk]
        max_s = max(lengths)
        max_t = max(0, max_s - 1)

        wrist_pos_pad = np.zeros((n_envs, max_s, 3), dtype=np.float32)
        wrist_quat_pad = np.zeros((n_envs, max_s, 4), dtype=np.float32)
        finger_q_pad = np.zeros((n_envs, max_s, 16), dtype=np.float32)
        phase_pad = np.zeros((n_envs, max_s), dtype=np.int32)
        steps_next_ph_pad = np.zeros((n_envs, max_s), dtype=np.float32)
        exp_obj_pad = np.zeros((n_envs, max_s, 3), dtype=np.float32)
        obj_init_poses = np.zeros((n_envs, 7), dtype=np.float32)
        obj_goal_poses = np.zeros((n_envs, 3), dtype=np.float32)

        for i, req in enumerate(chunk):
            s_i = req.reference.num_states
            wrist_pos_pad[i, :s_i] = req.reference.wrist_pos_ref
            wrist_quat_pad[i, :s_i] = req.reference.wrist_quat_wxyz_ref
            finger_q_pad[i, :s_i] = req.reference.finger_qpos_ref
            phase_pad[i, :s_i] = req.reference.phase_id
            snp_i = compute_steps_to_next_phase(req.reference.phase_id)
            steps_next_ph_pad[i, :s_i] = snp_i
            exp_i = compute_expected_object_trajectory(req.reference)
            exp_obj_pad[i, :s_i] = exp_i
            if s_i < max_s:
                wrist_pos_pad[i, s_i:] = req.reference.wrist_pos_ref[-1]
                wrist_quat_pad[i, s_i:] = req.reference.wrist_quat_wxyz_ref[-1]
                finger_q_pad[i, s_i:] = req.reference.finger_qpos_ref[-1]
                phase_pad[i, s_i:] = req.reference.phase_id[-1]
                steps_next_ph_pad[i, s_i:] = snp_i[-1]
                exp_obj_pad[i, s_i:] = exp_i[-1]
            obj_init_poses[i] = req.reference.object_initial_pose.astype(np.float32)
            obj_goal_poses[i] = req.reference.object_goal_pose[:3].astype(np.float32)

        sim.reset()
        scene.reset()

        obj_ent.data.write_root_pose(torch.tensor(obj_init_poses, device=dev, dtype=torch.float32))
        obj_ent.data.write_root_velocity(torch.zeros((n_envs, 6), device=dev, dtype=torch.float32))

        init_wrist_pose = np.concatenate([wrist_pos_pad[:, 0, :], wrist_quat_pad[:, 0, :]], axis=-1)
        robot.data.write_root_pose(torch.tensor(init_wrist_pose, device=dev, dtype=torch.float32))
        robot.data.write_root_velocity(torch.zeros((n_envs, 6), device=dev, dtype=torch.float32))

        init_q21_canon = np.stack([active_to_all_21_qpos(finger_q_pad[i, 0]) for i in range(n_envs)], axis=0)
        init_q21_ent = torch.tensor(init_q21_canon[:, canon_to_ent], device=dev, dtype=torch.float32)
        robot.data.write_joint_state(init_q21_ent, torch.zeros_like(init_q21_ent))
        robot.data.write_ctrl(torch.tensor(finger_q_pad[:, 0, :], device=dev, dtype=torch.float32))

        sim.data.mocap_pos[:, mocap_id] = torch.tensor(wrist_pos_pad[:, 0, :], device=dev, dtype=torch.float32)
        sim.data.mocap_quat[:, mocap_id] = torch.tensor(wrist_quat_pad[:, 0, :], device=dev, dtype=torch.float32)
        sim.forward()
        scene.update(dt=0.0)

        wrist_pos_t = torch.tensor(wrist_pos_pad, device=dev, dtype=torch.float32)
        wrist_quat_t = torch.tensor(wrist_quat_pad, device=dev, dtype=torch.float32)
        finger_q_t = torch.tensor(finger_q_pad, device=dev, dtype=torch.float32)
        phase_t = torch.tensor(phase_pad, device=dev, dtype=torch.long)
        steps_next_ph_t = torch.tensor(steps_next_ph_pad, device=dev, dtype=torch.float32)
        exp_obj_t = torch.tensor(exp_obj_pad, device=dev, dtype=torch.float32)
        obj_init_pos_t = torch.tensor(obj_init_poses[:, :3], device=dev, dtype=torch.float32)
        obj_goal_pos_t = torch.tensor(obj_goal_poses, device=dev, dtype=torch.float32)
        lengths_t = torch.tensor(lengths, device=dev, dtype=torch.long)
        env_ar = torch.arange(n_envs, device=dev, dtype=torch.long)
        k_offsets_v2 = torch.tensor([1, 3, 6, 12], device=dev, dtype=torch.long)
        q16_low = torch.tensor(ACTIVE_JOINT_LOWER, device=dev, dtype=torch.float32)
        q16_high = torch.tensor(ACTIVE_JOINT_UPPER, device=dev, dtype=torch.float32)
        obj_mass_t = torch.full((n_envs,), obj.mass_kg, device=dev, dtype=torch.float32)
        obj_scale_t = torch.tensor(obj.scale, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_envs, 3)
        if obs_version in ("v3_dexx_geom", "v4_force619"):
            surf_np, bps_np, obb_np = compute_object_geometry_features(obj)
            obj_surf_t = torch.tensor(surf_np, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_envs, -1, -1)
            obj_bps_t = torch.tensor(bps_np, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_envs, -1)
            obj_obb_t = torch.tensor(obb_np, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_envs, -1)
        else:
            obj_surf_t = obj_bps_t = obj_obb_t = None

        rec_state_keys = (
            "hand_joint_pos",
            "hand_joint_vel",
            "wrist_pos",
            "wrist_quat_wxyz",
            "wrist_lin_vel",
            "wrist_ang_vel",
            "body_pos",
            "body_quat_wxyz",
            "object_pos",
            "object_quat_wxyz",
            "object_lin_vel_w",
            "object_ang_vel_w",
            "qfrc_actuator",
            "qfrc_constraint",
            "qfrc_bias",
            "qfrc_passive",
            "wrist_wrench_constraint",
            "tactile_pad_obj_force_w",
            "tactile_pad_net_force_w",
            "tactile_pad_contact_pos",
            "tactile_pad_contact_valid",
            "tactile_finger_obj_force_w",
        )
        if self.cfg.include_619:
            rec_state_keys += ("tactile_619_obj_normal", "tactile_619_net_normal")

        state_buf: dict[str, list[np.ndarray]] = {k: [] for k in rec_state_keys}
        act_buf: dict[str, list[np.ndarray]] = {
            "action_policy": [],
            "action_wrist_target_pos": [],
            "action_wrist_target_quat_wxyz": [],
            "action_finger_target_pos": [],
            "ctrl_applied": [],
            "actuator_force": [],
        }

        prev_action = torch.zeros((n_envs, 22), device=dev, dtype=torch.float32)
        smoothed_action = torch.zeros((n_envs, 22), device=dev, dtype=torch.float32)
        tabletop_offset = torch.zeros_like(wrist_pos_t[:, 0])
        transfer_start = (phase_t == PHASE_TO_ID["transfer"]).long().argmax(dim=1)
        transfer_span = (torch.tensor(lengths, device=dev) - 1 - transfer_start).clamp_min(1)
        transfer_present = (phase_t == PHASE_TO_ID["transfer"]).any(dim=1)

        def _capture(k_step: int) -> TensorDict:
            tf = extract_tactile_and_forces(scene, sim, robot, include_619=self.cfg.include_619)
            h_q = robot.data.joint_pos[:, ent_to_canon]
            h_dq = robot.data.joint_vel[:, ent_to_canon]
            r_pose = robot.data.root_link_pose_w
            r_vel = robot.data.root_link_vel_w
            b_pose = robot.data.body_link_pose_w
            o_pose = obj_ent.data.root_link_pose_w
            o_vel = obj_ent.data.root_link_vel_w
            tip_pos_w = robot.data.site_pose_w[:, tip_site_indices, :3]

            state_buf["hand_joint_pos"].append(h_q.cpu().numpy().astype(np.float32))
            state_buf["hand_joint_vel"].append(h_dq.cpu().numpy().astype(np.float32))
            state_buf["wrist_pos"].append(r_pose[:, :3].cpu().numpy().astype(np.float32))
            state_buf["wrist_quat_wxyz"].append(r_pose[:, 3:7].cpu().numpy().astype(np.float32))
            state_buf["wrist_lin_vel"].append(r_vel[:, :3].cpu().numpy().astype(np.float32))
            state_buf["wrist_ang_vel"].append(r_vel[:, 3:6].cpu().numpy().astype(np.float32))
            state_buf["body_pos"].append(b_pose[:, :, :3].cpu().numpy().astype(np.float32))
            state_buf["body_quat_wxyz"].append(b_pose[:, :, 3:7].cpu().numpy().astype(np.float32))
            state_buf["object_pos"].append(o_pose[:, :3].cpu().numpy().astype(np.float32))
            state_buf["object_quat_wxyz"].append(o_pose[:, 3:7].cpu().numpy().astype(np.float32))
            state_buf["object_lin_vel_w"].append(o_vel[:, :3].cpu().numpy().astype(np.float32))
            state_buf["object_ang_vel_w"].append(o_vel[:, 3:6].cpu().numpy().astype(np.float32))

            for key in (
                "qfrc_actuator",
                "qfrc_constraint",
                "qfrc_bias",
                "qfrc_passive",
                "wrist_wrench_constraint",
                "tactile_pad_obj_force_w",
                "tactile_pad_net_force_w",
                "tactile_pad_contact_pos",
                "tactile_pad_contact_valid",
                "tactile_finger_obj_force_w",
            ):
                arr = tf[key].cpu().numpy()
                state_buf[key].append(arr if arr.dtype == np.bool_ else arr.astype(np.float32))
            if self.cfg.include_619:
                state_buf["tactile_619_obj_normal"].append(
                    tf["tactile_619_obj_normal"].cpu().numpy().astype(np.float32)
                )
                state_buf["tactile_619_net_normal"].append(
                    tf["tactile_619_net_normal"].cpu().numpy().astype(np.float32)
                )

            qfrc_hand = tf["qfrc_actuator"][:, 6:][:, ent_to_canon]
            if obs_version in ("v2_local_priv", "v3_dexx_geom", "v4_force619"):
                t_curr_t = torch.minimum(torch.full((n_envs,), k_step, device=dev, dtype=torch.long), lengths_t - 1)
                t_next_t = torch.minimum(t_curr_t + 1, lengths_t - 1)
                t_fut_t = torch.minimum(
                    t_curr_t.unsqueeze(1) + k_offsets_v2.unsqueeze(0),
                    (lengths_t - 1).unsqueeze(1),
                )
                region_force_mag = compute_region_force_mags_torch(
                    tf["tactile_pad_obj_force_w"], palm_pad_col, finger_pad_cols
                )
                v2_kwargs = dict(
                    hand_q_21=h_q,
                    hand_dq_21=h_dq,
                    wrist_pos=r_pose[:, :3],
                    wrist_quat=r_pose[:, 3:7],
                    wrist_lin_vel=r_vel[:, :3],
                    wrist_ang_vel=r_vel[:, 3:6],
                    tip_pos_w=tip_pos_w,
                    obj_pos=o_pose[:, :3],
                    obj_quat=o_pose[:, 3:7],
                    obj_lin_vel=o_vel[:, :3],
                    obj_ang_vel=o_vel[:, 3:6],
                    pad_obj_force_w=tf["tactile_pad_obj_force_w"],
                    finger_obj_force_w=tf["tactile_finger_obj_force_w"],
                    prev_action=prev_action,
                    smoothed_action=smoothed_action,
                    phase_id=phase_t[env_ar, t_curr_t],
                    step_t=t_curr_t,
                    ref_len=lengths_t,
                    steps_to_next_phase=steps_next_ph_t[env_ar, t_curr_t],
                    ref_wrist_pos_curr=wrist_pos_t[env_ar, t_curr_t],
                    ref_wrist_quat_curr=wrist_quat_t[env_ar, t_curr_t],
                    ref_wrist_pos_next=wrist_pos_t[env_ar, t_next_t],
                    ref_wrist_quat_next=wrist_quat_t[env_ar, t_next_t],
                    ref_finger_q_next=finger_q_t[env_ar, t_next_t],
                    expected_obj_pos_next=exp_obj_t[env_ar, t_next_t],
                    obj_init_pos=obj_init_pos_t,
                    obj_goal_pos=obj_goal_pos_t,
                    active_16_indices=active_16_in_canon,
                    future_wrist_pos=wrist_pos_t[env_ar.unsqueeze(1), t_fut_t],
                    future_finger_q=finger_q_t[env_ar.unsqueeze(1), t_fut_t],
                    future_exp_obj_pos=exp_obj_t[env_ar.unsqueeze(1), t_fut_t],
                    region_force_mag=region_force_mag,
                    obj_mass_kg=obj_mass_t,
                    obj_scale=obj_scale_t,
                    qfrc_actuator_hand=qfrc_hand,
                    wrist_wrench=tf["wrist_wrench_constraint"],
                    contact_force_thresh_n=self.cfg.criteria.contact_force_thresh_n,
                )
                if obs_version in ("v3_dexx_geom", "v4_force619"):
                    assert obj_surf_t is not None and obj_bps_t is not None and obj_obb_t is not None
                    tip_surf_dist, tip_to_surf_local = compute_tip_to_surface_torch(
                        tip_pos_w, o_pose[:, :3], o_pose[:, 3:7], r_pose[:, 3:7], obj_surf_t
                    )
                    return build_tracking_observations_v3(
                        force619=tf["tactile_619_obj_normal"] if obs_version == "v4_force619" else None,
                        bps_feat=obj_bps_t,
                        obb_extents=obj_obb_t,
                        tip_surf_dist=tip_surf_dist,
                        tip_to_surf_local=tip_to_surf_local,
                        **v2_kwargs,
                    )
                return build_tracking_observations_v2(**v2_kwargs)

            k_next = min(k_step + 1, max_s - 1)
            k_fut = [min(k_step + off, max_s - 1) for off in (1, 3, 6, 10)]
            return build_tracking_observations(
                hand_q_21=h_q,
                hand_dq_21=h_dq,
                wrist_pos=r_pose[:, :3],
                wrist_quat=r_pose[:, 3:7],
                wrist_lin_vel=r_vel[:, :3],
                wrist_ang_vel=r_vel[:, 3:6],
                tip_pos_w=tip_pos_w,
                obj_pos=o_pose[:, :3],
                obj_quat=o_pose[:, 3:7],
                obj_lin_vel=o_vel[:, :3],
                obj_ang_vel=o_vel[:, 3:6],
                pad_obj_force_w=tf["tactile_pad_obj_force_w"],
                finger_obj_force_w=tf["tactile_finger_obj_force_w"],
                prev_action=prev_action,
                phase_id=phase_t[:, k_step],
                ref_wrist_pos_curr=wrist_pos_t[:, k_step],
                ref_wrist_quat_curr=wrist_quat_t[:, k_step],
                ref_wrist_pos_next=wrist_pos_t[:, k_next],
                ref_wrist_quat_next=wrist_quat_t[:, k_next],
                ref_finger_q_next=finger_q_t[:, k_next],
                expected_obj_pos_next=exp_obj_t[:, k_next],
                active_16_indices=active_16_in_canon,
                future_wrist_pos=wrist_pos_t[:, k_fut],
                future_finger_q=finger_q_t[:, k_fut],
                obj_mass_kg=obj_mass_t,
                obj_scale=obj_scale_t,
                qfrc_actuator_hand=qfrc_hand,
                wrist_wrench=tf["wrist_wrench_constraint"],
            )

        with torch.inference_mode():
            obs_td = _capture(0)
            for k in range(max_t):
                if self.cfg.zero_residual or self._actor is None:
                    raw_act = torch.zeros((n_envs, 22), device=dev, dtype=torch.float32)
                else:
                    raw_act = self._actor(obs_td, stochastic_output=False).clamp(-1.0, 1.0)
                    if self._is_moe and self._routing_acc is not None:
                        rw = self._actor.last_router_weights
                        eo = self._actor.last_expert_outputs
                        k_cnt = eo.shape[1]
                        ent = -(rw * torch.log(rw.clamp_min(1e-8))).sum(dim=-1)
                        if k_cnt >= 2:
                            pdists = torch.cdist(eo, eo)
                            iu = torch.triu_indices(k_cnt, k_cnt, offset=1, device=dev)
                            pdist = pdists[:, iu[0], iu[1]].mean(dim=-1)
                        else:
                            pdist = torch.zeros((n_envs,), device=dev)
                        argmax_k = rw.argmax(dim=-1)
                        rw_np = rw.detach().cpu().numpy()
                        ent_np = ent.detach().cpu().numpy()
                        pdist_np = pdist.detach().cpu().numpy()
                        arg_np = argmax_k.detach().cpu().numpy()
                        for env_i in range(n_envs):
                            if k >= lengths[env_i] - 1:
                                continue
                            w_i = rw_np[env_i]
                            e_i = float(ent_np[env_i])
                            p_i = float(pdist_np[env_i])
                            a_i = int(arg_np[env_i])
                            self._routing_acc["steps"] += 1
                            self._routing_acc["entropy_sum"] += e_i
                            self._routing_acc["pairwise_dist_sum"] += p_i
                            for k_j in range(k_cnt):
                                self._routing_acc["weight_sum"][k_j] += float(w_i[k_j])
                            self._routing_acc["argmax_counts"][a_i] += 1
                            gtype = chunk[env_i].grasp.grasp_type
                            g_bucket = self._routing_acc["by_grasp_type"].setdefault(
                                gtype,
                                {
                                    "steps": 0,
                                    "entropy_sum": 0.0,
                                    "pairwise_dist_sum": 0.0,
                                    "weight_sum": [0.0] * k_cnt,
                                    "argmax_counts": [0] * k_cnt,
                                },
                            )
                            g_bucket["steps"] += 1
                            g_bucket["entropy_sum"] += e_i
                            g_bucket["pairwise_dist_sum"] += p_i
                            for k_j in range(k_cnt):
                                g_bucket["weight_sum"][k_j] += float(w_i[k_j])
                            g_bucket["argmax_counts"][a_i] += 1
                phase_next = phase_t[:, k + 1]
                raw_act = restrict_residual(raw_act, phase_next, self.residual_mode)
                smoothed_action = restrict_residual(smoothed_action, phase_next, self.residual_mode)
                control_action = raw_act
                if self.cfg.approach_residual_gain != 1.0:
                    approaching = phase_t[:, k + 1] <= PHASE_TO_ID["pregrasp"]
                    control_gain = torch.where(approaching, self.cfg.approach_residual_gain, 1.0)
                    control_action = raw_act * control_gain[:, None]
                wrist_reference = wrist_pos_t[:, k + 1]
                if self.cfg.track_tabletop_displacement:
                    phase = phase_t[:, k + 1]
                    # Follow small XY pose corrections before squeeze. Freeze the
                    # offset as the grip forms so it cannot amplify lift motion.
                    displacement = obj_ent.data.root_link_pose_w[:, :2] - exp_obj_t[:, 0, :2]
                    magnitude = torch.linalg.vector_norm(displacement, dim=1, keepdim=True)
                    bounded = displacement * (0.012 / magnitude.clamp_min(0.012))
                    update = phase <= PHASE_TO_ID["close"]
                    tabletop_offset[:, :2] = torch.where(
                        update[:, None], 0.8 * tabletop_offset[:, :2] + 0.2 * bounded, tabletop_offset[:, :2]
                    )
                    transfer_progress = ((k + 1 - transfer_start) / transfer_span).clamp(0.0, 1.0)
                    fade = 1.0 - torch.where(transfer_present, transfer_progress, 0.0)
                    wrist_reference = wrist_reference + tabletop_offset * fade[:, None]
                cmd_pos, cmd_quat, cmd_q16, smoothed_action = apply_residual_action(
                    control_action,
                    smoothed_action,
                    wrist_reference,
                    wrist_quat_t[:, k + 1],
                    finger_q_t[:, k + 1],
                    q16_low,
                    q16_high,
                    self._action_spec,
                )
                if self.residual_mode in ("finger", "contact"):
                    cmd_quat = wrist_quat_t[:, k + 1]
                prev_action = raw_act.clone()

                act_buf["action_policy"].append(control_action.cpu().numpy().astype(np.float32))
                act_buf["action_wrist_target_pos"].append(cmd_pos.cpu().numpy().astype(np.float32))
                act_buf["action_wrist_target_quat_wxyz"].append(
                    cmd_quat.cpu().numpy().astype(np.float32)
                )
                act_buf["action_finger_target_pos"].append(cmd_q16.cpu().numpy().astype(np.float32))

                sim.data.mocap_pos[:, mocap_id] = cmd_pos
                sim.data.mocap_quat[:, mocap_id] = cmd_quat
                robot.data.write_ctrl(cmd_q16)
                for _ in range(decimation):
                    sim.step()
                scene.update(dt=decimation * self.cfg.physics_dt)

                act_buf["ctrl_applied"].append(
                    sim.data.ctrl[:, robot.indexing.ctrl_ids].cpu().numpy().astype(np.float32)
                )
                act_buf["actuator_force"].append(
                    sim.data.actuator_force[:, robot.indexing.ctrl_ids].cpu().numpy().astype(np.float32)
                )
                obs_td = _capture(k + 1)

        stacked_state = {k: np.swapaxes(np.stack(v, axis=0), 0, 1) for k, v in state_buf.items()}
        stacked_act = {k: np.swapaxes(np.stack(v, axis=0), 0, 1) for k, v in act_buf.items()}

        results: list[ExecutionResult] = []
        for i, req in enumerate(chunk):
            s_i = req.reference.num_states
            t_i = req.reference.num_actions
            ep_arrays: dict[str, np.ndarray] = {
                k: arr[i, :s_i].copy() for k, arr in stacked_state.items()
            }
            for k, arr in stacked_act.items():
                ep_arrays[k] = arr[i, :t_i].copy()

            ep_arrays["joint_pos"] = np.concatenate(
                [ep_arrays["wrist_pos"], ep_arrays["wrist_quat_wxyz"], ep_arrays["hand_joint_pos"]],
                axis=-1,
            ).astype(np.float32)
            ep_arrays["joint_vel"] = np.concatenate(
                [ep_arrays["wrist_lin_vel"], ep_arrays["wrist_ang_vel"], ep_arrays["hand_joint_vel"]],
                axis=-1,
            ).astype(np.float32)

            ep_arrays["timestamps_s"] = req.reference.timestamps_s.astype(np.float64)
            ep_arrays["reference_frame"] = np.arange(s_i, dtype=np.int64)
            ep_arrays["phase_id"] = req.reference.phase_id.astype(np.int32)
            ep_arrays["object_mass_kg"] = np.array([obj.mass_kg], dtype=np.float32)
            ep_arrays["object_scale"] = np.asarray(obj.scale, dtype=np.float32)
            ep_arrays["object_friction"] = np.asarray(obj.friction, dtype=np.float32)
            ep_arrays["joint_names"] = np.asarray(ALL_HAND_JOINTS)
            ep_arrays["active_joint_names"] = np.asarray(ACTIVE_FINGER_JOINTS)
            ep_arrays["coupled_joint_names"] = np.asarray(COUPLED_FINGER_JOINTS)
            ep_arrays["body_names"] = np.asarray(body_names_clean)
            ep_arrays["tactile_pad_names"] = np.asarray(TACTILE_PAD_BODIES)
            ep_arrays["finger_names"] = np.asarray(FINGER_NAMES)
            if taxel_619_names:
                ep_arrays["tactile_619_names"] = np.asarray(taxel_619_names)

            metrics = compute_execution_metrics(
                phase_id=ep_arrays["phase_id"],
                obj_pos=ep_arrays["object_pos"],
                obj_quat_wxyz=ep_arrays["object_quat_wxyz"],
                wrist_pos=ep_arrays["wrist_pos"],
                pad_obj_force_w=ep_arrays["tactile_pad_obj_force_w"],
                tactile_619_obj=ep_arrays.get("tactile_619_obj_normal", np.zeros((0,), dtype=np.float32)),
                actuator_force=ep_arrays["actuator_force"],
                obj_goal_pose=req.reference.object_goal_pose,
                criteria=self.cfg.criteria,
            )
            results.append(
                ExecutionResult(
                    episode_id=req.episode_id,
                    ref_id=req.reference.ref_id,
                    grasp_id=req.grasp.grasp_id,
                    object_id=obj.object_id,
                    grasp_type=req.grasp.grasp_type,
                    executor_type="rl_teacher",
                    control_hz=control_hz,
                    physics_dt=self.cfg.physics_dt,
                    metrics=metrics,
                    arrays=ep_arrays,
                    metadata={"template_id": req.grasp.template_id},
                )
            )
        del scene, sim
        gc.collect()
        return results
