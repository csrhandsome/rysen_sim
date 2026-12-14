"""Unified SuperMimic (WorldModel + Imagination BPTT), GPU PPO, and Tactile Student Runner."""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ...common.metrics import ExperimentLogger
from ...common.tactile import extract_tactile_619_normal
from .actor import DeterministicActor, GaussianPPOActor
from .critic import Critic
from .dynamics import WorldModel
from .failure_head import FailureHead
from .imagination import imagine_and_update
from .losses import compute_wm_and_failure_losses
from .replay import ReplayBuffer
from .tactile_encoders import StudentActor, TactileEncoderMode
from .task_adapter import TaskAdapter


@dataclass
class SuperMimicTrainCfg:
    task: str = "pen-spin"
    algorithm: str = "supermimic"  # "supermimic", "ppo", or "distill"
    device: str = "cuda:0"
    seed: int = 42
    max_iterations: int = 4000
    log_interval: int = 25
    save_interval: int = 500
    logger: str = "none"  # "none", "tensorboard", "swanlab"
    log_dir: str = "logs/supermimic"
    checkpoint: str | None = None
    teacher_checkpoint: str | None = None
    goal_mode: str = "so3"
    disable_dr: bool = False

    # SuperMimic World-Model + Imagination hyperparameters
    buffer_steps: int = 512
    warmup_steps: int = 32
    utd: float = 0.5
    wm_only_iters: int = 200
    critic_warmup_iters: int = 30
    failure_warmup_iters: int = 150
    wm_window: int = 6
    wm_batch: int = 1024
    wm_batches: int = 8
    wm_hidden: tuple[int, ...] = (512, 512, 512)
    wm_failure_frac: float = 0.25
    wm_failure_horizon: int = 12
    pi_batch: int = 1024
    horizon: int = 4
    max_horizon: int = 8
    horizon_ramp_iters: int = 800
    critic_hidden: tuple[int, ...] = (512, 512, 256)
    actor_hidden: tuple[int, ...] = (256, 256, 128)
    critic_epochs: int = 4
    critic_minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    wm_lr: float = 3e-4
    actor_lr: float = 2e-4
    action_noise: float = 0.10
    failure_head: bool = True
    failure_clip: float = 0.1
    holdout_fraction: float = 0.1
    amp: bool = True

    # PPO baseline hyperparameters
    ppo_rollout_steps: int = 24
    ppo_epochs: int = 5
    ppo_minibatches: int = 8
    ppo_clip: float = 0.2
    ppo_entropy: float = 0.003
    ppo_value_coef: float = 0.5
    ppo_lr: float = 3e-4
    ppo_init_std: float = 0.35
    ppo_std_min: float = 0.03
    ppo_std_max: float = 1.0
    ppo_gamma: float = 0.99
    ppo_lam: float = 0.95

    # Section 7.4 Tactile Encoder Distillation hyperparameters
    tactile_mode: TactileEncoderMode = "none"  # "none" (Baseline), "mlp" (Exp 1), "cnn" (Exp 2)
    tactile_history: int = 1
    tactile_embed_dim: int = 64
    tactile_sensor_name: str = "tactile_619_obj"
    distill_rollout_steps: int = 16
    distill_epochs: int = 4
    distill_minibatches: int = 8
    distill_lr: float = 3e-4
    dagger_beta_start: float = 0.8
    dagger_beta_end: float = 0.0


class SuperMimicRunner:
    """Runs SuperMimic World-Model training, fast GPU PPO, or Frozen-WM/Teacher Student distillation."""

    def __init__(
        self,
        env,
        adapter: TaskAdapter,
        cfg: SuperMimicTrainCfg,
        log_dir: Path | None = None,
    ) -> None:
        self.env = env
        self.adapter = adapter
        self.cfg = cfg
        self.device = torch.device(env.device)
        self.log_dir = Path(log_dir or cfg.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        obs_dict, _ = env.reset()
        self.obs = obs_dict["policy"]
        self.obs_dim = self.obs.shape[-1]

        self.adapter.refresh_frame()
        init_ctx = self.adapter.failure_context(
            self.adapter.state(),
            self.adapter.memory(),
            self.adapter.auxiliary(),
            self.adapter.context(),
        )
        self.critic_obs_dim = self.adapter.critic_observation(init_ctx).shape[-1]

        self.actor: nn.Module
        self.critic: nn.Module
        self.wm = WorldModel(self.adapter, hidden=cfg.wm_hidden, amp=cfg.amp).to(self.device)
        self.fail_head = FailureHead(self.adapter.state_dim, self.adapter.context_dim).to(self.device)
        self.student: StudentActor | None = None

        if cfg.algorithm == "ppo":
            self.actor = GaussianPPOActor(
                self.obs_dim,
                self.adapter.action_dim,
                hidden=cfg.actor_hidden,
                init_std=cfg.ppo_init_std,
                std_range=(cfg.ppo_std_min, cfg.ppo_std_max),
            ).to(self.device)
            real_critic_dim = env.observation_manager.compute(update_history=False)["critic"].shape[-1]
            self.critic = Critic(real_critic_dim, hidden=cfg.critic_hidden, amp=False, empirical_norm=True).to(self.device)
            self.optimizers = {
                "ppo": torch.optim.Adam(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    lr=cfg.ppo_lr,
                )
            }
            self.env.cfg.auto_reset = True
        elif cfg.algorithm == "supermimic":
            self.actor = DeterministicActor(
                self.obs_dim, self.adapter.action_dim, hidden=cfg.actor_hidden
            ).to(self.device)
            self.critic = Critic(
                self.critic_obs_dim, hidden=cfg.critic_hidden, amp=cfg.amp, layer_norm=True, clip_obs=10.0
            ).to(self.device)
            self.critic_target = copy.deepcopy(self.critic).eval()
            self.critic_target.requires_grad_(False)
            self.optimizers = {
                "wm": torch.optim.AdamW(self.wm.parameters(), lr=cfg.wm_lr, weight_decay=1e-4),
                "fail_head": torch.optim.Adam(self.fail_head.parameters(), lr=cfg.lr),
                "actor": torch.optim.AdamW(self.actor.parameters(), lr=cfg.actor_lr, betas=(0.9, 0.95)),
                "critic": torch.optim.AdamW(self.critic.parameters(), lr=cfg.lr, weight_decay=1e-4),
            }
            self.adapter.attach_capture()
            self.env.cfg.auto_reset = False
            self.buffer = ReplayBuffer(cfg.buffer_steps, env.num_envs, self.device, cfg.holdout_fraction)
        elif cfg.algorithm == "distill":
            if not cfg.teacher_checkpoint:
                raise ValueError("distill mode requires --teacher-checkpoint")
            self.actor = DeterministicActor(self.obs_dim, self.adapter.action_dim, hidden=cfg.actor_hidden).to(self.device)
            self.critic = Critic(self.critic_obs_dim, hidden=cfg.critic_hidden, amp=cfg.amp).to(self.device)
            self._load_frozen_teacher_and_wm(cfg.teacher_checkpoint)
            self.student = StudentActor(
                self.obs_dim,
                self.adapter.action_dim,
                encoder_mode=cfg.tactile_mode,
                tactile_history=cfg.tactile_history,
                tactile_embed_dim=cfg.tactile_embed_dim,
                hidden=cfg.actor_hidden,
            ).to(self.device)
            self.optimizers = {
                "student": torch.optim.AdamW(self.student.parameters(), lr=cfg.distill_lr, weight_decay=1e-4)
            }
            self.env.cfg.auto_reset = True
        else:
            raise ValueError(f"Unknown algorithm: {cfg.algorithm!r}")

        self.logger = ExperimentLogger(
            cfg.logger,
            log_dir=self.log_dir,
            run_name=f"{cfg.task}-{cfg.algorithm}-{self.log_dir.name}",
            config=asdict(cfg),
        )
        self.iteration = 0
        self.sim_steps = 0
        self.best_score = -float("inf")
        if cfg.checkpoint:
            self.load(cfg.checkpoint)

        (self.log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    def _load_frozen_teacher_and_wm(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        ckpt_cfg = ckpt.get("config", {})
        if "actor_hidden" in ckpt_cfg and tuple(ckpt_cfg["actor_hidden"]) != tuple(self.cfg.actor_hidden):
            self.actor = DeterministicActor(
                self.obs_dim, self.adapter.action_dim, hidden=tuple(ckpt_cfg["actor_hidden"])
            ).to(self.device)
        if "wm_hidden" in ckpt_cfg and tuple(ckpt_cfg["wm_hidden"]) != tuple(self.cfg.wm_hidden):
            self.wm = WorldModel(
                self.adapter, hidden=tuple(ckpt_cfg["wm_hidden"]), amp=self.cfg.amp
            ).to(self.device)

        modules = ckpt["modules"]
        if "actor" in modules:
            actor_state = modules["actor"]
            # Handle both DeterministicActor and GaussianPPOActor teacher checkpoints.
            bias_tensors = [v for k, v in actor_state.items() if k.endswith(".bias") and k.startswith("net.")]
            is_gaussian = bool(bias_tensors) and bias_tensors[-1].numel() == 2 * self.adapter.action_dim
            if is_gaussian:
                # Keep Gaussian teacher and query its deterministic mean.
                g_actor = GaussianPPOActor(
                    self.obs_dim,
                    self.adapter.action_dim,
                    hidden=tuple(ckpt_cfg.get("actor_hidden", self.cfg.actor_hidden)),
                    init_std=self.cfg.ppo_init_std,
                    std_range=(self.cfg.ppo_std_min, self.cfg.ppo_std_max),
                ).to(self.device)
                g_actor.load_state_dict(actor_state)
                self.actor = g_actor
            else:
                self.actor.load_state_dict(actor_state)
        if "wm" in modules:
            self.wm.load_state_dict(modules["wm"])
        if "fail_head" in modules:
            self.fail_head.load_state_dict(modules["fail_head"])
        for mod in (self.actor, self.wm, self.fail_head):
            mod.eval()
            mod.requires_grad_(False)

    def _active_eval_actor(self) -> nn.Module:
        if self.student is not None:
            return self.student
        if isinstance(self.actor, GaussianPPOActor):
            return self.actor
        return self.actor

    def save(self, path: Path | str, *, extra: dict[str, Any] | None = None) -> None:
        modules: dict[str, Any] = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "wm": self.wm.state_dict(),
            "fail_head": self.fail_head.state_dict(),
        }
        if self.student is not None:
            modules["student"] = self.student.state_dict()
        payload = {
            "format_version": 5,
            "task": self.cfg.task,
            "algorithm": self.cfg.algorithm,
            "tactile_mode": self.cfg.tactile_mode,
            "iteration": self.iteration,
            "sim_steps": self.sim_steps,
            "obs_dim": self.obs_dim,
            "action_dim": self.adapter.action_dim,
            "config": asdict(self.cfg),
            "modules": modules,
            "extra": extra or {},
        }
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        modules = ckpt["modules"]
        if "actor" in modules:
            self.actor.load_state_dict(modules["actor"])
        if "critic" in modules and modules["critic"]:
            try:
                self.critic.load_state_dict(modules["critic"])
                if hasattr(self, "critic_target"):
                    self.critic_target.load_state_dict(self.critic.state_dict())
            except RuntimeError:
                pass
        if "wm" in modules:
            try:
                self.wm.load_state_dict(modules["wm"])
            except RuntimeError:
                pass
        if "fail_head" in modules:
            try:
                self.fail_head.load_state_dict(modules["fail_head"])
            except RuntimeError:
                pass
        if self.student is not None and "student" in modules:
            self.student.load_state_dict(modules["student"])
        self.iteration = int(ckpt.get("iteration", 0))
        self.sim_steps = int(ckpt.get("sim_steps", 0))

    def _collect_supermimic(self, steps: int) -> dict[str, float]:
        rewards, drops, parities = [], [], []
        for _ in range(steps):
            self.adapter.refresh_frame()
            x = self.adapter.state()
            m = self.adapter.memory()
            aux = self.adapter.auxiliary()
            xi = self.adapter.context()

            with torch.no_grad():
                finite_obs = torch.isfinite(self.obs).all(dim=-1)
                if finite_obs.any():
                    self.actor.norm.update(self.obs[finite_obs])
                noise = self.cfg.action_noise * torch.randn(
                    (self.env.num_envs, self.adapter.action_dim), device=self.device
                )
                action = (self.actor(self.obs) + noise).clamp(-1.0, 1.0)

            obs_dict, reward, terminated, truncated, _ = self.env.step(action)
            cap = self.adapter.reward_snapshot
            ctrl_state = self.env.action_manager.get_term("joint_pos").processed_action.clone()
            u = self.adapter.executed_target()
            next_x = self.adapter.state()

            valid = (
                (~cap["nan"])
                & torch.isfinite(x).all(-1)
                & torch.isfinite(cap["physics"]).all(-1)
                & torch.isfinite(next_x).all(-1)
                & torch.isfinite(u).all(-1)
                & torch.isfinite(self.obs).all(-1)
            )
            train_valid = valid.clone()
            train_valid[self.buffer.train_end :] = False
            if train_valid.any():
                dyn = self.adapter.dynamics_features(
                    x[train_valid], xi[train_valid], self.adapter.disturbance(aux[train_valid])
                )
                self.wm.norm.update(self.wm.inputs(dyn, u[train_valid]))
                self.wm.delta_norm.update(self.adapter.difference(x[train_valid], cap["physics"][train_valid]))
                sel_m = {k: v[train_valid] for k, v in m.items()}
                _, next_aux_c, _ = self.adapter.rewards(
                    cap["physics"][train_valid],
                    sel_m,
                    action[train_valid],
                    ctrl_state[train_valid],
                    cap["contact"][train_valid],
                    cap["torque"][train_valid],
                    soft=True,
                )
                next_m = self.adapter.advance_memory(
                    cap["physics"][train_valid],
                    sel_m,
                    action[train_valid],
                    ctrl_state[train_valid],
                    next_aux_c,
                    soft=True,
                )
                next_ctx = self.adapter.failure_context(
                    cap["physics"][train_valid], next_m, aux[train_valid], xi[train_valid]
                )
                self.fail_head.norm.update(self.fail_head.features(cap["physics"][train_valid], next_ctx))

            done = terminated | truncated
            self.buffer.add(
                {
                    "x": x,
                    "x1": cap["physics"],
                    "push": next_x - cap["physics"],
                    "u": u,
                    "c": ctrl_state,
                    "action": action,
                    "m": self.adapter.flatten_memory(m),
                    "obs": self.obs,
                    "aux": aux,
                    "contact": cap["contact"],
                    "torque": cap["torque"],
                    "reward": reward,
                    "done": done,
                    "terminated": terminated & (~cap["nan"]),
                    "valid": valid,
                }
            )
            rewards.append(float(reward.mean().item()))
            drops.append(float(cap["drop"].float().mean().item()))
            if valid.any():
                sel_all_m = {k: v[valid] for k, v in m.items()}
                an_rew, _, _ = self.adapter.rewards(
                    cap["physics"][valid],
                    sel_all_m,
                    action[valid],
                    ctrl_state[valid],
                    cap["contact"][valid],
                    cap["torque"][valid],
                    soft=False,
                )
                parities.append(float((an_rew - cap["reward"][valid]).abs().mean().item()))

            self.obs = obs_dict["policy"]
            self.adapter.refresh_frame()
            done_ids = done.nonzero(as_tuple=False).flatten()
            if done_ids.numel():
                post, _ = self.env.reset(env_ids=done_ids)
                self.obs = torch.where(done[:, None], post["policy"], self.obs)
                self.adapter.refresh_frame()
            self.sim_steps += self.env.num_envs

        return {
            "rollout/reward": sum(rewards) / max(len(rewards), 1),
            "rollout/drop_rate": sum(drops) / max(len(drops), 1),
            "rollout/reward_parity": sum(parities) / max(len(parities), 1),
        }

    def _run_supermimic(self) -> None:
        c = self.cfg
        self._collect_supermimic(c.warmup_steps)
        collect_accum = 0.0
        t0 = time.perf_counter()

        while self.iteration < c.max_iterations:
            self.iteration += 1
            collect_accum += 1.0 / max(c.utd, 1e-6)
            n_collect = int(collect_accum)
            collect_accum -= n_collect
            rollout_stats = self._collect_supermimic(n_collect) if n_collect > 0 else {}

            wm_stats: dict[str, float] = {}
            for _ in range(c.wm_batches):
                batch = self.buffer.sample(
                    c.wm_batch,
                    c.wm_window,
                    holdout=False,
                    failure_frac=c.wm_failure_frac,
                    failure_horizon=c.wm_failure_horizon,
                )
                sim_ctx = self.adapter.context()[batch["env"]]
                wm_loss, fail_loss, stats = compute_wm_and_failure_losses(
                    self.adapter, self.wm, self.fail_head, batch, sim_ctx
                )
                self.optimizers["wm"].zero_grad(set_to_none=True)
                wm_loss.backward()
                nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
                self.optimizers["wm"].step()

                self.optimizers["fail_head"].zero_grad(set_to_none=True)
                fail_loss.backward()
                nn.utils.clip_grad_norm_(self.fail_head.parameters(), 1.0)
                self.optimizers["fail_head"].step()
                wm_stats = stats

            imag_stats: dict[str, float] = {}
            if self.iteration > c.wm_only_iters:
                ramp = min(1.0, max(0.0, (self.iteration - c.wm_only_iters) / max(c.horizon_ramp_iters, 1)))
                horizon = int(round(c.horizon + (c.max_horizon - c.horizon) * ramp))
                # Draw eligible valid starts from buffer.
                rows = (
                    self.buffer.ptr - self.buffer.size + torch.arange(self.buffer.size, device=self.device)
                ) % self.buffer.capacity
                eligible = self.buffer.data["valid"][rows].nonzero(as_tuple=False)
                sel = eligible[torch.randint(len(eligible), (c.pi_batch,), device=self.device)]
                r_idx, e_idx = rows[sel[:, 0]], sel[:, 1]
                starts = {k: v[r_idx, e_idx] for k, v in self.buffer.data.items()}
                sim_ctx = self.adapter.context()[e_idx]
                bias = self.env.scene["robot"].data.encoder_bias[e_idx]
                use_fail = c.failure_head and (self.iteration >= c.wm_only_iters + c.failure_warmup_iters)
                update_actor = self.iteration > c.wm_only_iters + c.critic_warmup_iters
                imag_stats = imagine_and_update(
                    self.adapter,
                    self.wm,
                    self.fail_head,
                    self.actor,
                    self.critic,
                    self.optimizers["actor"],
                    self.optimizers["critic"],
                    starts,
                    sim_ctx,
                    bias,
                    horizon=horizon,
                    gamma=c.gamma,
                    lam=c.lam,
                    critic_epochs=c.critic_epochs,
                    critic_minibatches=c.critic_minibatches,
                    use_failure_head=use_fail,
                    failure_clip=c.failure_clip,
                    update_actor=update_actor,
                    critic_target=self.critic_target,
                )

            if self.iteration % c.log_interval == 0 or self.iteration == 1 or self.iteration == c.max_iterations:
                holdout_stats: dict[str, float] = {}
                if c.holdout_fraction > 0.0 and self.buffer.size >= c.wm_window:
                    with torch.no_grad():
                        h_batch = self.buffer.sample(
                            c.wm_batch,
                            c.wm_window,
                            holdout=True,
                            failure_frac=0.0,
                        )
                        h_ctx = self.adapter.context()[h_batch["env"]]
                        _, _, h_raw = compute_wm_and_failure_losses(
                            self.adapter, self.wm, self.fail_head, h_batch, h_ctx
                        )
                        holdout_stats = {f"holdout/{k}": v for k, v in h_raw.items()}
                merged = {**rollout_stats, **wm_stats, **holdout_stats, **imag_stats, "sim_steps": float(self.sim_steps)}
                self.logger.log(merged, step=self.iteration)
                elapsed = time.perf_counter() - t0
                print(
                    json.dumps({"iter": self.iteration, "wall_s": round(elapsed, 1), **{k: round(v, 5) for k, v in merged.items()}}),
                    flush=True,
                )
            if self.iteration % c.save_interval == 0 or self.iteration == c.max_iterations:
                self.save(self.log_dir / f"model_{self.iteration}.pt")
                self.save(self.log_dir / "model_latest.pt")
        self.save(self.log_dir / "model_final.pt")

    def _run_ppo(self) -> None:
        c = self.cfg
        n_envs = self.env.num_envs
        T = c.ppo_rollout_steps
        obs_dict, _ = self.env.reset()
        obs = obs_dict["policy"]
        c_obs = obs_dict["critic"]
        opt = self.optimizers["ppo"]
        scheduler = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=1.0, end_factor=0.25, total_iters=max(c.max_iterations, 1)
        )
        t0 = time.perf_counter()

        while self.iteration < c.max_iterations:
            self.iteration += 1
            obs_buf = torch.empty((T, n_envs, obs.shape[-1]), device=self.device)
            cobs_buf = torch.empty((T, n_envs, c_obs.shape[-1]), device=self.device)
            act_buf = torch.empty((T, n_envs, self.adapter.action_dim), device=self.device)
            logp_buf = torch.empty((T, n_envs), device=self.device)
            val_buf = torch.empty((T, n_envs), device=self.device)
            rew_buf = torch.empty((T, n_envs), device=self.device)
            done_buf = torch.empty((T, n_envs), device=self.device)
            term_buf = torch.empty((T, n_envs), device=self.device)

            ep_drops = 0
            ep_timeouts = 0
            ep_total = 0

            with torch.no_grad():
                for t in range(T):
                    self.actor.norm.update(obs)
                    self.critic.norm.update(c_obs)
                    dist = self.actor.distribution(obs)
                    action = dist.sample()
                    logp = dist.log_prob(action).sum(dim=-1)
                    val = self.critic(c_obs)

                    obs_buf[t] = obs
                    cobs_buf[t] = c_obs
                    act_buf[t] = action
                    logp_buf[t] = logp
                    val_buf[t] = val

                    next_dict, reward, terminated, truncated, _ = self.env.step(action)
                    rew_buf[t] = reward + c.ppo_gamma * val * truncated.float()
                    done = terminated | truncated
                    done_buf[t] = done.float()
                    term_buf[t] = terminated.float()
                    if done.any():
                        ep_drops += int(terminated.sum().item())
                        ep_timeouts += int((truncated & ~terminated).sum().item())
                        ep_total += int(done.sum().item())
                    obs = next_dict["policy"]
                    c_obs = next_dict["critic"]
                    self.sim_steps += n_envs

                next_val = self.critic(c_obs)
                adv_buf = torch.empty((T, n_envs), device=self.device)
                gae = torch.zeros(n_envs, device=self.device)
                for t in reversed(range(T)):
                    nv = next_val if t == T - 1 else val_buf[t + 1]
                    non_done = 1.0 - done_buf[t]
                    delta = rew_buf[t] + c.ppo_gamma * non_done * nv - val_buf[t]
                    gae = delta + c.ppo_gamma * c.ppo_lam * non_done * gae
                    adv_buf[t] = gae
                ret_buf = adv_buf + val_buf
                flat_adv = adv_buf.reshape(-1)
                flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std(unbiased=False) + 1e-8)

            flat_obs = obs_buf.reshape(-1, obs.shape[-1])
            flat_cobs = cobs_buf.reshape(-1, c_obs.shape[-1])
            flat_act = act_buf.reshape(-1, self.adapter.action_dim)
            flat_logp = logp_buf.reshape(-1)
            flat_ret = ret_buf.reshape(-1)

            mb_size = max(64, flat_obs.shape[0] // c.ppo_minibatches)
            p_losses, v_losses = [], []
            for _ in range(c.ppo_epochs):
                perm = torch.randperm(flat_obs.shape[0], device=self.device)
                for sl in perm.split(mb_size):
                    dist = self.actor.distribution(flat_obs[sl])
                    new_logp = dist.log_prob(flat_act[sl]).sum(dim=-1)
                    ratio = (new_logp - flat_logp[sl]).exp()
                    adv = flat_adv[sl]
                    surr1 = ratio * adv
                    surr2 = ratio.clamp(1.0 - c.ppo_clip, 1.0 + c.ppo_clip) * adv
                    p_loss = -torch.minimum(surr1, surr2).mean()
                    v_pred = self.critic(flat_cobs[sl])
                    v_loss = F.mse_loss(v_pred, flat_ret[sl])
                    ent = dist.entropy().sum(dim=-1).mean()
                    loss = p_loss + c.ppo_value_coef * v_loss - c.ppo_entropy * ent
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 1.0)
                    opt.step()
                    p_losses.append(float(p_loss.detach()))
                    v_losses.append(float(v_loss.detach()))
            scheduler.step()

            mean_rew = float(rew_buf.mean().item())
            drop_rate = ep_drops / max(ep_total, 1)
            timeout_rate = ep_timeouts / max(ep_total, 1)
            score = mean_rew - 2.0 * drop_rate
            if self.iteration > 5 and score >= self.best_score:
                self.best_score = score
                self.save(self.log_dir / "best.pt")

            if self.iteration % c.log_interval == 0 or self.iteration == 1 or self.iteration == c.max_iterations:
                stats = {
                    "rollout/reward": mean_rew,
                    "rollout/drop_rate": drop_rate,
                    "rollout/timeout_rate": timeout_rate,
                    "policy/loss": sum(p_losses) / max(len(p_losses), 1),
                    "critic/loss": sum(v_losses) / max(len(v_losses), 1),
                    "sim_steps": float(self.sim_steps),
                }
                # Include any environment episode metrics if exposed.
                for m_name, m_val in self.env.reward_manager._episode_sums.items():
                    stats[f"rew/{m_name}"] = float(m_val.mean().item())
                self.logger.log(stats, step=self.iteration)
                elapsed = time.perf_counter() - t0
                print(
                    json.dumps({"iter": self.iteration, "wall_s": round(elapsed, 1), **{k: round(v, 5) for k, v in stats.items()}}),
                    flush=True,
                )
            if self.iteration % c.save_interval == 0 or self.iteration == c.max_iterations:
                self.save(self.log_dir / f"model_{self.iteration}.pt")
                self.save(self.log_dir / "model_latest.pt")
        self.save(self.log_dir / "model_final.pt")

    def _run_distill(self) -> None:
        """Section 7.4: Frozen WorldModel + Frozen Teacher -> Train Student (+ MLP/CNN Tactile Encoder)."""
        assert self.student is not None
        c = self.cfg
        n_envs = self.env.num_envs
        T = c.distill_rollout_steps
        obs_dict, _ = self.env.reset()
        obs = obs_dict["policy"]
        opt = self.optimizers["student"]
        t0 = time.perf_counter()

        while self.iteration < c.max_iterations:
            self.iteration += 1
            progress = (self.iteration - 1) / max(c.max_iterations - 1, 1)
            beta = c.dagger_beta_start + (c.dagger_beta_end - c.dagger_beta_start) * progress

            obs_buf = torch.empty((T, n_envs, self.obs_dim), device=self.device)
            tac_buf = torch.empty((T, n_envs, 619), device=self.device)
            tgt_buf = torch.empty((T, n_envs, self.adapter.action_dim), device=self.device)
            rew_buf = torch.empty((T, n_envs), device=self.device)
            ep_drops = 0
            ep_total = 0

            with torch.no_grad():
                for t in range(T):
                    tactile = extract_tactile_619_normal(self.env, sensor_name=c.tactile_sensor_name)
                    teacher_act = (
                        self.actor.mean(obs) if isinstance(self.actor, GaussianPPOActor) else self.actor(obs)
                    ).clamp(-1.0, 1.0)
                    self.student.proprio_norm.update(obs)
                    if c.tactile_mode == "mlp":
                        self.student.tactile_encoder.norm.update(tactile)
                    student_act = self.student(obs, tactile)

                    use_teacher = torch.rand(n_envs, device=self.device) < beta
                    exec_act = torch.where(use_teacher.unsqueeze(-1), teacher_act, student_act)

                    obs_buf[t] = obs
                    tac_buf[t] = tactile
                    tgt_buf[t] = teacher_act

                    next_dict, reward, terminated, truncated, _ = self.env.step(exec_act)
                    rew_buf[t] = reward
                    done = terminated | truncated
                    if done.any():
                        ep_drops += int(terminated.sum().item())
                        ep_total += int(done.sum().item())
                    obs = next_dict["policy"]
                    self.sim_steps += n_envs

            flat_obs = obs_buf.reshape(-1, self.obs_dim)
            flat_tac = tac_buf.reshape(-1, 619)
            flat_tgt = tgt_buf.reshape(-1, self.adapter.action_dim)
            mb_size = max(64, flat_obs.shape[0] // c.distill_minibatches)
            losses = []
            for _ in range(c.distill_epochs):
                perm = torch.randperm(flat_obs.shape[0], device=self.device)
                for sl in perm.split(mb_size):
                    pred = self.student(flat_obs[sl], flat_tac[sl])
                    loss = F.mse_loss(pred, flat_tgt[sl])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                    opt.step()
                    losses.append(float(loss.detach()))

            mean_loss = sum(losses) / max(len(losses), 1)
            mean_rew = float(rew_buf.mean().item())
            drop_rate = ep_drops / max(ep_total, 1)
            if self.iteration % c.log_interval == 0 or self.iteration == 1 or self.iteration == c.max_iterations:
                stats = {
                    "distill/mse": mean_loss,
                    "distill/beta": beta,
                    "rollout/reward": mean_rew,
                    "rollout/drop_rate": drop_rate,
                    "sim_steps": float(self.sim_steps),
                }
                self.logger.log(stats, step=self.iteration)
                elapsed = time.perf_counter() - t0
                print(
                    json.dumps({"iter": self.iteration, "wall_s": round(elapsed, 1), **{k: round(v, 5) for k, v in stats.items()}}),
                    flush=True,
                )
            if self.iteration % c.save_interval == 0 or self.iteration == c.max_iterations:
                self.save(self.log_dir / f"student_{c.tactile_mode}_{self.iteration}.pt")
                self.save(self.log_dir / "model_latest.pt")
        self.save(self.log_dir / f"student_{c.tactile_mode}_final.pt")

    def learn(self) -> None:
        if self.cfg.algorithm == "supermimic":
            self._run_supermimic()
        elif self.cfg.algorithm == "ppo":
            self._run_ppo()
        elif self.cfg.algorithm == "distill":
            self._run_distill()

    def close(self) -> None:
        if self.cfg.algorithm == "supermimic":
            try:
                self.adapter.detach_capture()
            except Exception:
                pass
        self.logger.close()
