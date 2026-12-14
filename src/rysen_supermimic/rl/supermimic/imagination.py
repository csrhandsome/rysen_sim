"""Differentiable imagination rollout, BPTT actor update, and lambda-return critic update."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .critic import Critic
from .dynamics import WorldModel
from .failure_head import FailureHead
from .task_adapter import TaskAdapter


def imagine_and_update(
    adapter: TaskAdapter,
    wm: WorldModel,
    fail_head: FailureHead,
    actor: nn.Module,
    critic: Critic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    starts: dict[str, torch.Tensor],
    simulator_context: torch.Tensor,
    encoder_bias: torch.Tensor,
    *,
    horizon: int = 8,
    gamma: float = 0.99,
    lam: float = 0.95,
    critic_epochs: int = 5,
    critic_minibatches: int = 4,
    use_failure_head: bool = True,
    failure_clip: float = 0.1,
    grad_clip_norm: float = 1.0,
    update_actor: bool = True,
    critic_target: Critic | None = None,
    target_tau: float = 0.01,
    value_clip: float = 300.0,
) -> dict[str, float]:
    """Run ``horizon``-step differentiable imagination from replay states and update Actor + Critic."""
    x = starts["x"]
    m = adapter.unflatten_memory(starts["m"])
    auxiliary = starts["aux"]
    obs_history = adapter.history_from_obs(starts["obs"])  # [B, H_obs, frame_dim]

    for mod in (wm, fail_head, critic):
        mod.requires_grad_(False)

    critic_feats: list[torch.Tensor] = []
    rewards: list[torch.Tensor] = []
    continues: list[torch.Tensor] = []

    survival = x.new_ones(x.shape[0])
    objective = x.new_zeros(x.shape[0])
    actor_loss = x.new_zeros(())

    try:
        with torch.set_grad_enabled(update_actor):
            for t in range(horizon):
                ctx = adapter.failure_context(x, m, auxiliary, simulator_context)
                critic_feats.append(adapter.critic_observation(ctx))

                obs_in = adapter.flatten_history(obs_history)
                action = actor(obs_in)
                ctrl_state, u = adapter.control_target(action, m, encoder_bias)
                dyn = adapter.dynamics_features(x, simulator_context, adapter.disturbance(auxiliary))
                x1, contact_logits = wm(x, u, dyn)

                tau = adapter.pd_torque(x, u, simulator_context, memory=m)
                r, aux_counter, _ = adapter.rewards(
                    x1, m, action, ctrl_state, contact_logits.sigmoid(), tau, soft=True
                )
                d = adapter.termination(x1, m)
                next_m = adapter.advance_memory(x1, m, action, ctrl_state, aux_counter, soft=True)

                if use_failure_head:
                    next_ctx = adapter.failure_context(x1, next_m, auxiliary, simulator_context)
                    p_fail = fail_head(fail_head.features(x1, next_ctx)).sigmoid().clamp(max=failure_clip)
                    d = 1.0 - (1.0 - d) * (1.0 - p_fail)

                objective = objective + (gamma**t) * survival * r
                survival = survival * (1.0 - d)
                rewards.append(r.detach())
                continues.append((1.0 - d).detach())

                x = x1
                m = next_m
                next_obs = adapter.policy_observation(x, m, auxiliary, noisy=True)
                obs_history = torch.cat((obs_history[:, 1:], next_obs.unsqueeze(1)), dim=1)

            final_ctx = adapter.failure_context(x, m, auxiliary, simulator_context)
            final_critic_feat = adapter.critic_observation(final_ctx)
            critic_feats.append(final_critic_feat)
            boot_v = critic(final_critic_feat).clamp(-value_clip, value_clip)
            objective = objective + (gamma**horizon) * survival * boot_v
            actor_loss = -objective.mean()

            if update_actor:
                actor_opt.zero_grad(set_to_none=True)
                if torch.isfinite(actor_loss):
                    actor_loss.backward()
                    norm = nn.utils.clip_grad_norm_(actor.parameters(), grad_clip_norm)
                    nn.utils.clip_grad_value_(actor.parameters(), 0.1)
                    if torch.isfinite(norm):
                        actor_opt.step()
    finally:
        for mod in (wm, fail_head, critic):
            mod.requires_grad_(True)

    # Lambda-return critic update over the imagined trajectory.
    with torch.no_grad():
        seq_feats = torch.stack(critic_feats, dim=0)  # [H+1, B, D]
        critic.norm.update(seq_feats.reshape(-1, seq_feats.shape[-1]))
        if critic_target is not None:
            critic_target.norm.mean.copy_(critic.norm.mean)
            critic_target.norm.var.copy_(critic.norm.var)
            critic_target.norm.count.copy_(critic.norm.count)
            boot_critic = critic_target
        else:
            boot_critic = critic
        values = boot_critic(seq_feats.reshape(-1, seq_feats.shape[-1])).reshape(horizon + 1, -1).clamp(-value_clip, value_clip)
        targets = torch.empty((horizon, x.shape[0]), device=x.device)
        g = values[-1]
        for t in reversed(range(horizon)):
            g = rewards[t] + gamma * continues[t] * ((1.0 - lam) * values[t + 1] + lam * g)
            targets[t] = g
        flat_feats = seq_feats[:-1].reshape(-1, seq_feats.shape[-1]).detach()
        flat_targets = targets.reshape(-1).clamp(-value_clip, value_clip).detach()

    total = flat_feats.shape[0]
    batch_sz = max(1, total // critic_minibatches)
    critic_losses = []
    for _ in range(critic_epochs):
        perm = torch.randperm(total, device=x.device)
        for sl in perm.split(batch_sz):
            pred = critic(flat_feats[sl])
            c_loss = F.smooth_l1_loss(pred, flat_targets[sl], beta=10.0)
            critic_opt.zero_grad(set_to_none=True)
            c_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), grad_clip_norm)
            critic_opt.step()
            critic_losses.append(float(c_loss.detach()))

    if critic_target is not None:
        with torch.no_grad():
            for p_tgt, p_src in zip(critic_target.parameters(), critic.parameters(), strict=True):
                p_tgt.lerp_(p_src, target_tau)

    return {
        "actor_loss": float(actor_loss.detach()) if update_actor else 0.0,
        "critic_loss": sum(critic_losses) / max(len(critic_losses), 1),
        "imagined_return": float(objective.mean().detach()),
        "mean_survival": float(survival.mean().detach()),
    }
