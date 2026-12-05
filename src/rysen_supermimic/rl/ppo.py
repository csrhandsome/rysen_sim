"""PPO baseline using the upstream Gaussian actor and critic (single or vectorized env)."""

import copy
import json
import sys
from pathlib import Path

import torch
from torch import nn

from ..tasks.reorient.mdp import ACTION_SIZE, OBS_SIZE
from .export import export_actor


class DeterministicActor(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.norm = actor.norm
        self.net = actor.net

    def forward(self, obs):
        return self.net(self.norm(obs))[..., :ACTION_SIZE].clamp(-1, 1)


def _import_networks(third_party):
    upstream = Path(third_party).resolve() / "Dex-Supermimic/src"
    sys.path.insert(0, str(upstream))
    try:
        from dex_supermimic.rl.dex_supermimic.networks import Critic, GaussianPPOActor
    finally:
        sys.path.remove(str(upstream))
    return GaussianPPOActor, Critic


def _ppo_update(actor, critic, optimizer, parameters, obs, actions, log_probs, returns, advantages, epochs, minibatch_size):
    total = obs.shape[0]
    for _ in range(epochs):
        for batch in torch.randperm(total, device=obs.device).split(minibatch_size):
            distribution = actor.distribution(obs[batch])
            ratio = (distribution.log_prob(actions[batch]).sum(-1) - log_probs[batch]).exp()
            advantage = advantages[batch]
            policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
            value_loss = (critic(obs[batch]) - returns[batch]).square().mean()
            loss = policy_loss + 0.5 * value_loss - 0.002 * distribution.entropy().sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()


def _train_vectorized(env, actor, critic, optimizer, parameters, output, steps, seed, horizon):
    device = torch.device(env.device)
    num_envs = env.num_envs
    obs = env.reset_envs()
    successes = drops = episodes = 0
    collected = 0
    minibatch_size = max(64, (num_envs * horizon) // 8)
    best_score = (-1.0, float("-inf"))
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.2,
        total_iters=max(1, (steps + num_envs * horizon - 1) // (num_envs * horizon)),
    )

    while collected < steps:
        length = min(horizon, max(1, (steps - collected + num_envs - 1) // num_envs))
        observations = torch.empty((length, num_envs, OBS_SIZE), device=device)
        actions = torch.empty((length, num_envs, ACTION_SIZE), device=device)
        log_probs = torch.empty((length, num_envs), device=device)
        values = torch.empty((length, num_envs), device=device)
        deltas = torch.empty((length, num_envs), device=device)
        continuation = torch.empty((length, num_envs), device=device)
        ep_rewards = torch.zeros(num_envs, device=device)
        iter_successes = iter_drops = iter_episodes = 0
        final_errors = []

        with torch.no_grad():
            for index in range(length):
                actor.norm.update(obs)
                critic.norm.update(obs)
                distribution = actor.distribution(obs)
                action = distribution.sample()
                next_obs, bootstrap_obs, reward, terminated, truncated, info = env.step_batch(action)
                value = critic(obs)
                next_value = critic(bootstrap_obs)
                bootstrap = torch.where(terminated, torch.zeros_like(next_value), next_value)

                observations[index] = obs
                actions[index] = action
                log_probs[index] = distribution.log_prob(action).sum(-1)
                values[index] = value
                deltas[index] = reward + 0.99 * bootstrap - value
                done = terminated | truncated
                continuation[index] = (~done).to(torch.float32)
                ep_rewards += reward

                if done.any():
                    s = int(info["success"][done].sum().item())
                    d = int(info["dropped"][done].sum().item())
                    n = int(done.sum().item())
                    successes += s
                    drops += d
                    episodes += n
                    iter_successes += s
                    iter_drops += d
                    iter_episodes += n
                    final_errors.append(float(info["angle_error_deg"][done].mean().item()))
                    ep_rewards[done] = 0.0
                obs = next_obs

            advantages = torch.empty((length, num_envs), device=device)
            gae = torch.zeros(num_envs, device=device)
            for index in reversed(range(length)):
                gae = deltas[index] + (0.99 * 0.95) * continuation[index] * gae
                advantages[index] = gae
            returns = values + advantages
            flat_adv = advantages.reshape(-1)
            advantages = (flat_adv - flat_adv.mean()) / (flat_adv.std(unbiased=False) + 1e-8)

        _ppo_update(
            actor, critic, optimizer, parameters,
            observations.reshape(-1, OBS_SIZE),
            actions.reshape(-1, ACTION_SIZE),
            log_probs.reshape(-1),
            returns.reshape(-1),
            advantages,
            epochs=6,
            minibatch_size=minibatch_size,
        )
        scheduler.step()
        collected += length * num_envs
        rate = (iter_successes / iter_episodes) if iter_episodes else 0.0
        mean_err = sum(final_errors) / len(final_errors) if final_errors else float(
            torch.rad2deg(env.error_t).mean().item()
        )
        score = (rate, -mean_err)
        if iter_episodes and score >= best_score:
            best_score = score
            export_actor(copy.deepcopy(DeterministicActor(actor)).cpu(), env, output)
        print(json.dumps({
            "steps": collected,
            "episodes": episodes,
            "successes": successes,
            "drops": drops,
            "iter_success_rate": round(rate, 4),
            "mean_error_deg": round(mean_err, 2),
        }), flush=True)

    if best_score[0] < 0:
        export_actor(DeterministicActor(actor).cpu(), env, output)


def train(env, third_party, output, steps, seed, rollout_size=512, *, learning_rate=3e-4):
    GaussianPPOActor, Critic = _import_networks(third_party)

    torch.manual_seed(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(env.device) if hasattr(env, "device") else torch.device("cpu")
    actor = GaussianPPOActor(
        OBS_SIZE, ACTION_SIZE, hidden=(256, 256, 128), init_std=0.35, std_range=(0.04, 0.75),
    ).to(device)
    # Start from the calibrated grasp and let PPO discover deviations from it.
    with torch.no_grad():
        actor.net[-1].weight[:ACTION_SIZE].zero_()
        actor.net[-1].bias[:ACTION_SIZE].zero_()
    critic = Critic(OBS_SIZE, amp=False, empirical_norm=True).to(device)
    parameters = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)

    if hasattr(env, "step_batch") and getattr(env, "num_envs", 1) > 1:
        horizon = 16
        _train_vectorized(env, actor, critic, optimizer, parameters, output, steps, seed, horizon)
        return

    obs, _ = env.reset(seed=seed)
    successes = drops = episodes = 0
    for start in range(0, steps, rollout_size):
        length = min(rollout_size, steps - start)
        observations = torch.empty(length, OBS_SIZE)
        actions = torch.empty(length, ACTION_SIZE)
        log_probs, values, deltas, advantages = torch.empty(4, length)
        continuation = torch.empty(length)
        with torch.no_grad():
            for index in range(length):
                current = torch.from_numpy(obs)
                actor.norm.update(current.unsqueeze(0))
                critic.norm.update(current.unsqueeze(0))
                distribution = actor.distribution(current.unsqueeze(0))
                action = distribution.sample().squeeze(0)
                next_obs, reward, terminated, truncated, info = env.step(action.numpy())
                value = critic(current.unsqueeze(0)).squeeze(0)
                bootstrap = 0.0 if terminated else critic(torch.from_numpy(next_obs).unsqueeze(0)).squeeze(0)
                observations[index], actions[index] = current, action
                log_probs[index] = distribution.log_prob(action).sum()
                values[index] = value
                deltas[index] = reward + 0.99 * bootstrap - value
                done = terminated or truncated
                continuation[index] = float(not done)
                obs = next_obs
                if done:
                    successes += info["success"]
                    drops += info["dropped"]
                    episodes += 1
                    obs, _ = env.reset()
            gae = 0.0
            for index in reversed(range(length)):
                gae = deltas[index] + (0.99 * 0.95) * continuation[index] * gae
                advantages[index] = gae
            returns = values + advantages
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        _ppo_update(
            actor, critic, optimizer, parameters,
            observations, actions, log_probs, returns, advantages,
            epochs=4, minibatch_size=64,
        )
        print(json.dumps(dict(steps=start + length, episodes=episodes, successes=successes, drops=drops)), flush=True)

    export_actor(DeterministicActor(actor).cpu(), env, output)
