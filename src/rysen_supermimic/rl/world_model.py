"""Multi-step learned dynamics and actor BPTT for the Apex task."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..tasks.reorient.mdp import ACTION_SIZE, OBS_SIZE
from .export import export_actor

JOINT_STATE_END = 2 * ACTION_SIZE
TARGET_END = 3 * ACTION_SIZE
CUBE_ROTATION_START = TARGET_END + 3
PHYSICS_END = OBS_SIZE - 6


def canonical_rotation(columns):
    first = F.normalize(columns[..., :3], dim=-1, eps=1e-6)
    second = columns[..., 3:]
    second = F.normalize(second - (first * second).sum(-1, keepdim=True) * first, dim=-1, eps=1e-6)
    return torch.cat((first, second), dim=-1)


class WorldModel(nn.Module):
    def __init__(self, env, mlp, running_norm):
        super().__init__()
        self.norm = running_norm(PHYSICS_END + ACTION_SIZE)
        self.dynamics = mlp(PHYSICS_END + ACTION_SIZE, [192, 192], 2 * ACTION_SIZE + 9, act=nn.SiLU)
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)
        self.events = mlp(OBS_SIZE + ACTION_SIZE, [128, 128], 2, act=nn.SiLU)
        self.events[-1].bias.data[1] = -3.0
        low, high = env.limits.T
        self.register_buffer("center", torch.tensor(2 * (env.center - low) / (high - low) - 1, dtype=torch.float32))
        self.register_buffer("action_scale", torch.tensor(2 * env.cfg.action_scale_rad / (high - low), dtype=torch.float32))
        self.register_buffer("max_step", torch.tensor(2 * env.cfg.max_step / (high - low), dtype=torch.float32))
        self.alpha = env.cfg.ema_alpha

    def forward(self, obs, action):
        features = torch.cat((obs[..., :PHYSICS_END], action), dim=-1)
        delta = self.dynamics(self.norm(features))
        joints = obs[..., :JOINT_STATE_END] + delta[..., :JOINT_STATE_END]
        previous = obs[..., JOINT_STATE_END:TARGET_END]
        requested = (self.center + self.action_scale * action).clamp(-1, 1)
        target = (previous + (self.alpha * (requested - previous)).clamp(-self.max_step, self.max_step)).clamp(-1, 1)
        pos = obs[..., TARGET_END:CUBE_ROTATION_START] + delta[..., JOINT_STATE_END:JOINT_STATE_END + 3]
        rotation = canonical_rotation(obs[..., CUBE_ROTATION_START:PHYSICS_END] + delta[..., -6:])
        goal = obs[..., PHYSICS_END:]
        predicted = torch.cat((joints, target, pos, rotation, goal), dim=-1)
        reward, termination = self.events(torch.cat((obs, action), dim=-1)).unbind(-1)
        return predicted, reward, termination


def fit_world_model(model, optimizer, batch):
    state = batch["obs"][:, 0]
    loss = 0.0
    for index in range(batch["mask"].shape[1]):
        state, reward, termination = model(state, batch["action"][:, index])
        observed = batch["next_obs"][:, index]
        dynamics_loss = (state - observed).square().mean(-1)
        reward_loss = F.smooth_l1_loss(reward, batch["reward"][:, index], reduction="none")
        termination_loss = F.binary_cross_entropy_with_logits(
            termination, batch["terminated"][:, index].float(), reduction="none",
        )
        mask = batch["mask"][:, index]
        loss += ((dynamics_loss + reward_loss + termination_loss) * mask).sum()
    loss = loss / batch["mask"].sum().clamp_min(1)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach())


def train_imagined(model, actor, critic, optimizer, critic_optimizer, initial, horizon=6):
    model.requires_grad_(False)
    critic.requires_grad_(False)
    state = initial
    survival = torch.ones_like(initial[:, 0])
    returns = torch.zeros_like(survival)
    for index in range(horizon):
        action = actor(state)
        state, reward, termination = model(state, action)
        returns = returns + 0.99**index * survival * (reward - 0.01 * action.square().mean(-1))
        survival = survival * torch.sigmoid(-termination)
    returns = returns + 0.99**horizon * survival * critic(state).clamp(-10, 15)
    actor_loss = -returns.mean()
    optimizer.zero_grad()
    actor_loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    optimizer.step()
    model.requires_grad_(True)
    critic.requires_grad_(True)

    value_loss = F.smooth_l1_loss(critic(initial), returns.detach())
    critic_optimizer.zero_grad()
    value_loss.backward()
    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
    critic_optimizer.step()
    return float(actor_loss.detach())


def train(
    env, third_party, output, steps, seed, *,
    model_learning_rate=5e-4, actor_learning_rate=1e-4, critic_learning_rate=3e-4,
    imagination_horizon=6,
):
    upstream = Path(third_party).resolve() / "Dex-Supermimic/src"
    sys.path.insert(0, str(upstream))
    try:
        from dex_supermimic.rl.dex_supermimic.buffer import ReplayBuffer
        from dex_supermimic.rl.dex_supermimic.common import RunningNorm, mlp
    finally:
        sys.path.remove(str(upstream))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    replay = ReplayBuffer(65_536, 1, "cpu", holdout_fraction=0)
    model = WorldModel(env, mlp, RunningNorm)
    actor = nn.Sequential(mlp(OBS_SIZE, [128, 128], ACTION_SIZE), nn.Tanh())
    nn.init.zeros_(actor[0][-1].weight)
    nn.init.zeros_(actor[0][-1].bias)
    critic = nn.Sequential(mlp(OBS_SIZE, [128, 128], 1), nn.Flatten(0))
    model_optimizer = torch.optim.AdamW(model.parameters(), lr=model_learning_rate)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_learning_rate)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_learning_rate)

    obs, _ = env.reset(seed=seed)
    successes = drops = episodes = 0
    for count in range(1, steps + 1):
        x = torch.from_numpy(obs).unsqueeze(0)
        with torch.no_grad():
            action = (actor(x)[0].numpy() + rng.normal(0, 0.10, ACTION_SIZE)).clip(-1, 1)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if not np.isfinite(reward) or not np.all(np.isfinite(next_obs)):
            raise RuntimeError("Non-finite transition during data collection")
        u = torch.tensor(action, dtype=torch.float32).unsqueeze(0)
        replay.add(dict(
            obs=x, action=u, next_obs=torch.from_numpy(next_obs).unsqueeze(0),
            reward=torch.tensor([reward]), terminated=torch.tensor([terminated]),
            done=torch.tensor([done]), valid=torch.tensor([True]),
        ))
        model.norm.update(torch.cat((x[:, :PHYSICS_END], u), dim=-1))
        obs = next_obs
        if done:
            episodes += 1
            successes += info["success"]
            drops += info["dropped"]
            obs, _ = env.reset()

        if count >= 512 and (count % 64 == 0 or count == steps):
            for _ in range(16):
                loss = fit_world_model(model, model_optimizer, replay.sample(64, window=4))
            actor_loss = None
            if count >= 1024:
                for _ in range(4):
                    initial = replay.sample(64)["obs"][:, 0]
                    actor_loss = train_imagined(
                        model, actor, critic, actor_optimizer, critic_optimizer, initial,
                        horizon=imagination_horizon,
                    )
            if count % 512 == 0 or count == steps:
                print(json.dumps(dict(
                    steps=count, episodes=episodes, successes=successes, drops=drops,
                    model_loss=loss, actor_loss=actor_loss,
                )), flush=True)

    export_actor(actor, env, output)
    torch.save(model.state_dict(), output / "world_model.pt")
