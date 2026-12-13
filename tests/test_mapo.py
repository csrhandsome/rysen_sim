"""Unit and smoke tests for MoEActorModel, MAPORolloutStorage, and MAPOPPO."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import resolve_class
from tensordict import TensorDict
import torch

from rysen_data.execution.mapo import MAPOPPO, MAPORolloutStorage, MoEActorModel


def _make_obs(batch_size: int = 8, obs_dim: int = 428, critic_dim: int = 433) -> TensorDict:
    return TensorDict(
        {
            "actor": torch.randn(batch_size, obs_dim),
            "critic": torch.randn(batch_size, critic_dim),
        },
        batch_size=[batch_size],
    )


def _make_dist_cfg(init_std: float = 0.06) -> dict:
    return {
        "class_name": "GaussianDistribution",
        "init_std": init_std,
        "std_type": "log",
        "std_range": [0.03, 0.35],
    }


class _DummyVecEnv(VecEnv):
    def __init__(self, num_envs: int = 8, obs_dim: int = 428, critic_dim: int = 433, num_actions: int = 22) -> None:
        self.num_envs = num_envs
        self.num_actions = num_actions
        self.max_episode_length = 16
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.device = "cpu"
        self.cfg = {"dummy": True}
        self._obs_dim = obs_dim
        self._critic_dim = critic_dim

    def get_observations(self) -> TensorDict:
        return _make_obs(self.num_envs, self._obs_dim, self._critic_dim)

    def reset(self) -> tuple[TensorDict, dict]:
        self.episode_length_buf.zero_()
        return self.get_observations(), {}

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        self.episode_length_buf += 1
        dones = (self.episode_length_buf >= self.max_episode_length).long()
        self.episode_length_buf[dones > 0] = 0
        rewards = -0.1 * (actions ** 2).mean(dim=-1) + 1.0
        extras = {"time_outs": torch.zeros(self.num_envs, dtype=torch.bool)}
        return self.get_observations(), rewards, dones, extras


class MAPOTestSuite(unittest.TestCase):
    def test_forward_shapes_and_param_count(self) -> None:
        torch.manual_seed(0)
        obs = _make_obs(batch_size=10)
        obs_groups = {"actor": ["actor"], "critic": ["critic"]}
        actor = MoEActorModel(
            obs,
            obs_groups,
            "actor",
            output_dim=22,
            hidden_dims=(512, 256),
            router_hidden_dims=(256, 128),
            expert_hidden_dims=(128, 128),
            num_experts=6,
            activation="elu",
            obs_normalization=True,
            distribution_cfg=_make_dist_cfg(),
            detach_router_encoder=True,
        )
        rw, eo, mean = actor.forward_components(obs)
        self.assertEqual(rw.shape, (10, 6))
        self.assertEqual(eo.shape, (10, 6, 22))
        self.assertEqual(mean.shape, (10, 22))
        self.assertTrue(torch.allclose(rw.sum(dim=-1), torch.ones(10), atol=1e-5))
        det = actor(obs, stochastic_output=False)
        self.assertEqual(det.shape, (10, 22))
        self.assertTrue(torch.allclose(det, mean, atol=1e-6))

        n_params = sum(p.numel() for p in actor.parameters() if p.requires_grad)
        self.assertEqual(n_params, 763_936)

        actor4 = MoEActorModel(
            obs,
            obs_groups,
            "actor",
            output_dim=22,
            num_experts=4,
            distribution_cfg=_make_dist_cfg(),
        )
        rw4, eo4, mean4 = actor4.forward_components(obs)
        self.assertEqual(rw4.shape, (10, 4))
        self.assertEqual(eo4.shape, (10, 4, 22))
        self.assertEqual(mean4.shape, (10, 22))

    def test_rollout_storage_mapo_fields(self) -> None:
        torch.manual_seed(1)
        n_envs, n_steps, k_exp, act_dim = 4, 5, 6, 22
        obs0 = _make_obs(n_envs)
        storage = MAPORolloutStorage("rl", n_envs, n_steps, obs0, [act_dim], device="cpu")
        for step_i in range(n_steps):
            tr = MAPORolloutStorage.Transition()
            tr.observations = _make_obs(n_envs)
            tr.actions = torch.randn(n_envs, act_dim)
            tr.rewards = torch.ones(n_envs) * (step_i + 1)
            tr.dones = torch.zeros(n_envs, dtype=torch.uint8)
            tr.values = torch.zeros(n_envs, 1)
            tr.actions_log_prob = torch.zeros(n_envs)
            tr.distribution_params = (torch.zeros(n_envs, act_dim), torch.ones(n_envs, act_dim) * 0.06)
            rw = torch.softmax(torch.randn(n_envs, k_exp), dim=-1)
            eo = torch.randn(n_envs, k_exp, act_dim)
            tr.router_weights = rw
            tr.expert_outputs = eo
            storage.add_transition(tr)

        self.assertEqual(storage.step, n_steps)
        batches = list(storage.mini_batch_generator(num_mini_batches=2, num_epochs=1))
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual(batch.old_router_weights.shape, (10, k_exp))
            self.assertEqual(batch.old_expert_outputs.shape, (10, k_exp, act_dim))
            self.assertTrue(torch.allclose(batch.old_router_weights.sum(dim=-1), torch.ones(10), atol=1e-5))
        storage.clear()
        self.assertEqual(storage.step, 0)

    def test_gradient_isolation_mapo(self) -> None:
        torch.manual_seed(2)
        obs = _make_obs(batch_size=12)
        obs_groups = {"actor": ["actor"], "critic": ["critic"]}
        actor = MoEActorModel(
            obs,
            obs_groups,
            "actor",
            output_dim=22,
            num_experts=6,
            distribution_cfg=_make_dist_cfg(),
            detach_router_encoder=True,
        )
        actions = torch.randn(12, 22)
        with torch.no_grad():
            old_rw, old_eo, _ = actor.forward_components(obs)

        # 1. Expert loss must update shared_encoder & experts, NEVER router.
        actor.zero_grad()
        rw, eo, _ = actor.forward_components(obs)
        mu_exp = torch.sum(old_rw.unsqueeze(-1) * eo, dim=1)
        loss_exp = -actor.log_prob_from_mean(mu_exp, actions).mean()
        loss_exp.backward()
        self.assertTrue(all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in actor.router.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in actor.shared_encoder.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in actor.experts.parameters()))

        # 2. Router loss must update router, NEVER shared_encoder or experts.
        actor.zero_grad()
        rw, eo, _ = actor.forward_components(obs)
        mu_rtr = torch.sum(rw.unsqueeze(-1) * old_eo, dim=1)
        loss_rtr = -actor.log_prob_from_mean(mu_rtr, actions).mean()
        loss_rtr.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in actor.router.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in actor.shared_encoder.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in actor.experts.parameters()))

    def test_pre_update_probability_ratio_unity(self) -> None:
        torch.manual_seed(3)
        n_envs, n_steps = 8, 4
        obs = _make_obs(n_envs)
        obs_groups = {"actor": ["actor"], "critic": ["critic"]}
        actor = MoEActorModel(
            obs,
            obs_groups,
            "actor",
            output_dim=22,
            num_experts=6,
            distribution_cfg=_make_dist_cfg(),
            detach_router_encoder=True,
        )
        critic = MLPModel(obs, obs_groups, "critic", 1, hidden_dims=(64, 64), activation="elu", obs_normalization=True)
        storage = MAPORolloutStorage("rl", n_envs, n_steps, obs, [22], device="cpu")
        alg = MAPOPPO(actor, critic, storage, use_mapo=True, device="cpu")

        for _ in range(n_steps):
            o_t = _make_obs(n_envs)
            alg.act(o_t)
            alg.process_env_step(o_t, torch.ones(n_envs), torch.zeros(n_envs), {})
        alg.compute_returns(_make_obs(n_envs))

        batch = next(storage.mini_batch_generator(1, 1))
        _, _, stats = alg.compute_mapo_surrogates(batch)
        self.assertLess(float((stats["ratio_expert"] - 1.0).abs().max().item()), 1e-5)
        self.assertLess(float((stats["ratio_router"] - 1.0).abs().max().item()), 1e-5)

    def test_checkpoint_save_load_parity(self) -> None:
        torch.manual_seed(4)
        obs = _make_obs(batch_size=6)
        obs_groups = {"actor": ["actor"], "critic": ["critic"]}
        actor_cfg = {
            "class_name": "rysen_data.execution.mapo:MoEActorModel",
            "hidden_dims": [512, 256],
            "router_hidden_dims": [256, 128],
            "expert_hidden_dims": [128, 128],
            "num_experts": 6,
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": _make_dist_cfg(),
            "detach_router_encoder": True,
        }
        cls, kwargs = resolve_class(actor_cfg)
        actor1 = cls(obs, obs_groups, "actor", 22, **kwargs)
        actor1.init_near_zero_residual(0.01)
        actor1.update_normalization(obs)
        actor1.eval()
        out1 = actor1(obs, stochastic_output=False)
        rw1 = actor1.last_router_weights.clone()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt.pt"
            torch.save({"actor_state_dict": actor1.state_dict(), "actor_cfg": actor_cfg}, ckpt)
            loaded = torch.load(ckpt, weights_only=True, map_location="cpu")
            cls2, kwargs2 = resolve_class(loaded["actor_cfg"])
            actor2 = cls2(obs, obs_groups, "actor", 22, **kwargs2)
            actor2.load_state_dict(loaded["actor_state_dict"])
            actor2.eval()
            out2 = actor2(obs, stochastic_output=False)
            rw2 = actor2.last_router_weights

        self.assertTrue(torch.allclose(out1, out2, atol=1e-6))
        self.assertTrue(torch.allclose(rw1, rw2, atol=1e-6))

    def test_short_ppo_mapo_and_averaged_mapo_smoke(self) -> None:
        for name, use_mapo, avg_mapo in (
            ("moe6", False, False),
            ("mapo6", True, False),
            ("averaged_mapo6", True, True),
        ):
            with self.subTest(mode=name):
                torch.manual_seed(5)
                env = _DummyVecEnv(num_envs=8)
                train_cfg = {
                    "seed": 5,
                    "num_steps_per_env": 8,
                    "max_iterations": 2,
                    "save_interval": 10,
                    "experiment_name": "test_mapo",
                    "run_name": name,
                    "logger": "tensorboard",
                    "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
                    "actor": {
                        "class_name": "rysen_data.execution.mapo:MoEActorModel",
                        "hidden_dims": [512, 256],
                        "router_hidden_dims": [256, 128],
                        "expert_hidden_dims": [128, 128],
                        "num_experts": 6,
                        "activation": "elu",
                        "obs_normalization": True,
                        "distribution_cfg": _make_dist_cfg(),
                        "detach_router_encoder": use_mapo,
                    },
                    "critic": {
                        "class_name": "MLPModel",
                        "hidden_dims": [128, 64],
                        "activation": "elu",
                        "obs_normalization": True,
                    },
                    "algorithm": {
                        "class_name": "rysen_data.execution.mapo:MAPOPPO",
                        "use_mapo": use_mapo,
                        "averaged_mapo": avg_mapo,
                        "num_learning_epochs": 2,
                        "num_mini_batches": 2,
                        "learning_rate": 3e-4,
                        "schedule": "fixed",
                        "gamma": 0.99,
                        "lam": 0.95,
                        "entropy_coef": 0.0,
                        "desired_kl": 0.01,
                        "max_grad_norm": 1.0,
                        "value_loss_coef": 0.5,
                        "use_clipped_value_loss": False,
                        "clip_param": 0.2,
                        "normalize_advantage_per_mini_batch": True,
                    },
                }
                with tempfile.TemporaryDirectory() as tmp:
                    runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=tmp, device="cpu")
                    before_w = runner.alg.get_policy().experts[0][0].weight.detach().clone()
                    runner.learn(num_learning_iterations=2, init_at_random_ep_len=False)
                    after_w = runner.alg.get_policy().experts[0][0].weight.detach()
                    self.assertTrue(torch.isfinite(after_w).all())
                    self.assertFalse(torch.allclose(before_w, after_w))


if __name__ == "__main__":
    unittest.main()
