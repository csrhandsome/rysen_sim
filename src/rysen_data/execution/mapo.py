"""MAPO (Mixture of Experts with Alternating Policy Optimization) actor, storage, and trainer."""

from __future__ import annotations

from collections.abc import Generator, Sequence
import copy
from itertools import chain

from tensordict import TensorDict
import torch
from torch.distributions import Normal
import torch.nn as nn

from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.modules import EmpiricalNormalization, HiddenState
from rsl_rl.modules.distribution import Distribution
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import (
    resolve_class,
    resolve_obs_groups,
    unpad_trajectories,
)


def _get_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "elu":
        return nn.ELU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


def _build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    activation: str = "elu",
    *,
    activate_last: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    curr = int(in_dim)
    for h in hidden_dims:
        layers.append(nn.Linear(curr, int(h)))
        layers.append(_get_activation(activation))
        curr = int(h)
    layers.append(nn.Linear(curr, int(out_dim)))
    if activate_last:
        layers.append(_get_activation(activation))
    return nn.Sequential(*layers)


class MoEActorModel(nn.Module):
    """MoE Actor with Shared Encoder, Softmax Router, K independent Experts, and Gaussian std.

    Architecture (defaults: obs=428, K=6, act=22):
      - Shared Encoder: 428 -> 512 -> 256 (ELU)
      - Router:         256 -> 256 -> 128 -> K (ELU, Softmax)
      - Experts (xK):   256 -> 128 -> 128 -> 22 (ELU)
      - Action mean:    sum_k softmax_k * expert_k
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: Sequence[int] = (512, 256),
        router_hidden_dims: Sequence[int] = (256, 128),
        expert_hidden_dims: Sequence[int] = (128, 128),
        num_experts: int = 6,
        activation: str = "elu",
        obs_normalization: bool = True,
        distribution_cfg: dict | None = None,
        detach_router_encoder: bool = False,
    ) -> None:
        super().__init__()
        if len(hidden_dims) < 1:
            raise ValueError("hidden_dims must contain at least the shared encoder output dimension.")
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1.")

        self.obs_groups, self.obs_dim = self._get_obs_dim(obs, obs_groups, obs_set)
        self.output_dim = int(output_dim)
        self.num_experts = int(num_experts)
        self.feat_dim = int(hidden_dims[-1])
        self.detach_router_encoder = bool(detach_router_encoder)

        self.obs_normalization = bool(obs_normalization)
        self.obs_normalizer: nn.Module = (
            EmpiricalNormalization(self.obs_dim) if self.obs_normalization else nn.Identity()
        )

        # Shared encoder: [obs_dim -> 512 -> 256] (ELU after final layer so router/experts consume activated features)
        self.shared_encoder = _build_mlp(
            self.obs_dim,
            hidden_dims[:-1],
            self.feat_dim,
            activation=activation,
            activate_last=True,
        )
        # Router: [256 -> 256 -> 128 -> K]
        self.router = _build_mlp(
            self.feat_dim,
            router_hidden_dims,
            self.num_experts,
            activation=activation,
            activate_last=False,
        )
        # K independent Experts: each [256 -> 128 -> 128 -> output_dim]
        self.experts = nn.ModuleList(
            [
                _build_mlp(
                    self.feat_dim,
                    expert_hidden_dims,
                    self.output_dim,
                    activation=activation,
                    activate_last=False,
                )
                for _ in range(self.num_experts)
            ]
        )

        if distribution_cfg is not None:
            dist_class, dist_cfg = resolve_class(distribution_cfg)
            self.distribution: Distribution | None = dist_class(self.output_dim, **dist_cfg)
        else:
            self.distribution = None

        self._last_router_weights: torch.Tensor | None = None
        self._last_expert_outputs: torch.Tensor | None = None

    def init_near_zero_residual(self, scale: float = 0.01) -> None:
        """Scale final layers so iter 0 tracks reference with near-uniform routing."""
        for expert in self.experts:
            linears = [m for m in expert.modules() if isinstance(m, nn.Linear)]
            if linears:
                with torch.no_grad():
                    linears[-1].weight.mul_(scale)
                    if linears[-1].bias is not None:
                        linears[-1].bias.zero_()
        router_linears = [m for m in self.router.modules() if isinstance(m, nn.Linear)]
        if router_linears:
            with torch.no_grad():
                router_linears[-1].weight.mul_(0.01)
                if router_linears[-1].bias is not None:
                    router_linears[-1].bias.zero_()

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> torch.Tensor:
        latent = torch.cat([obs[obs_group] for obs_group in self.obs_groups], dim=-1)
        return self.obs_normalizer(latent)

    def forward_components(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        *,
        detach_router_encoder: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (router_weights [B, K], expert_outputs [B, K, D], action_mean [B, D])."""
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        latent = self.get_latent(obs, masks, hidden_state)
        feat = self.shared_encoder(latent)
        do_detach = self.detach_router_encoder if detach_router_encoder is None else detach_router_encoder
        router_in = feat.detach() if do_detach else feat
        router_logits = self.router(router_in)
        router_weights = torch.softmax(router_logits, dim=-1)
        expert_outputs = torch.stack([exp(feat) for exp in self.experts], dim=1)
        action_mean = torch.sum(router_weights.unsqueeze(-1) * expert_outputs, dim=1)
        self._last_router_weights = router_weights
        self._last_expert_outputs = expert_outputs
        return router_weights, expert_outputs, action_mean

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        _, _, action_mean = self.forward_components(obs, masks=masks, hidden_state=hidden_state)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(action_mean)
                return self.distribution.sample()
            return self.distribution.deterministic_output(action_mean)
        return action_mean

    def get_distribution_std(self) -> torch.Tensor:
        """Return differentiable clamped std vector [D] from the Gaussian distribution."""
        if self.distribution is None:
            raise RuntimeError("MoEActorModel has no distribution configured.")
        if getattr(self.distribution, "std_type", None) == "scalar":
            return self.distribution.std_param.clamp(
                self.distribution.std_range[0], self.distribution.std_range[1]
            )
        if getattr(self.distribution, "std_type", None) == "log":
            log_std = self.distribution.log_std_param.clamp(
                self.distribution.log_std_range[0], self.distribution.log_std_range[1]
            )
            return torch.exp(log_std)
        return self.distribution.std

    def log_prob_from_mean(self, mean: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Compute diagonal Gaussian log_prob at custom mean using current distribution std."""
        std = self.get_distribution_std()
        return Normal(mean, std).log_prob(actions).sum(dim=-1)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        pass

    def get_hidden_state(self) -> HiddenState:
        return None

    @property
    def last_router_weights(self) -> torch.Tensor:
        if self._last_router_weights is None:
            raise RuntimeError("No forward pass has been executed yet.")
        return self._last_router_weights

    @property
    def last_expert_outputs(self) -> torch.Tensor:
        if self._last_expert_outputs is None:
            raise RuntimeError("No forward pass has been executed yet.")
        return self._last_expert_outputs

    @property
    def output_mean(self) -> torch.Tensor:
        return self.distribution.mean  # type: ignore

    @property
    def output_std(self) -> torch.Tensor:
        return self.distribution.std  # type: ignore

    @property
    def output_entropy(self) -> torch.Tensor:
        return self.distribution.entropy  # type: ignore

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        return self.distribution.params  # type: ignore

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(outputs)  # type: ignore

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return self.distribution.kl_divergence(old_params, new_params)  # type: ignore

    def update_normalization(self, obs: TensorDict) -> None:
        if self.obs_normalization and self.obs_groups:
            obs_list = [obs[obs_group] for obs_group in self.obs_groups]
            self.obs_normalizer.update(torch.cat(obs_list, dim=-1))  # type: ignore

    def as_jit(self) -> nn.Module:
        return _TorchMoEActorModel(self)

    def as_onnx(self) -> nn.Module:
        return _OnnxMoEActorModel(self)

    def _get_obs_dim(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
    ) -> tuple[list[str], int]:
        active_obs_groups = obs_groups[obs_set]
        obs_dim = 0
        for obs_group in active_obs_groups:
            if len(obs[obs_group].shape) != 2:
                raise ValueError(
                    f"MoEActorModel only supports 1D observations, got {obs[obs_group].shape} for '{obs_group}'."
                )
            obs_dim += obs[obs_group].shape[-1]
        return active_obs_groups, obs_dim


class _TorchMoEActorModel(nn.Module):
    def __init__(self, model: MoEActorModel) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.shared_encoder = copy.deepcopy(model.shared_encoder)
        self.router = copy.deepcopy(model.router)
        self.experts = copy.deepcopy(model.experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.shared_encoder(self.obs_normalizer(x))
        w = torch.softmax(self.router(feat), dim=-1)
        exps = torch.stack([exp(feat) for exp in self.experts], dim=1)
        return torch.sum(w.unsqueeze(-1) * exps, dim=1)

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxMoEActorModel(_TorchMoEActorModel):
    is_recurrent: bool = False

    def __init__(self, model: MoEActorModel) -> None:
        super().__init__(model)
        self.input_size = model.obs_dim

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class MAPORolloutStorage(RolloutStorage):
    """RolloutStorage extended with old_router_weights [B, K] and old_expert_outputs [B, K, D]."""

    class Transition(RolloutStorage.Transition):
        def __init__(self) -> None:
            super().__init__()
            self.router_weights: torch.Tensor | None = None
            self.expert_outputs: torch.Tensor | None = None

    class Batch(RolloutStorage.Batch):
        def __init__(
            self,
            *args,
            old_router_weights: torch.Tensor | None = None,
            old_expert_outputs: torch.Tensor | None = None,
            **kwargs,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.old_router_weights: torch.Tensor | None = old_router_weights
            self.old_expert_outputs: torch.Tensor | None = old_expert_outputs

    def __init__(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int, ...] | list[int],
        device: str = "cpu",
    ) -> None:
        super().__init__(training_type, num_envs, num_transitions_per_env, obs, actions_shape, device)
        self.router_weights: torch.Tensor | None = None
        self.expert_outputs: torch.Tensor | None = None

    def add_transition(self, transition: RolloutStorage.Transition) -> None:
        curr_step = self.step
        super().add_transition(transition)
        rw = getattr(transition, "router_weights", None)
        eo = getattr(transition, "expert_outputs", None)
        if rw is not None and eo is not None:
            if self.router_weights is None:
                self.router_weights = torch.zeros(
                    self.num_transitions_per_env, *rw.shape, device=self.device, dtype=rw.dtype
                )
            if self.expert_outputs is None:
                self.expert_outputs = torch.zeros(
                    self.num_transitions_per_env, *eo.shape, device=self.device, dtype=eo.dtype
                )
            self.router_weights[curr_step].copy_(rw)
            self.expert_outputs[curr_step].copy_(eo)

    def mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[Batch, None, None]:
        if self.training_type != "rl":
            raise ValueError("mini_batch_generator is only available for RL training.")
        batch_size = self.num_envs * self.num_transitions_per_env
        if not 1 <= num_mini_batches <= batch_size:
            raise ValueError("num_mini_batches must be between 1 and the rollout batch size.")
        indices = torch.randperm(batch_size, requires_grad=False, device=self.device)

        observations = self.observations.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_distribution_params = tuple(p.flatten(0, 1) for p in self.distribution_params)  # type: ignore
        old_router_weights = self.router_weights.flatten(0, 1) if self.router_weights is not None else None
        old_expert_outputs = self.expert_outputs.flatten(0, 1) if self.expert_outputs is not None else None

        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * batch_size // num_mini_batches
                stop = (i + 1) * batch_size // num_mini_batches
                batch_idx = indices[start:stop]
                yield MAPORolloutStorage.Batch(
                    observations=observations[batch_idx],  # type: ignore
                    actions=actions[batch_idx],
                    values=values[batch_idx],
                    advantages=advantages[batch_idx],
                    returns=returns[batch_idx],
                    old_actions_log_prob=old_actions_log_prob[batch_idx],
                    old_distribution_params=tuple(p[batch_idx] for p in old_distribution_params),
                    old_router_weights=(
                        old_router_weights[batch_idx] if old_router_weights is not None else None
                    ),
                    old_expert_outputs=(
                        old_expert_outputs[batch_idx] if old_expert_outputs is not None else None
                    ),
                )


class MAPOPPO(PPO):
    """PPO trainer supporting both standard MoE-PPO and MAPO (Eq. 7 alternating surrogate)."""

    actor: MoEActorModel  # type: ignore

    def __init__(
        self,
        actor: MoEActorModel,
        critic: nn.Module,
        storage: MAPORolloutStorage,
        *,
        use_mapo: bool = True,
        averaged_mapo: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)  # type: ignore
        self.use_mapo = bool(use_mapo)
        self.averaged_mapo = bool(averaged_mapo)
        self.transition = MAPORolloutStorage.Transition()

    def act(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act(obs)
        if hasattr(self.actor, "last_router_weights"):
            self.transition.router_weights = self.actor.last_router_weights.detach()
            self.transition.expert_outputs = self.actor.last_expert_outputs.detach()
        return actions

    def compute_mapo_surrogates(
        self,
        batch: MAPORolloutStorage.Batch,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute exact Eq. 7 Expert & Router PPO surrogate losses in one forward pass."""
        router_weights, expert_outputs, full_mean = self.actor.forward_components(
            batch.observations,
            masks=batch.masks,
            hidden_state=batch.hidden_states[0],
        )
        self.actor.distribution.update(full_mean)  # type: ignore

        old_log_prob = batch.old_actions_log_prob.squeeze(-1)  # type: ignore
        adv = batch.advantages.squeeze(-1)  # type: ignore
        std_vec = self.actor.get_distribution_std()
        curr_std = std_vec.unsqueeze(0).expand(full_mean.shape[0], -1)
        full_kl = self.actor.get_kl_divergence(
            batch.old_distribution_params, (full_mean.detach(), curr_std.detach())  # type: ignore
        ).mean()

        if self.use_mapo:
            if batch.old_router_weights is None or batch.old_expert_outputs is None:
                raise RuntimeError("MAPO requires old_router_weights and old_expert_outputs in RolloutStorage.")

            # Expert branch (Eq. 7): hold router weights fixed at old_router_weights.
            mu_expert = torch.sum(batch.old_router_weights.unsqueeze(-1) * expert_outputs, dim=1)
            log_prob_expert = self.actor.log_prob_from_mean(mu_expert, batch.actions)  # type: ignore
            ratio_expert = torch.exp(log_prob_expert - old_log_prob)
            surr_exp = torch.max(
                -adv * ratio_expert,
                -adv * torch.clamp(ratio_expert, 1.0 - self.clip_param, 1.0 + self.clip_param),
            ).mean()

            # Router branch (Eq. 7): hold expert outputs fixed at old_expert_outputs.
            mu_router = torch.sum(router_weights.unsqueeze(-1) * batch.old_expert_outputs, dim=1)
            log_prob_router = self.actor.log_prob_from_mean(mu_router, batch.actions)  # type: ignore
            ratio_router = torch.exp(log_prob_router - old_log_prob)
            surr_rtr = torch.max(
                -adv * ratio_router,
                -adv * torch.clamp(ratio_router, 1.0 - self.clip_param, 1.0 + self.clip_param),
            ).mean()

            surr_scale = 0.5 if self.averaged_mapo else 1.0
            surrogate_loss = surr_scale * (surr_exp + surr_rtr)

            with torch.inference_mode():
                expert_kl = self.actor.get_kl_divergence(
                    batch.old_distribution_params, (mu_expert.detach(), curr_std.detach())  # type: ignore
                ).mean()
                router_kl = self.actor.get_kl_divergence(
                    batch.old_distribution_params, (mu_router.detach(), curr_std.detach())  # type: ignore
                ).mean()
                expert_clip_frac = ((ratio_expert - 1.0).abs() > self.clip_param).float().mean()
                router_clip_frac = ((ratio_router - 1.0).abs() > self.clip_param).float().mean()
                stats = {
                    "expert_surrogate": surr_exp.detach(),
                    "router_surrogate": surr_rtr.detach(),
                    "expert_clip_frac": expert_clip_frac,
                    "router_clip_frac": router_clip_frac,
                    "expert_kl": expert_kl,
                    "router_kl": router_kl,
                    "full_policy_kl": full_kl,
                    "effective_kl": torch.maximum(full_kl, torch.maximum(expert_kl, router_kl)),
                    "ratio_expert": ratio_expert.detach(),
                    "ratio_router": ratio_router.detach(),
                }
        else:
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            ratio = torch.exp(actions_log_prob - old_log_prob)
            surrogate_loss = torch.max(
                -adv * ratio,
                -adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param),
            ).mean()
            with torch.inference_mode():
                stats = {
                    "policy_clip_frac": ((ratio - 1.0).abs() > self.clip_param).float().mean(),
                    "full_policy_kl": full_kl,
                    "effective_kl": full_kl,
                }

        with torch.inference_mode():
            w_mean = router_weights.mean(dim=0)
            routing_entropy = -(router_weights * torch.log(router_weights.clamp_min(1e-8))).sum(dim=-1).mean()
            k_cnt = expert_outputs.shape[1]
            if k_cnt >= 2:
                pdists = torch.cdist(expert_outputs, expert_outputs)
                iu = torch.triu_indices(k_cnt, k_cnt, offset=1, device=expert_outputs.device)
                expert_pairwise_dist = pdists[:, iu[0], iu[1]].mean()
            else:
                expert_pairwise_dist = torch.zeros((), device=expert_outputs.device)
            stats["routing_entropy"] = routing_entropy
            stats["expert_pairwise_dist"] = expert_pairwise_dist
            for k_idx in range(k_cnt):
                stats[f"router_weight_{k_idx}"] = w_mean[k_idx]

        return surrogate_loss, self.actor.output_entropy, stats

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        diag_sums: dict[str, float] = {}

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch and batch.advantages.numel() > 1:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (
                        batch.advantages.std() + 1e-8
                    )

            with torch.amp.autocast(  # type: ignore
                device_type=torch.device(self.device).type,
                enabled=self.use_mixed_precision,
                dtype=torch.bfloat16,
            ):
                surrogate_loss, entropy_tensor, stats = self.compute_mapo_surrogates(batch)  # type: ignore
                values = self.critic(
                    batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]
                )
                entropy = entropy_tensor[:original_batch_size]

                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl_mean = stats["effective_kl"]
                        if self.is_multi_gpu:
                            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                            kl_mean /= self.gpu_world_size
                        if self.gpu_global_rank == 0:
                            if kl_mean > self.desired_kl * 2.0:
                                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                            elif 0.0 < kl_mean < self.desired_kl / 2.0:
                                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        if self.is_multi_gpu:
                            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                            torch.distributed.broadcast(lr_tensor, src=0)
                            self.learning_rate = lr_tensor.item()
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate

                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(
                        -self.clip_param, self.clip_param
                    )
                    value_losses = (values - batch.returns).pow(2)
                    value_losses_clipped = (value_clipped - batch.returns).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (batch.returns - values).pow(2).mean()

                loss = (
                    surrogate_loss
                    + self.value_loss_coef * value_loss
                    - self.entropy_coef * entropy.mean()
                )

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy.mean().item())
            for k, v in stats.items():
                if k in ("effective_kl", "ratio_expert", "ratio_router"):
                    continue
                diag_sums[k] = diag_sums.get(k, 0.0) + float(v.item())

        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)  # type: ignore

        num_updates = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
        }
        for k, v in diag_sums.items():
            loss_dict[k] = v / num_updates

        self.storage.clear()
        return loss_dict

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> MAPOPPO:
        alg_class, alg_cfg = resolve_class(copy.deepcopy(cfg["algorithm"]))
        actor_class, actor_cfg = resolve_class(copy.deepcopy(cfg["actor"]))
        critic_class, critic_cfg = resolve_class(copy.deepcopy(cfg["critic"]))

        default_sets = ["actor", "critic"]
        if "rnd_cfg" in alg_cfg and alg_cfg["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        alg_cfg = resolve_rnd_config(alg_cfg, obs, cfg["obs_groups"], env)
        alg_cfg = resolve_symmetry_config(alg_cfg, env)

        actor: MoEActorModel = actor_class(
            obs, cfg["obs_groups"], "actor", env.num_actions, **actor_cfg
        ).to(device)
        print(f"Actor Model: {actor}")
        alg_cfg.pop("share_cnn_encoders", None)
        critic = critic_class(obs, cfg["obs_groups"], "critic", 1, **critic_cfg).to(device)
        print(f"Critic Model: {critic}")

        storage = MAPORolloutStorage(
            "rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device
        )
        alg: MAPOPPO = alg_class(
            actor, critic, storage, device=device, **alg_cfg, multi_gpu_cfg=cfg.get("multi_gpu")
        )
        alg.compile(cfg.get("torch_compile_mode"))
        return alg
