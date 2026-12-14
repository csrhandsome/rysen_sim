"""Abstract TaskAdapter contract decoupling SuperMimic from specific task schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class TaskAdapter(ABC):
    """Bridges an MJLab simulation environment and the differentiable SuperMimic loop."""

    state_dim: int
    delta_dim: int
    action_dim: int
    contact_dim: int
    dynamics_dim: int
    context_dim: int
    critic_dim: int
    obs_dim: int

    @abstractmethod
    def delta_error_floor(self) -> torch.Tensor:
        """Minimum per-delta-dimension standard deviation floor [delta_dim]."""

    @abstractmethod
    def integrate(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Integrate predicted delta onto physical state x."""

    @abstractmethod
    def difference(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute residual target - x in delta space."""

    @abstractmethod
    def refresh_frame(self) -> None:
        """Refresh palm/reference transforms from simulator."""

    @abstractmethod
    def state(self) -> torch.Tensor:
        """Extract current physical state [B, state_dim]."""

    @abstractmethod
    def contact(self) -> torch.Tensor:
        """Extract current binary contact vector [B, contact_dim]."""

    @abstractmethod
    def context(self) -> torch.Tensor:
        """Static per-env simulator context xi [B, xi_dim]."""

    @abstractmethod
    def auxiliary(self) -> torch.Tensor:
        """Exogenous non-learned step metadata (wrenches, palm rot, etc.) [B, aux_dim]."""

    @abstractmethod
    def disturbance(self, auxiliary: torch.Tensor) -> torch.Tensor:
        """Extract disturbance vector from auxiliary [B, dist_dim]."""

    @abstractmethod
    def memory(self) -> dict[str, torch.Tensor]:
        """Extract current non-physical controller/command memory."""

    @abstractmethod
    def flatten_memory(self, memory: dict[str, torch.Tensor]) -> torch.Tensor:
        """Pack memory dict into [B, mem_dim]."""

    @abstractmethod
    def unflatten_memory(self, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        """Unpack [B, mem_dim] back into memory dict."""

    @abstractmethod
    def executed_target(self) -> torch.Tensor:
        """Return executed actuator target u_t [B, action_dim]."""

    @abstractmethod
    def control_target(
        self,
        action: torch.Tensor,
        memory: dict[str, torch.Tensor],
        encoder_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable controller returning (controller_state, executed_target_u)."""

    @abstractmethod
    def pd_torque(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        simulator_context: torch.Tensor,
        memory: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Analytic actuator torque at pre-step state."""

    @abstractmethod
    def dynamics_features(
        self,
        x: torch.Tensor,
        simulator_context: torch.Tensor,
        disturbance: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble WorldModel input features [B, dynamics_dim]."""

    @abstractmethod
    def rewards(
        self,
        x1: torch.Tensor,
        memory: dict[str, torch.Tensor],
        action: torch.Tensor,
        ctrl_state: torch.Tensor,
        contact: torch.Tensor,
        torque: torch.Tensor,
        *,
        soft: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Differentiable analytic reward returning (total_reward, next_aux_counter, term_dict)."""

    @abstractmethod
    def termination(self, x1: torch.Tensor, memory: dict[str, torch.Tensor]) -> torch.Tensor:
        """Soft differentiable termination probability in [0, 1]."""

    @abstractmethod
    def command_step(
        self,
        x1: torch.Tensor,
        memory: dict[str, torch.Tensor],
        next_goal: torch.Tensor | None = None,
        *,
        soft: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Advance deterministic/analytic command and controller memory by one step."""

    @abstractmethod
    def advance_memory(
        self,
        x1: torch.Tensor,
        memory: dict[str, torch.Tensor],
        action: torch.Tensor,
        ctrl_state: torch.Tensor,
        aux_counter: torch.Tensor,
        next_goal: torch.Tensor | None = None,
        *,
        soft: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Update all memory fields across one control step."""

    @abstractmethod
    def policy_observation(
        self,
        x: torch.Tensor,
        memory: dict[str, torch.Tensor],
        auxiliary: torch.Tensor,
        *,
        noisy: bool = True,
    ) -> torch.Tensor:
        """Reconstruct policy observation [B, obs_dim] during imagination."""

    def history_from_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Unpack flattened policy observation [B, obs_dim] into [B, H_obs, frame_dim]."""
        return obs.unsqueeze(1)

    def flatten_history(self, history: torch.Tensor) -> torch.Tensor:
        """Pack observation history [B, H_obs, frame_dim] into policy input [B, obs_dim]."""
        return history[:, -1]

    @abstractmethod
    def failure_context(
        self,
        x: torch.Tensor,
        memory: dict[str, torch.Tensor],
        auxiliary: torch.Tensor,
        simulator_context: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble FailureHead privileged context [B, context_dim]."""

    @abstractmethod
    def critic_observation(self, failure_context: torch.Tensor) -> torch.Tensor:
        """Extract Critic input [B, critic_dim] from failure_context."""

    @abstractmethod
    def attach_capture(self) -> None:
        """Wrap simulator reward phase to record exact post-physics transitions."""

    @abstractmethod
    def detach_capture(self) -> None:
        """Restore original simulator hooks."""
