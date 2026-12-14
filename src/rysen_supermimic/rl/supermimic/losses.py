"""SuperMimic World Model, FailureHead, and Critic loss computation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .dynamics import WorldModel
from .failure_head import FailureHead
from .task_adapter import TaskAdapter


def compute_wm_and_failure_losses(
    adapter: TaskAdapter,
    wm: WorldModel,
    fail_head: FailureHead,
    batch: dict[str, torch.Tensor],
    simulator_context: torch.Tensor,
    *,
    state_weight: float = 1.0,
    contact_weight: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Evaluate open-loop multi-step rollout loss for WorldModel and FailureHead."""
    window = batch["mask"].shape[1]
    memory = adapter.unflatten_memory(batch["m"][:, 0])
    auxiliary = batch["aux"][:, 0]
    x = batch["x"][:, 0]
    std = torch.maximum(wm.delta_norm.std(), wm.error_floor)

    state_losses = []
    contact_losses = []
    total_losses = []
    pred_fail_features = []

    for j in range(window):
        dyn = adapter.dynamics_features(x, simulator_context, adapter.disturbance(auxiliary))
        x1, contact_logits = wm(x, batch["u"][:, j], dyn)
        state_loss = (adapter.difference(x1, batch["x1"][:, j]) / std).square().mean(dim=-1)
        contact_loss = F.binary_cross_entropy_with_logits(
            contact_logits, batch["contact"][:, j], reduction="none"
        ).sum(dim=-1)
        total_losses.append(state_weight * state_loss + contact_weight * contact_loss)
        state_losses.append(state_loss)
        contact_losses.append(contact_loss)

        tau = adapter.pd_torque(x, batch["u"][:, j], simulator_context, memory=memory)
        _, aux_counter, _ = adapter.rewards(
            x1, memory, batch["action"][:, j], batch["c"][:, j], contact_logits.sigmoid(), tau, soft=True
        )
        memory = adapter.advance_memory(
            x1, memory, batch["action"][:, j], batch["c"][:, j], aux_counter, soft=True
        )
        ctx = adapter.failure_context(x1.detach(), memory, auxiliary, simulator_context)
        pred_fail_features.append(fail_head.features(x1.detach(), ctx))
        auxiliary = batch["aux"][:, min(j + 1, window - 1)]
        x = x1 + batch["push"][:, j]

    mask = batch["mask"]
    denom = mask.sum().clamp_min(1.0)
    wm_loss = (torch.stack(total_losses, dim=1) * mask).sum() / mask.shape[0]
    mean_state = (torch.stack(state_losses, dim=1) * mask).sum() / denom
    mean_contact = (torch.stack(contact_losses, dim=1) * mask).sum() / denom

    with torch.no_grad():
        B, T = batch["x1"].shape[:2]
        flat_x1 = batch["x1"].reshape(B * T, -1)
        flat_m = adapter.unflatten_memory(batch["m"].reshape(B * T, -1))
        flat_aux = batch["aux"].reshape(B * T, -1)
        flat_sim = simulator_context[:, None].expand(-1, T, -1).reshape(B * T, -1)
        true_ctx = adapter.failure_context(flat_x1, flat_m, flat_aux, flat_sim)
        true_feat = fail_head.features(flat_x1, true_ctx).reshape(B, T, -1)

    pred_feat = torch.stack(pred_fail_features, dim=1).detach()
    logit_true = fail_head(true_feat)
    logit_pred = fail_head(pred_feat)
    label = batch["terminated"].float()
    fail_loss = (
        (
            F.binary_cross_entropy_with_logits(logit_true, label, reduction="none")
            + F.binary_cross_entropy_with_logits(logit_pred, label, reduction="none")
        )
        * mask
        * batch["importance"]
    ).sum() / (2.0 * denom)

    stats = {
        "wm_loss": float(wm_loss.detach()),
        "state_loss": float(mean_state.detach()),
        "contact_loss": float(mean_contact.detach()),
        "failure_loss": float(fail_loss.detach()),
    }
    return wm_loss, fail_loss, stats
