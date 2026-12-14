"""Unified policy loader & sequential multi-skill runner for Rubik manipulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..assets.hand import APEX_ACTIVE_JOINTS, expand_active_to_21, extract_active_16
from ..common.tactile import extract_tactile_619_normal
from ..rl.supermimic.actor import DeterministicActor, GaussianPPOActor
from ..rl.supermimic.tactile_encoders import StudentActor
from .recovery import compute_recovery_q16
from .rubik_solver import RubikSolver
from .transition import blend_target_q16, is_cube_settled


@dataclass
class PolicyHolder:
    """Inference wrapper supporting SuperMimic DeterministicActor, PPO GaussianActor, and Tactile StudentActor."""

    module: torch.nn.Module
    kind: str  # "deterministic", "ppo", "student"
    tactile_mode: str = "none"
    tactile_sensor_name: str = "tactile_619_obj"

    @torch.inference_mode()
    def act(self, obs: dict[str, torch.Tensor], env: Any = None) -> torch.Tensor:
        pol = obs["policy"]
        if self.kind == "student":
            assert env is not None
            tac = extract_tactile_619_normal(env, sensor_name=self.tactile_sensor_name)
            return self.module(pol, tac)
        if self.kind == "ppo":
            return self.module.mean(pol).clamp(-1.0, 1.0)
        return self.module(pol)


def load_policy_from_checkpoint(checkpoint_path: str | Path, device: str = "cuda:0") -> tuple[PolicyHolder, dict[str, Any]]:
    """Load trained actor weights from a format_version=5 SuperMimic/PPO/Distill checkpoint."""
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    extra = ckpt.get("extra", {})
    modules = ckpt.get("modules", {})
    obs_dim = int(ckpt.get("obs_dim", extra.get("obs_dim")))
    act_dim = int(ckpt.get("action_dim", extra.get("act_dim")))
    actor_hidden = tuple(cfg.get("actor_hidden", extra.get("actor_hidden", (256, 256, 128))))
    algo = str(ckpt.get("algorithm", cfg.get("algorithm", extra.get("algorithm", "supermimic"))))

    if "student" in modules or algo == "distill":
        tactile_mode = str(ckpt.get("tactile_mode", cfg.get("tactile_mode", "none")))
        embed_dim = int(cfg.get("tactile_embed_dim", 64))
        history_len = int(cfg.get("tactile_history", 1))
        sensor_name = str(cfg.get("tactile_sensor_name", "tactile_619_obj"))
        net = StudentActor(
            obs_dim,
            act_dim,
            encoder_mode=tactile_mode,  # type: ignore[arg-type]
            tactile_history=history_len,
            tactile_embed_dim=embed_dim,
            hidden=actor_hidden,
        ).to(device)
        net.load_state_dict(modules["student"])
        net.eval()
        return PolicyHolder(net, kind="student", tactile_mode=tactile_mode, tactile_sensor_name=sensor_name), ckpt

    actor_sd = modules["actor"]
    bias_tensors = [v for k, v in actor_sd.items() if k.endswith(".bias") and k.startswith("net.")]
    is_gaussian = bool(bias_tensors) and bias_tensors[-1].numel() == 2 * act_dim
    if is_gaussian:
        net = GaussianPPOActor(obs_dim, act_dim, hidden=actor_hidden).to(device)
        net.load_state_dict(actor_sd)
        net.eval()
        return PolicyHolder(net, kind="ppo"), ckpt

    net = DeterministicActor(obs_dim, act_dim, hidden=actor_hidden).to(device)
    net.load_state_dict(actor_sd)
    net.eval()
    return PolicyHolder(net, kind="deterministic"), ckpt


class SkillManager:
    """Orchestrate multi-move Rubik manipulation by alternating ``cube-reorient`` and ``rubik-turn``."""

    def __init__(
        self,
        reorient_ckpt: str | Path,
        turn_ckpt: str | Path,
        *,
        device: str = "cuda:0",
    ) -> None:
        self.device = device
        self.reorient_policy, _ = load_policy_from_checkpoint(reorient_ckpt, device=device)
        self.turn_policy, _ = load_policy_from_checkpoint(turn_ckpt, device=device)
        self.solver = RubikSolver()

    @torch.inference_mode()
    def run_sequence(
        self,
        moves: str = "U R'",
        *,
        num_envs: int = 8,
        reorient_steps: int = 140,
        turn_steps: int = 120,
        settle_steps: int = 10,
        video_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run a planned Rubik move sequence in simulation, returning per-step/move metrics."""
        from ..registry import build_task_env_and_adapter

        plan = self.solver.plan(moves)
        env_reorient, _ = build_task_env_and_adapter(
            "cube-reorient", num_envs=num_envs, device=self.device, play=True, tactiles_619=False
        )
        env_turn, _ = build_task_env_and_adapter(
            "rubik-turn", num_envs=num_envs, device=self.device, play=True, tactiles_619=True,
            render_mode="rgb_array" if video_path is not None else None,
        )

        frames: list[np.ndarray] = []
        move_results: list[dict[str, float | str]] = []
        obs_r, _ = env_reorient.reset()
        obs_t, _ = env_turn.reset()

        robot_r = env_reorient.scene["robot"]
        cube_r = env_reorient.scene["object"]
        cmd_r = env_reorient.command_manager.get_term("reorient_command")

        robot_t = env_turn.scene["robot"]
        cube_t = env_turn.scene["object"]
        cmd_t = env_turn.command_manager.get_term("rubik_command")

        prev_q16 = extract_active_16(robot_r.data.joint_pos)

        for idx, step_plan in enumerate(plan):
            # 1. Face alignment phase via cube-reorient.
            target_q = torch.as_tensor(step_plan["target_quat"], device=self.device, dtype=torch.float32)
            cmd_r.goal_quat_w[:] = target_q.unsqueeze(0).expand(num_envs, 4)

            # Warm hand state sync into reorient env if coming from previous move.
            if idx > 0:
                q21 = expand_active_to_21(prev_q16)
                robot_r.write_joint_state_to_sim(q21, torch.zeros_like(q21))

            reorient_ok = 0.0
            for t in range(reorient_steps):
                act = self.reorient_policy.act(obs_r, env_reorient)
                if t < 6:
                    # Smooth transition across skill boundary.
                    blend_alpha = (t + 1) / 6.0
                    cur_q16 = extract_active_16(robot_r.data.joint_pos)
                    act = blend_target_q16(prev_q16 - cur_q16, act, blend_alpha)
                obs_r, _, term_r, _, _ = env_reorient.step(act)
                if torch.any(term_r):
                    obs_r, _ = env_reorient.reset(env_ids=torch.nonzero(term_r, as_tuple=False).squeeze(-1))

            err_r = env_reorient.extras.get("log", {})
            rot_err_deg = float(err_r.get("cube/rot_err_deg", 99.0))
            reorient_ok = float(rot_err_deg < 28.0)

            # Transfer joint posture into rubik-turn env with upright base aligned to start.
            q16_after_reorient = extract_active_16(robot_r.data.joint_pos)
            prev_q16 = q16_after_reorient
            q21_t = expand_active_to_21(q16_after_reorient)
            # Keep rubik hinge at current reset state for the next face turn, preserving hand grasp continuity.
            cmd_t.target_delta[:] = float(step_plan["turn_rad"])
            cmd_t.initial_angle[:] = cube_t.data.joint_pos[:, cmd_t.hinge_id]

            # Guarded settle/recovery step if cube drifted during transfer.
            c_pos = cube_t.data.root_link_pos_w
            rec_q16 = compute_recovery_q16(q16_after_reorient, c_pos)
            settled = is_cube_settled(cube_r.data.root_link_lin_vel_w, cube_r.data.root_link_ang_vel_w)
            init_q16 = torch.where(settled.unsqueeze(-1), q16_after_reorient, rec_q16)
            robot_t.write_joint_state_to_sim(expand_active_to_21(init_q16), torch.zeros_like(q21_t))

            for t in range(turn_steps + settle_steps):
                act = self.turn_policy.act(obs_t, env_turn)
                if t >= turn_steps:
                    act = act * 0.25
                obs_t, _, _, _, _ = env_turn.step(act)
                if video_path is not None and (t % 2 == 0):
                    frame = env_turn.render()
                    if frame is not None:
                        frames.append(frame)

            hinge_err = float(
                torch.abs(cmd_t.angle_error)
                .rad2deg()
                .mean()
                .item()
            )
            prev_q16 = extract_active_16(robot_t.data.joint_pos)
            move_results.append(
                {
                    "notation": str(step_plan["notation"]),
                    "reorient_rot_err_deg": rot_err_deg,
                    "reorient_ok": reorient_ok,
                    "turn_hinge_err_deg": hinge_err,
                    "turn_ok": float(hinge_err < 25.0),
                }
            )

        if video_path is not None and frames:
            import imageio.v3 as iio

            out_v = Path(video_path)
            out_v.parent.mkdir(parents=True, exist_ok=True)
            iio.imwrite(out_v, np.stack(frames, axis=0), fps=25)

        env_reorient.close()
        env_turn.close()
        return {
            "moves": moves,
            "num_moves": len(move_results),
            "turn_success_rate": float(np.mean([m["turn_ok"] for m in move_results])) if move_results else 0.0,
            "reorient_success_rate": float(np.mean([m["reorient_ok"] for m in move_results])) if move_results else 0.0,
            "details": move_results,
        }
