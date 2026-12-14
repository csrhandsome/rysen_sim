"""Diagnostic suite for Rysen APEX cube-reorient: parity, WM rollout error, and 6-axis evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_error_magnitude, quat_from_angle_axis, quat_mul

from rysen_supermimic.common.rotations import angle_error_mat
from rysen_supermimic.registry import build_task_env_and_adapter
from rysen_supermimic.rl.supermimic.dynamics import WorldModel
from rysen_supermimic.skills.manager import load_policy_from_checkpoint


def _read_sim_counts(env) -> tuple[int, int]:
    """Read total nacon and max per-world nefc from mjlab / mujoco_warp data."""
    data = getattr(env.sim, "wp_data", None) or env.sim.data
    ncon_raw = getattr(data, "nacon", None) or getattr(data, "ncon", None)
    nefc_raw = getattr(data, "nefc", None)

    def _to_max(val) -> int:
        if val is None:
            return -1
        if isinstance(val, torch.Tensor):
            return int(val.max().item())
        if hasattr(val, "numpy"):
            return int(val.numpy().max())
        return int(val)

    return _to_max(ncon_raw), _to_max(nefc_raw)


@torch.inference_mode()
def run_parity(num_envs: int = 32, steps: int = 20, device: str = "cuda:0") -> dict:
    env, adapter = build_task_env_and_adapter("cube-reorient", num_envs=num_envs, device=device, play=True)
    env.cfg.auto_reset = False
    adapter.attach_capture()

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    torch.manual_seed(0)

    obs_errs: list[float] = []
    critic_errs: list[float] = []
    ctrl_errs: list[float] = []
    rew_tot_errs: list[float] = []
    term_errs: dict[str, list[float]] = {}
    mem_errs: dict[str, list[float]] = {}
    max_ncon = 0
    max_nefc = 0

    bias = (
        env.scene["robot"].data.encoder_bias[:, env.scene["robot"].indexing.ctrl_ids]
        if hasattr(env.scene["robot"].data, "encoder_bias")
        else torch.zeros((num_envs, adapter.action_dim), device=device)
    )

    for _ in range(steps):
        adapter.refresh_frame()
        x = adapter.state()
        m = adapter.memory()
        aux = adapter.auxiliary()

        pred_obs_frame = adapter.policy_observation(x, m, aux, noisy=False)
        if hasattr(adapter, "history_from_obs"):
            real_obs_frame = adapter.history_from_obs(obs)[:, -1]
        else:
            real_obs_frame = obs
        if pred_obs_frame.shape == real_obs_frame.shape:
            obs_errs.append(float((pred_obs_frame - real_obs_frame).abs().max().item()))

        if "critic" in obs_dict:
            pred_c = adapter.failure_context(x, m, aux, adapter.context())[..., : adapter.critic_dim]
            real_c = obs_dict["critic"]
            if pred_c.shape == real_c.shape:
                critic_errs.append(float((pred_c - real_c).abs().max().item()))

        action = (0.3 * torch.randn((num_envs, adapter.action_dim), device=device)).clamp(-1.0, 1.0)
        pred_c, pred_u = adapter.control_target(action, m, bias)

        next_dict, reward, terminated, truncated, _ = env.step(action)
        cap = adapter.reward_snapshot
        assert cap is not None
        exec_u = adapter.executed_target()
        ctrl_errs.append(float((pred_u - exec_u).abs().max().item()))

        ncon_step, nefc_step = _read_sim_counts(env)
        max_ncon = max(max_ncon, ncon_step)
        max_nefc = max(max_nefc, nefc_step)

        c_real = env.action_manager.get_term("joint_pos").processed_action.clone()
        an_rew, aux_counter, an_terms = adapter.rewards(
            cap["physics"], m, action, c_real, cap["contact"], cap["torque"], soft=False
        )
        rew_tot_errs.append(float((an_rew - cap["reward"]).abs().mean().item()))

        scale = env.step_dt if getattr(env.reward_manager, "_scale_by_dt", True) else 1.0
        real_terms = {
            name: env.reward_manager._step_reward[:, idx].clone() * scale
            for idx, name in enumerate(env.reward_manager._term_names)
        }
        for name in sorted(set(an_terms.keys()) | set(real_terms.keys())):
            if name in an_terms and name in real_terms:
                diff = float((an_terms[name] - real_terms[name]).abs().mean().item())
            elif name in an_terms:
                diff = float(an_terms[name].abs().mean().item())
            else:
                diff = float(real_terms[name].abs().mean().item())
            term_errs.setdefault(name, []).append(diff)

        done = terminated | truncated
        alive = ~done
        if alive.any():
            adapter.refresh_frame()
            post_m = adapter.memory()
            pred_next_m = adapter.advance_memory(
                cap["physics"],
                m,
                action,
                c_real,
                aux_counter,
                next_goal=post_m["goal"].reshape(-1, 3, 3),
                soft=False,
            )
            for k in ("c1", "a1", "a2", "hold", "cage", "age"):
                if k in pred_next_m and k in post_m:
                    d = float((pred_next_m[k][alive] - post_m[k][alive]).abs().max().item())
                    mem_errs.setdefault(k, []).append(d)

        obs = next_dict["policy"]
        obs_dict = next_dict
        done_ids = done.nonzero(as_tuple=False).flatten()
        if done_ids.numel():
            post, _ = env.reset(env_ids=done_ids)
            obs = torch.where(done[:, None], post["policy"], obs)
            obs_dict = {"policy": obs, "critic": torch.where(done[:, None], post["critic"], obs_dict["critic"])}

    nconmax = int(env.sim.cfg.nconmax or 0)
    njmax = int(env.sim.cfg.njmax or 0)
    adapter.detach_capture()
    env.close()

    res = {
        "mode": "parity",
        "num_envs": num_envs,
        "steps": steps,
        "obs_dim": int(obs.shape[-1]),
        "obs_max_abs_err": max(obs_errs) if obs_errs else -1.0,
        "critic_obs_max_abs_err": max(critic_errs) if critic_errs else -1.0,
        "ctrl_max_abs_err": max(ctrl_errs) if ctrl_errs else 0.0,
        "reward_parity_total_mean": sum(rew_tot_errs) / max(len(rew_tot_errs), 1),
        "reward_parity_total_max": max(rew_tot_errs) if rew_tot_errs else 0.0,
        "reward_term_mae": {k: sum(v) / len(v) for k, v in term_errs.items()},
        "mem_max_abs_err": {k: max(v) for k, v in mem_errs.items()},
        "max_ncon": max_ncon,
        "nconmax": nconmax,
        "max_nefc": max_nefc,
        "njmax": njmax,
    }
    return res


@torch.inference_mode()
def run_wm_error(
    checkpoint: str | Path,
    num_envs: int = 32,
    horizons: tuple[int, ...] = (1, 5, 10, 24),
    rollout_steps: int = 40,
    device: str = "cuda:0",
) -> dict:
    ckpt = torch.load(Path(checkpoint), map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("config", {})
    wm_hidden = tuple(ckpt_cfg.get("wm_hidden", (512, 512, 512)))
    amp = bool(ckpt_cfg.get("amp", True))

    policy, _ = load_policy_from_checkpoint(checkpoint, device=device)
    env, adapter = build_task_env_and_adapter("cube-reorient", num_envs=num_envs, device=device, play=True)
    env.cfg.auto_reset = False
    adapter.attach_capture()

    wm = WorldModel(adapter, hidden=wm_hidden, amp=amp).to(device)
    wm.load_state_dict(ckpt["modules"]["wm"])
    wm.eval()

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    xi = adapter.context()

    xs, x1s, pushes, us, auxs, contacts, valids, dones = [], [], [], [], [], [], [], []
    for _ in range(rollout_steps):
        adapter.refresh_frame()
        x = adapter.state()
        aux = adapter.auxiliary()
        action = policy.act(obs_dict, env)

        next_dict, _rew, term, trunc, _ = env.step(action)
        cap = adapter.reward_snapshot
        assert cap is not None
        u = adapter.executed_target()
        next_x = adapter.state()
        done = term | trunc
        valid = (~cap["nan"]) & torch.isfinite(x).all(-1) & torch.isfinite(cap["physics"]).all(-1)

        xs.append(x)
        x1s.append(cap["physics"])
        pushes.append(next_x - cap["physics"])
        us.append(u)
        auxs.append(aux)
        contacts.append(cap["contact"])
        valids.append(valid)
        dones.append(done)

        obs_dict = next_dict
        done_ids = done.nonzero(as_tuple=False).flatten()
        if done_ids.numel():
            post, _ = env.reset(env_ids=done_ids)
            obs_dict = {"policy": torch.where(done[:, None], post["policy"], obs_dict["policy"])}

    adapter.detach_capture()
    env.close()

    xs_t = torch.stack(xs, dim=1)          # [N, T, state_dim]
    x1s_t = torch.stack(x1s, dim=1)
    pushes_t = torch.stack(pushes, dim=1)
    us_t = torch.stack(us, dim=1)
    auxs_t = torch.stack(auxs, dim=1)
    contacts_t = torch.stack(contacts, dim=1)
    valids_t = torch.stack(valids, dim=1)
    dones_t = torch.stack(dones, dim=1)

    max_h = max(horizons)
    if rollout_steps <= max_h:
        raise ValueError(f"rollout_steps={rollout_steps} must exceed max horizon={max_h}")

    results_by_h: dict[str, dict[str, float]] = {}
    for h in horizons:
        q_errs, p_errs, r_errs, bces, tp_sum, fp_sum, fn_sum = [], [], [], [], 0.0, 0.0, 0.0
        n_windows = 0
        for t0 in range(rollout_steps - h):
            # Window [t0, t0+h) valid if all steps valid and no done before last step.
            win_valid = valids_t[:, t0 : t0 + h].all(dim=1)
            if h > 1:
                win_valid &= ~(dones_t[:, t0 : t0 + h - 1].any(dim=1))
            if not win_valid.any():
                continue
            idx = win_valid.nonzero(as_tuple=False).squeeze(-1)
            x_cur = xs_t[idx, t0]
            sim_ctx = xi[idx]
            c_logits = None
            for j in range(h):
                dyn = adapter.dynamics_features(x_cur, sim_ctx, adapter.disturbance(auxs_t[idx, t0 + j]))
                x_pred, c_logits = wm(x_cur, us_t[idx, t0 + j], dyn)
                x_cur = x_pred + pushes_t[idx, t0 + j]
            x_true = x1s_t[idx, t0 + h - 1]
            c_true = contacts_t[idx, t0 + h - 1]

            q_pred, _, p_pred, r_pred, _, _ = adapter._unpack(x_pred)
            q_gt, _, p_gt, r_gt, _, _ = adapter._unpack(x_true)
            q_errs.append(float((q_pred - q_gt).abs().mean().item()))
            p_errs.append(float((p_pred - p_gt).norm(dim=-1).mean().item() * 1000.0))
            r_errs.append(float(angle_error_mat(r_pred, r_gt).mean().item() * (180.0 / math.pi)))
            assert c_logits is not None
            bce = torch.nn.functional.binary_cross_entropy_with_logits(c_logits, c_true).item()
            bces.append(float(bce))
            c_pred_bin = c_logits.sigmoid() > 0.5
            c_gt_bin = c_true > 0.5
            tp_sum += float((c_pred_bin & c_gt_bin).sum().item())
            fp_sum += float((c_pred_bin & ~c_gt_bin).sum().item())
            fn_sum += float((~c_pred_bin & c_gt_bin).sum().item())
            n_windows += int(idx.numel())

        prec = tp_sum / max(tp_sum + fp_sum, 1.0)
        rec = tp_sum / max(tp_sum + fn_sum, 1.0)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
        results_by_h[str(h)] = {
            "num_windows": n_windows,
            "q_mae_rad": sum(q_errs) / max(len(q_errs), 1),
            "cube_pos_mae_mm": sum(p_errs) / max(len(p_errs), 1),
            "cube_rot_mae_deg": sum(r_errs) / max(len(r_errs), 1),
            "contact_bce": sum(bces) / max(len(bces), 1),
            "contact_f1": f1,
        }

    return {
        "mode": "wm-error",
        "checkpoint": str(checkpoint),
        "ckpt_iteration": int(ckpt.get("iteration", -1)),
        "horizons": results_by_h,
    }


@torch.inference_mode()
def run_six_axis(
    checkpoint: str | Path,
    envs_per_axis: int = 20,
    max_steps: int = 400,
    device: str = "cuda:0",
) -> dict:
    axis_names = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
    axes = torch.tensor(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        device=device,
        dtype=torch.float32,
    )
    num_envs = 6 * envs_per_axis
    policy, ckpt = load_policy_from_checkpoint(checkpoint, device=device)
    env, adapter = build_task_env_and_adapter("cube-reorient", num_envs=num_envs, device=device, play=True)

    env.reset()
    cmd = env.command_manager.get_term("reorient_command")
    obj = env.scene["object"]

    axis_ids = torch.arange(6, device=device).repeat_interleave(envs_per_axis)
    ang = torch.full((num_envs,), 0.5 * math.pi, device=device)
    delta_q = quat_from_angle_axis(ang, axes[axis_ids])
    cmd.goal_quat_w[:] = quat_mul(delta_q, obj.data.root_link_quat_w)
    cmd.prev_ori_err[:] = quat_error_magnitude(obj.data.root_link_quat_w, cmd.goal_quat_w)

    env.observation_manager.reset()
    all_ids = torch.arange(num_envs, device=device)
    obs_dict = env.observation_manager.compute(update_history=True, env_ids=all_ids)

    active = torch.ones(num_envs, dtype=torch.bool, device=device)
    dropped = torch.zeros(num_envs, dtype=torch.bool, device=device)
    min_err_deg = torch.full((num_envs,), 180.0, device=device)
    goals_reached = torch.zeros(num_envs, device=device)

    palm_sensor_name = (
        "palm_proximal_contact"
        if "palm_proximal_contact" in env.scene.sensors
        else ("palm_object_contact" if "palm_object_contact" in env.scene.sensors else None)
    )
    distal_sensor_name = (
        "distal_object_contact"
        if "distal_object_contact" in env.scene.sensors
        else ("pad_object_contact" if "pad_object_contact" in env.scene.sensors else None)
    )
    finger_sensor_name = (
        "tip_object_contact"
        if "tip_object_contact" in env.scene.sensors
        else ("pad_object_contact" if "pad_object_contact" in env.scene.sensors else None)
    )

    palm_sum = torch.zeros(num_envs, device=device)
    distal_sum = torch.zeros(num_envs, device=device)
    fingers_sum = torch.zeros(num_envs, device=device)
    palm_x_sum = torch.zeros(num_envs, device=device)
    step_cnt = torch.zeros(num_envs, device=device)

    for _ in range(max_steps):
        action = policy.act(obs_dict, env)
        obs_dict, _rew, term, trunc, _ = env.step(action)

        err_deg = quat_error_magnitude(obj.data.root_link_quat_w, cmd.goal_quat_w) * (180.0 / math.pi)
        min_err_deg = torch.where(active, torch.minimum(min_err_deg, err_deg), min_err_deg)
        goals_reached = torch.where(active, cmd.goal_reach_count.float(), goals_reached)

        adapter.refresh_frame()
        p_local = adapter._unpack(adapter.state())[2]
        palm_x_sum += torch.where(active, p_local[:, 0] * 1000.0, 0.0)

        if palm_sensor_name is not None:
            p_in = (env.scene[palm_sensor_name].data.found > 0).any(dim=-1).float()
            palm_sum += torch.where(active, p_in, 0.0)
        if distal_sensor_name is not None:
            d_in = (env.scene[distal_sensor_name].data.found > 0).any(dim=-1).float()
            distal_sum += torch.where(active, d_in, 0.0)
        if finger_sensor_name is not None:
            f_cnt = (env.scene[finger_sensor_name].data.found > 0).float().sum(dim=-1)
            fingers_sum += torch.where(active, f_cnt, 0.0)

        step_cnt += active.float()
        newly_done = term | trunc
        dropped |= term & active
        active &= ~newly_done
        if not active.any():
            break

    env.close()

    per_axis: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(axis_names):
        m = axis_ids == idx
        denom = step_cnt[m].clamp_min(1.0)
        per_axis[name] = {
            "mean_min_err_deg": float(min_err_deg[m].mean().item()),
            "best_err_deg": float(min_err_deg[m].min().item()),
            "reach_rate_25deg": float(((min_err_deg[m] < 25.0) | (goals_reached[m] >= 1.0)).float().mean().item()),
            "reach_rate_12deg": float(((min_err_deg[m] < 12.0) | (goals_reached[m] >= 1.0)).float().mean().item()),
            "drop_rate": float(dropped[m].float().mean().item()),
            "palm_contact_frac": float((palm_sum[m] / denom).mean().item()) if palm_sensor_name else -1.0,
            "distal_contact_frac": float((distal_sum[m] / denom).mean().item()) if distal_sensor_name else -1.0,
            "mean_active_fingers": float((fingers_sum[m] / denom).mean().item()) if finger_sensor_name else -1.0,
            "mean_cube_palm_x_mm": float((palm_x_sum[m] / denom).mean().item()),
        }

    return {
        "mode": "six-axis",
        "checkpoint": str(checkpoint),
        "policy_kind": policy.kind,
        "ckpt_iteration": int(ckpt.get("iteration", -1)),
        "envs_per_axis": envs_per_axis,
        "overall": {
            "mean_min_err_deg": float(min_err_deg.mean().item()),
            "reach_rate_25deg": float(((min_err_deg < 25.0) | (goals_reached >= 1.0)).float().mean().item()),
            "reach_rate_12deg": float(((min_err_deg < 12.0) | (goals_reached >= 1.0)).float().mean().item()),
            "drop_rate": float(dropped.float().mean().item()),
            "mean_cube_palm_x_mm": float((palm_x_sum / step_cnt.clamp_min(1.0)).mean().item()),
        },
        "per_axis": per_axis,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostics for Rysen APEX cube-reorient.")
    parser.add_argument("--mode", choices=["parity", "wm-error", "six-axis", "all"], required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 10, 24])
    parser.add_argument("--envs-per-axis", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    out: dict = {}
    if args.mode in ("parity", "all"):
        out["parity"] = run_parity(num_envs=args.num_envs, steps=args.steps, device=args.device)
    if args.mode in ("wm-error", "all"):
        if not args.checkpoint:
            parser.error("--checkpoint required for wm-error")
        out["wm_error"] = run_wm_error(
            args.checkpoint, num_envs=args.num_envs, horizons=tuple(args.horizons), device=args.device
        )
    if args.mode in ("six-axis", "all"):
        if not args.checkpoint:
            parser.error("--checkpoint required for six-axis")
        out["six_axis"] = run_six_axis(
            args.checkpoint, envs_per_axis=args.envs_per_axis, max_steps=args.max_steps, device=args.device
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
