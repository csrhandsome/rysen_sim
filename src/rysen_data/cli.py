"""Unified CLI for Stage A-D1 of the Rysen APEX visual-tactile data pipeline."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .dataset.render import render_dataset_showcase
from .dataset.storage import DatasetReader, DatasetWriter, load_reference_npz, save_reference_npz
from .execution.base import ExecutionRequest
from .execution.rl_teacher import RLExecConfig, RLTrackingExecutor, train_rl_teacher
from .execution.scene_builder import build_execution_scene_and_sim
from .execution.scripted import ScriptedExecConfig, ScriptedExecutor
from .grasp.native_synth import NativeApexGraspSynthesizer, SynthConfig
from .planning.motion_planner import MotionPlannerConfig, TrajectoryPlanner
from .registry.grasp_taxonomy import DEFAULT_TAXONOMY_PATH, GraspTaxonomyRegistry, build_grasp_taxonomy_registry
from .registry.object_registry import (
    DEFAULT_DGN5K_ROOT,
    DEFAULT_REGISTRY_DIR,
    ObjectRegistry,
    build_dgn5k_object_registry,
    validate_tabletop_poses_physics,
)
from .robot.apex_model import inspect_native_model
from .schemas import GraspCandidate, ReferenceTrajectory, read_jsonl, write_jsonl


def _cmd_inspect_robot(args: argparse.Namespace) -> None:
    report = inspect_native_model()

    # Verify SE(3) mocap-weld wrist tracking across 4 orientations including +/-90 deg pitch.
    obj_reg_tmp = DEFAULT_REGISTRY_DIR / "object_registry.jsonl"
    import mujoco
    from mjlab.scene import Scene, SceneCfg
    from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
    from .robot.apex_model import add_se3_wrist_weld, build_apex_entity_cfg

    scene_cfg = SceneCfg(
        num_envs=4,
        env_spacing=1.5,
        entities={"robot": build_apex_entity_cfg(with_tactile=True)},
        spec_fn=lambda sc: add_se3_wrist_weld(sc, robot_prefix="robot/", solref=(0.01, 1.0)),
    )
    scene = Scene(scene_cfg, device=args.device)
    mj_model = scene.compile()
    sim = Simulation(
        num_envs=4,
        cfg=SimulationCfg(
            nconmax=2048,
            njmax=8192,
            mujoco=MujocoCfg(timestep=0.002, integrator="implicitfast", cone="elliptic"),
        ),
        model=mj_model,
        device=args.device,
    )
    scene.initialize(sim.mj_model, sim.model, sim.data)
    sim.wp_model.opt.run_rne_postconstraint = True
    sim.create_graph()

    robot = scene["robot"]
    test_rots = [
        Rotation.from_euler("y", 90.0, degrees=True),
        Rotation.from_euler("y", -90.0, degrees=True),
        Rotation.from_euler("xyz", [35.0, -70.0, 120.0], degrees=True),
        Rotation.identity(),
    ]
    target_poses = np.zeros((4, 7), dtype=np.float32)
    for i, r in enumerate(test_rots):
        target_poses[i, :3] = [0.05 * (i - 1.5), 0.02 * i, 0.30]
        target_poses[i, 3:7] = r.as_quat(scalar_first=True)

    target_t = torch.tensor(target_poses, device=args.device, dtype=torch.float32)
    mocap_id = int(sim.mj_model.body_mocapid[sim.mj_model.body("wrist_mocap").id])
    robot.data.write_root_pose(target_t)
    sim.data.mocap_pos[:, mocap_id] = target_t[:, :3]
    sim.data.mocap_quat[:, mocap_id] = target_t[:, 3:7]
    sim.forward()
    for _ in range(50):
        sim.step()
    actual = robot.data.root_link_pose_w.cpu().numpy()
    pos_errs = np.linalg.norm(actual[:, :3] - target_poses[:, :3], axis=-1)
    rot_errs_deg = [
        float(
            np.rad2deg(
                (
                    Rotation.from_quat(actual[i, 3:7], scalar_first=True).inv() * test_rots[i]
                ).magnitude()
            )
        )
        for i in range(4)
    ]
    report["se3_wrist_test"] = {
        "max_pos_err_m": float(pos_errs.max()),
        "max_rot_err_deg": float(max(rot_errs_deg)),
        "pos_errs_m": pos_errs.tolist(),
        "rot_errs_deg": rot_errs_deg,
    }
    print(json.dumps(report, indent=2))


def _cmd_build_registry(args: argparse.Namespace) -> None:
    out_jsonl = Path(args.out_dir) / "object_registry.jsonl"
    out_summary = Path(args.out_dir) / "object_registry_summary.json"
    summary = build_dgn5k_object_registry(
        dgn_root=Path(args.dgn_root),
        output_jsonl=out_jsonl,
        summary_json=out_summary,
    )
    if args.physics_sample > 0:
        phys_stats = validate_tabletop_poses_physics(
            out_jsonl, max_objects=args.physics_sample
        )
        summary["physics_sample_validation"] = phys_stats

    tax_entries = build_grasp_taxonomy_registry(Path(args.out_dir) / "grasp_taxonomy_registry.json")
    summary["grasp_taxonomy"] = {
        "num_types": len(tax_entries),
        "valid_types": [e.grasp_type for e in tax_entries if e.validation_status == "valid"],
        "max_surface_contact_error_m": max(e.surface_contact_error_m for e in tax_entries),
        "all_self_collision_free": all(e.self_collision_free for e in tax_entries),
    }
    print(json.dumps(summary, indent=2))


def _cmd_synthesize_grasps(args: argparse.Namespace) -> None:
    reg = ObjectRegistry.load(Path(args.registry))
    tax_reg = GraspTaxonomyRegistry.load(Path(args.taxonomy))

    if args.object_ids:
        objs = [reg.get(oid) for oid in args.object_ids]
    elif args.diverse_categories:
        objs = reg.sample_diverse(args.num_objects, max_hulls=args.max_hulls, seed=args.seed)
    else:
        objs = reg.valid_records(max_hulls=args.max_hulls)[: args.num_objects]

    if args.grasp_types == ["all"]:
        taxes = [tax_reg.get(t) for t in tax_reg.list_types(valid_only=True)]
    else:
        taxes = [tax_reg.get(t) for t in args.grasp_types]

    synth = NativeApexGraspSynthesizer(
        cfg=SynthConfig(
            device=args.device,
            n_init_points=args.n_init_points,
        ),
        taxonomy_registry=tax_reg,
    )

    all_cands: list[GraspCandidate] = []
    coverage_matrix: dict[str, dict[str, dict]] = {}
    type_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"objects_covered": 0, "candidates": 0})

    for obj in objs:
        cands, stats = synth.generate_candidates(
            obj, taxes, pose_indices=args.pose_indices, max_per_pair=args.max_per_pair
        )
        all_cands.extend(cands)
        coverage_matrix[obj.object_id] = stats
        for gtype, st in stats.items():
            if st["valid"] > 0:
                type_totals[gtype]["objects_covered"] += 1
                type_totals[gtype]["candidates"] += int(st["valid"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "candidates.jsonl", [c.to_dict() for c in all_cands])
    cov_summary = {
        "num_objects": len(objs),
        "num_grasp_types": len(taxes),
        "total_valid_candidates": len(all_cands),
        "objects_with_any_grasp": sum(
            1 for oid, st in coverage_matrix.items() if any(v["valid"] > 0 for v in st.values())
        ),
        "per_grasp_type": dict(type_totals),
        "matrix": coverage_matrix,
    }
    (out_dir / "coverage_matrix.json").write_text(
        json.dumps(cov_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in cov_summary.items() if k != "matrix"}, indent=2))


def _cmd_plan_trajectories(args: argparse.Namespace) -> None:
    reg = ObjectRegistry.load(Path(args.registry))
    tax_reg = GraspTaxonomyRegistry.load(Path(args.taxonomy))
    cands = [GraspCandidate.from_dict(r) for r in read_jsonl(Path(args.candidates))]

    planner = TrajectoryPlanner(
        MotionPlannerConfig(
            control_hz=args.control_hz,
            include_place_release=args.include_place_release,
        )
    )
    rng = np.random.default_rng(args.seed)

    out_dir = Path(args.out) / "references"
    out_dir.mkdir(parents=True, exist_ok=True)

    planned = 0
    failed = 0
    fail_reasons: dict[str, int] = defaultdict(int)
    ref_index: list[dict[str, str]] = []

    for c in cands:
        if c.validation_status != "valid":
            continue
        obj = reg.get(c.object_id)
        tax = tax_reg.get(c.grasp_type)
        for ep_idx in range(args.episodes_per_grasp):
            ref = planner.plan(c, obj, tax, episode_idx=ep_idx, rng=rng)
            if ref.planner_status == "valid":
                planned += 1
                ref_path = out_dir / f"{ref.ref_id}.npz"
                save_reference_npz(ref, ref_path)
                ref_index.append(
                    {
                        "ref_id": ref.ref_id,
                        "grasp_id": ref.grasp_id,
                        "object_id": ref.object_id,
                        "grasp_type": ref.grasp_type,
                        "ref_path": str(ref_path),
                    }
                )
            else:
                failed += 1
                fail_reasons[ref.failure_reason] += 1

    write_jsonl(Path(args.out) / "reference_index.jsonl", ref_index)
    print(
        json.dumps(
            {
                "candidates_input": len(cands),
                "planned_valid": planned,
                "planned_failed": failed,
                "failure_reasons": dict(fail_reasons),
            },
            indent=2,
        )
    )


def _cmd_execute_scripted(args: argparse.Namespace) -> None:
    reg = ObjectRegistry.load(Path(args.registry))
    run_dir = Path(args.run_dir)
    cands = [GraspCandidate.from_dict(r) for r in read_jsonl(run_dir / "candidates.jsonl")]
    cand_by_id = {c.grasp_id: c for c in cands}

    ref_files = sorted((run_dir / "references").glob("*.npz"))
    requests: list[ExecutionRequest] = []
    references: list[ReferenceTrajectory] = []
    for rf in ref_files:
        ref = load_reference_npz(rf)
        references.append(ref)
        requests.append(
            ExecutionRequest(
                episode_id=f"ep_{ref.ref_id}",
                obj=reg.get(ref.object_id),
                grasp=cand_by_id[ref.grasp_id],
                reference=ref,
            )
        )

    executor = ScriptedExecutor(
        ScriptedExecConfig(
            device=args.device,
            max_batch_envs=args.batch_envs,
            include_619=not args.no_619,
        )
    )
    results = executor.execute_batch(requests)
    writer = DatasetWriter(Path(args.out))
    summary = writer.write_bundle(cands, references, results)
    print(json.dumps(summary, indent=2))


def _cmd_validate_dataset(args: argparse.Namespace) -> None:
    reader = DatasetReader(Path(args.dir))
    report = reader.validate_all()
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


def _cmd_train_rl_teacher(args: argparse.Namespace) -> None:
    reg = ObjectRegistry.load(Path(args.registry))
    run_dir = Path(args.run_dir)
    ref_files = sorted((run_dir / "references").glob("*.npz"))
    references = [load_reference_npz(rf) for rf in ref_files]
    objects_by_id = {r.object_id: reg.get(r.object_id) for r in references}
    pool_dir = args.state_pool_dataset
    if pool_dir is None and (run_dir / "dataset" / "episodes").exists():
        pool_dir = str(run_dir / "dataset")
    meta = train_rl_teacher(
        objects_by_id=objects_by_id,
        references=references,
        out_dir=Path(args.out),
        num_envs=args.num_envs,
        max_iterations=args.iterations,
        state_pool_dir=pool_dir,
        t0_prob=args.t0_prob,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


def _cmd_execute_rl(args: argparse.Namespace) -> None:
    reg = ObjectRegistry.load(Path(args.registry))
    run_dir = Path(args.run_dir)
    cands = [GraspCandidate.from_dict(r) for r in read_jsonl(run_dir / "candidates.jsonl")]
    cand_by_id = {c.grasp_id: c for c in cands}

    ref_files = sorted((run_dir / "references").glob("*.npz"))
    requests: list[ExecutionRequest] = []
    references: list[ReferenceTrajectory] = []
    for rf in ref_files:
        ref = load_reference_npz(rf)
        references.append(ref)
        requests.append(
            ExecutionRequest(
                episode_id=f"ep_{ref.ref_id}",
                obj=reg.get(ref.object_id),
                grasp=cand_by_id[ref.grasp_id],
                reference=ref,
            )
        )

    if not args.zero_residual and not args.checkpoint:
        raise SystemExit("execute-rl requires either --checkpoint or --zero-residual.")

    executor = RLTrackingExecutor(
        RLExecConfig(
            checkpoint_path=args.checkpoint,
            zero_residual=args.zero_residual,
            device=args.device,
            max_batch_envs=args.batch_envs,
            include_619=not args.no_619,
        )
    )
    results = executor.execute_batch(requests)
    writer = DatasetWriter(Path(args.out))
    summary = writer.write_bundle(cands, references, results)
    print(json.dumps(summary, indent=2))


def _cmd_compare_executors(args: argparse.Namespace) -> None:
    from .schemas import PHASE_TO_ID

    def _stats(ds_dir: Path) -> dict:
        r = DatasetReader(ds_dir)
        succ = [row for row in r.manifest if row.success]
        lifts = [row.metrics["lift_height_m"] for row in succ]
        slips = [row.metrics["hold_slip_m"] for row in succ]
        terrs = [row.metrics["transfer_pos_err_m"] for row in succ]
        app_colls = 0
        peaks_619, mean_f = [], []
        for row in r.manifest:
            ep = r.load_episode(row.episode_id)
            app_m = (ep["phase_id"] == PHASE_TO_ID["random_init"]) | (
                ep["phase_id"] == PHASE_TO_ID["approach"]
            )
            if np.any(app_m) and "tactile_619_obj_normal" in ep:
                if float(ep["tactile_619_obj_normal"][app_m].max()) > 0.05:
                    app_colls += 1
            if row.success:
                if "tactile_619_obj_normal" in ep:
                    peaks_619.append(float(ep["tactile_619_obj_normal"].max()))
                mean_f.append(row.metrics["mean_object_force_n"])

        by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "success": 0})
        for row in r.manifest:
            by_type[row.grasp_type]["total"] += 1
            if row.success:
                by_type[row.grasp_type]["success"] += 1

        return {
            "total": len(r.manifest),
            "success": len(succ),
            "success_rate": (len(succ) / len(r.manifest)) if r.manifest else 0.0,
            "approach_collisions_gt_0.05N": app_colls,
            "succ_lift_mean_m": float(np.mean(lifts)) if lifts else 0.0,
            "succ_slip_mean_m": float(np.mean(slips)) if slips else 0.0,
            "succ_transfer_err_mean_m": float(np.mean(terrs)) if terrs else 0.0,
            "succ_peak_619_mean_n": float(np.mean(peaks_619)) if peaks_619 else 0.0,
            "succ_mean_obj_force_n": float(np.mean(mean_f)) if mean_f else 0.0,
            "by_grasp_type": dict(by_type),
        }

    s_stats = _stats(Path(args.scripted))
    r_stats = _stats(Path(args.rl))
    print(json.dumps({"scripted_d1": s_stats, "rl_teacher_d2": r_stats}, indent=2))


def _cmd_render_video(args: argparse.Namespace) -> None:
    report = render_dataset_showcase(
        dataset_dir=Path(args.dataset),
        output_mp4=Path(args.out),
        registry_path=Path(args.registry),
        max_clips=args.max_clips,
        fps=args.fps,
        stride=args.stride,
    )
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="rysen-data", description="Rysen APEX Data Pipeline CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-robot", help="Verify native APEX MJCF + SE(3) mocap weld")
    p_ins.add_argument("--device", default="cuda:0")
    p_ins.set_defaults(func=_cmd_inspect_robot)

    p_reg = sub.add_parser("build-registry", help="Stage A: Build Object & Grasp Taxonomy registries")
    p_reg.add_argument("--dgn-root", default=str(DEFAULT_DGN5K_ROOT))
    p_reg.add_argument("--out-dir", default=str(DEFAULT_REGISTRY_DIR))
    p_reg.add_argument("--physics-sample", type=int, default=20)
    p_reg.set_defaults(func=_cmd_build_registry)

    p_syn = sub.add_parser("synthesize-grasps", help="Stage B: Native APEX Dexonomy synthesis")
    p_syn.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_syn.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY_PATH))
    p_syn.add_argument("--num-objects", type=int, default=10)
    p_syn.add_argument("--object-ids", nargs="*", default=None)
    p_syn.add_argument("--diverse-categories", action="store_true")
    p_syn.add_argument("--max-hulls", type=int, default=48)
    p_syn.add_argument("--grasp-types", nargs="+", default=["all"])
    p_syn.add_argument("--pose-indices", nargs="+", type=int, default=[0])
    p_syn.add_argument("--max-per-pair", type=int, default=2)
    p_syn.add_argument("--n-init-points", type=int, default=256)
    p_syn.add_argument("--seed", type=int, default=42)
    p_syn.add_argument("--device", default="cuda:0")
    p_syn.add_argument("--out", required=True)
    p_syn.set_defaults(func=_cmd_synthesize_grasps)

    p_pln = sub.add_parser("plan-trajectories", help="Stage C: Continuous SE(3)+finger planning")
    p_pln.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_pln.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY_PATH))
    p_pln.add_argument("--candidates", required=True)
    p_pln.add_argument("--episodes-per-grasp", type=int, default=2)
    p_pln.add_argument("--control-hz", type=float, default=50.0)
    p_pln.add_argument("--include-place-release", action="store_true")
    p_pln.add_argument("--seed", type=int, default=42)
    p_pln.add_argument("--out", required=True)
    p_pln.set_defaults(func=_cmd_plan_trajectories)

    p_exe = sub.add_parser("execute-scripted", help="Stage D1: Scripted MuJoCo-Warp execution")
    p_exe.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_exe.add_argument("--run-dir", required=True)
    p_exe.add_argument("--out", required=True)
    p_exe.add_argument("--batch-envs", type=int, default=16)
    p_exe.add_argument("--no-619", action="store_true")
    p_exe.add_argument("--device", default="cuda:0")
    p_exe.set_defaults(func=_cmd_execute_scripted)

    p_val = sub.add_parser("validate-dataset", help="Validate saved dataset schema & sanity")
    p_val.add_argument("--dir", required=True)
    p_val.set_defaults(func=_cmd_validate_dataset)

    p_trn = sub.add_parser("train-rl-teacher", help="Stage D2: Train multi-object PPO tracking teacher")
    p_trn.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_trn.add_argument("--run-dir", required=True)
    p_trn.add_argument("--out", required=True)
    p_trn.add_argument("--state-pool-dataset", default=None)
    p_trn.add_argument("--t0-prob", type=float, default=0.50)
    p_trn.add_argument("--num-envs", type=int, default=128)
    p_trn.add_argument("--iterations", type=int, default=200)
    p_trn.add_argument("--seed", type=int, default=42)
    p_trn.add_argument("--device", default="cuda:0")
    p_trn.set_defaults(func=_cmd_train_rl_teacher)

    p_erl = sub.add_parser("execute-rl", help="Stage D2: Rollout RLTrackingExecutor dataset")
    p_erl.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_erl.add_argument("--run-dir", required=True)
    p_erl.add_argument("--checkpoint", default=None)
    p_erl.add_argument("--zero-residual", action="store_true")
    p_erl.add_argument("--out", required=True)
    p_erl.add_argument("--batch-envs", type=int, default=16)
    p_erl.add_argument("--no-619", action="store_true")
    p_erl.add_argument("--device", default="cuda:0")
    p_erl.set_defaults(func=_cmd_execute_rl)

    p_cmp = sub.add_parser("compare-executors", help="Compare D1 Scripted vs D2 RL Teacher")
    p_cmp.add_argument("--scripted", required=True)
    p_cmp.add_argument("--rl", required=True)
    p_cmp.set_defaults(func=_cmd_compare_executors)

    p_ren = sub.add_parser("render-video", help="Render H.264 showcase .mp4 from dataset")
    p_ren.add_argument("--dataset", required=True)
    p_ren.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_ren.add_argument("--out", required=True)
    p_ren.add_argument("--max-clips", type=int, default=6)
    p_ren.add_argument("--fps", type=int, default=25)
    p_ren.add_argument("--stride", type=int, default=2)
    p_ren.set_defaults(func=_cmd_render_video)

    args = parser.parse_args()
    args.func(args)
