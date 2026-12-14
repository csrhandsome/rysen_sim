"""Unified CLI for Stage A-D1 of the Rysen APEX visual-tactile data pipeline."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .dataset.render import render_dataset_showcase
from .dataset.storage import DatasetReader, DatasetWriter, load_reference_npz, save_reference_npz
from .execution.base import ExecutionRequest
from .execution.diagnostics import diagnose_dataset
from .execution.human_eval import evaluate_human_hoi_dataset
from .execution.rl_teacher import RLExecConfig, RLTrackingExecutor, train_rl_teacher
from .execution.scene_builder import build_execution_scene_and_sim
from .execution.scripted import ScriptedExecConfig, ScriptedExecutor
from .grasp.dexx_retarget import DexxRetargetConfig, import_dexx_force_references
from .grasp.sharpa_retarget import import_dexx_dexycb_references, import_spider_sharpa_references
from .grasp.native_synth import NativeApexGraspSynthesizer, SynthConfig, evolve_template_from_candidate
from .planning.motion_planner import MotionPlannerConfig, TrajectoryPlanner
from .registry.grasp_taxonomy import (
    DEFAULT_TAXONOMY_PATH,
    DEXONOMY33_TAXONOMY_PATH,
    GraspTaxonomyRegistry,
    build_grasp_taxonomy_registry,
)
from .registry.shadow_template_migrator import migrate_shadow_templates_to_apex
from .registry.object_registry import (
    DEFAULT_DGN5K_ROOT,
    DEFAULT_REGISTRY_DIR,
    ObjectRegistry,
    build_dgn5k_object_registry,
    validate_tabletop_poses_physics,
)
from .robot.apex_model import inspect_native_model, load_native_apex_spec
from .schemas import EpisodeManifestRow, ExecutionResult, GraspCandidate, ReferenceTrajectory, read_jsonl, write_jsonl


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


def _build_coverage_summary(
    objs_count: int,
    num_grasp_types: int,
    all_cands: list[GraspCandidate],
    coverage_matrix: dict[str, dict[str, dict]],
    elapsed_s: float | None = None,
) -> dict[str, Any]:
    type_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"objects_covered": 0, "candidates": 0})
    for stats in coverage_matrix.values():
        for gtype, st in stats.items():
            if st["valid"] > 0:
                type_totals[gtype]["objects_covered"] += 1
                type_totals[gtype]["candidates"] += int(st["valid"])
    summary: dict[str, Any] = {
        "num_objects": objs_count,
        "num_grasp_types": num_grasp_types,
        "total_valid_candidates": len(all_cands),
        "objects_with_any_grasp": sum(
            1 for st in coverage_matrix.values() if any(v["valid"] > 0 for v in st.values())
        ),
        "per_grasp_type": {k: dict(v) for k, v in sorted(type_totals.items())},
        "matrix": coverage_matrix,
    }
    if elapsed_s is not None:
        summary["elapsed_s"] = round(elapsed_s, 2)
    return summary


def _cmd_synthesize_grasps(args: argparse.Namespace) -> None:
    import subprocess
    import sys
    import time

    reg = ObjectRegistry.load(Path(args.registry))
    tax_reg = GraspTaxonomyRegistry.load(Path(args.taxonomy))

    if args.object_ids:
        objs = [reg.get(oid) for oid in args.object_ids]
    elif args.diverse_categories:
        objs = reg.sample_diverse(args.num_objects, max_hulls=args.max_hulls, seed=args.seed)
    else:
        objs = reg.valid_records(max_hulls=args.max_hulls)[: args.num_objects]

    if args.grasp_types == ["all"]:
        gtype_list = tax_reg.list_types(valid_only=True)
    else:
        gtype_list = list(args.grasp_types)
    taxes = [
        tmpl
        for gtype in gtype_list
        for tmpl in tax_reg.get_templates(gtype, valid_only=True)
    ]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.workers > 1 and args.num_shards == 1:
        num_shards = int(args.workers)
        procs: list[tuple[int, Path, subprocess.Popen]] = []
        for shard_idx in range(num_shards):
            shard_dir = out_dir / "shards" / f"shard_{shard_idx}"
            cmd = [
                sys.executable,
                "-m",
                "rysen_data.cli",
                "synthesize-grasps",
                "--registry",
                str(args.registry),
                "--taxonomy",
                str(args.taxonomy),
                "--num-objects",
                str(args.num_objects),
                "--max-hulls",
                str(args.max_hulls),
                "--pose-indices",
                *[str(p) for p in args.pose_indices],
                "--max-per-pair",
                str(args.max_per_pair),
                "--n-init-points",
                str(args.n_init_points),
                "--n-coarse-keep",
                str(args.n_coarse_keep),
                "--workers",
                "1",
                "--shard-idx",
                str(shard_idx),
                "--num-shards",
                str(num_shards),
                "--seed",
                str(args.seed),
                "--device",
                str(args.device),
                "--out",
                str(shard_dir),
            ]
            if args.diverse_categories:
                cmd.append("--diverse-categories")
            if args.object_ids:
                cmd.extend(["--object-ids", *args.object_ids])
            cmd.extend(["--grasp-types", *args.grasp_types])
            if args.resume:
                cmd.append("--resume")
            procs.append((shard_idx, shard_dir, subprocess.Popen(cmd)))

        failed_shards: list[tuple[int, int]] = []
        for shard_idx, _shard_dir, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed_shards.append((shard_idx, rc))
        if failed_shards:
            raise RuntimeError(f"Shard workers failed: {failed_shards}")

        all_cands: list[GraspCandidate] = []
        coverage_matrix: dict[str, dict[str, dict]] = {}
        completed_ids: list[str] = []
        prog_rows: list[dict[str, Any]] = []
        for _shard_idx, shard_dir, _proc in procs:
            cfile = shard_dir / "candidates.jsonl"
            if cfile.is_file():
                all_cands.extend(GraspCandidate.from_dict(r) for r in read_jsonl(cfile))
            pfile = shard_dir / "coverage_progress.jsonl"
            if pfile.is_file():
                for row in read_jsonl(pfile):
                    oid = str(row["object_id"])
                    coverage_matrix[oid] = row["stats"]
                    completed_ids.append(oid)
                    prog_rows.append(row)

        write_jsonl(out_dir / "candidates.jsonl", [c.to_dict() for c in all_cands])
        write_jsonl(out_dir / "coverage_progress.jsonl", prog_rows)
        (out_dir / "completed_objects.txt").write_text(
            "\n".join(completed_ids) + ("\n" if completed_ids else ""),
            encoding="utf-8",
        )
        cov_summary = _build_coverage_summary(
            len(objs), len(gtype_list), all_cands, coverage_matrix, elapsed_s=time.time() - t0
        )
        (out_dir / "coverage_matrix.json").write_text(
            json.dumps(cov_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps({k: v for k, v in cov_summary.items() if k != "matrix"}, indent=2, ensure_ascii=False))
        return

    if args.num_shards > 1:
        objs = [o for i, o in enumerate(objs) if i % args.num_shards == args.shard_idx]

    synth = NativeApexGraspSynthesizer(
        cfg=SynthConfig(
            device=args.device,
            n_init_points=args.n_init_points,
            n_coarse_keep=args.n_coarse_keep,
        ),
        taxonomy_registry=tax_reg,
    )

    cand_path = out_dir / "candidates.jsonl"
    prog_path = out_dir / "coverage_progress.jsonl"
    done_path = out_dir / "completed_objects.txt"

    all_cands = []
    coverage_matrix = {}
    completed_ids_set: set[str] = set()
    kept_prog_rows: list[dict[str, Any]] = []

    if args.resume and done_path.is_file():
        completed_ids_set = {
            line.strip()
            for line in done_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if cand_path.is_file():
            all_cands = [
                GraspCandidate.from_dict(r)
                for r in read_jsonl(cand_path)
                if r.get("object_id") in completed_ids_set
            ]
        if prog_path.is_file():
            for row in read_jsonl(prog_path):
                oid = str(row["object_id"])
                if oid in completed_ids_set:
                    coverage_matrix[oid] = row["stats"]
                    kept_prog_rows.append(row)
        write_jsonl(cand_path, [c.to_dict() for c in all_cands])
        write_jsonl(prog_path, kept_prog_rows)
    else:
        for p in (cand_path, prog_path, done_path):
            if p.exists():
                p.unlink()

    for idx, obj in enumerate(objs):
        if obj.object_id in completed_ids_set:
            continue
        cands, stats = synth.generate_candidates(
            obj, taxes, pose_indices=args.pose_indices, max_per_pair=args.max_per_pair
        )
        all_cands.extend(cands)
        coverage_matrix[obj.object_id] = stats

        if cands:
            with cand_path.open("a", encoding="utf-8") as f:
                for c in cands:
                    f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
                f.flush()
        with prog_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"object_id": obj.object_id, "stats": stats}, ensure_ascii=False) + "\n")
            f.flush()
        with done_path.open("a", encoding="utf-8") as f:
            f.write(obj.object_id + "\n")
            f.flush()

        n_valid_types = sum(1 for st in stats.values() if st["valid"] > 0)
        print(
            f"[shard {args.shard_idx}/{args.num_shards} | {idx + 1}/{len(objs)}] "
            f"{obj.object_id}: valid_types={n_valid_types}/{len(gtype_list)}, "
            f"cands={len(cands)}, elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    write_jsonl(cand_path, [c.to_dict() for c in all_cands])
    cov_summary = _build_coverage_summary(
        len(objs), len(gtype_list), all_cands, coverage_matrix, elapsed_s=time.time() - t0
    )
    (out_dir / "coverage_matrix.json").write_text(
        json.dumps(cov_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in cov_summary.items() if k != "matrix"}, indent=2, ensure_ascii=False))


def _cmd_plan_trajectories(args: argparse.Namespace) -> None:
    reg = ObjectRegistry.load(Path(args.registry))
    tax_reg = GraspTaxonomyRegistry.load(Path(args.taxonomy))
    cands = [GraspCandidate.from_dict(r) for r in read_jsonl(Path(args.candidates))]

    planner = TrajectoryPlanner(
        MotionPlannerConfig(
            control_hz=args.control_hz,
            include_place_release=args.include_place_release,
            approach_mode=args.approach_mode,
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


def _merge_routing_accumulators(acc_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum per-shard MoE routing accumulators into one exact step-weighted accumulator."""
    base = {
        "num_experts": int(acc_list[0]["num_experts"]),
        "steps": 0,
        "entropy_sum": 0.0,
        "pairwise_dist_sum": 0.0,
        "weight_sum": [0.0] * int(acc_list[0]["num_experts"]),
        "argmax_counts": [0] * int(acc_list[0]["num_experts"]),
        "by_grasp_type": {},
    }
    k_cnt = base["num_experts"]
    for acc in acc_list:
        base["steps"] += int(acc["steps"])
        base["entropy_sum"] += float(acc["entropy_sum"])
        base["pairwise_dist_sum"] += float(acc["pairwise_dist_sum"])
        for j in range(k_cnt):
            base["weight_sum"][j] += float(acc["weight_sum"][j])
            base["argmax_counts"][j] += int(acc["argmax_counts"][j])
        for gtype, gacc in acc.get("by_grasp_type", {}).items():
            dst = base["by_grasp_type"].setdefault(
                gtype,
                {
                    "steps": 0,
                    "entropy_sum": 0.0,
                    "pairwise_dist_sum": 0.0,
                    "weight_sum": [0.0] * k_cnt,
                    "argmax_counts": [0] * k_cnt,
                },
            )
            dst["steps"] += int(gacc["steps"])
            dst["entropy_sum"] += float(gacc["entropy_sum"])
            dst["pairwise_dist_sum"] += float(gacc["pairwise_dist_sum"])
            for j in range(k_cnt):
                dst["weight_sum"][j] += float(gacc["weight_sum"][j])
                dst["argmax_counts"][j] += int(gacc["argmax_counts"][j])
    return base


def _run_execution_cli(
    args: argparse.Namespace,
    *,
    subcommand: str,
    make_executor: Callable[[], Any],
    extra_worker_args: list[str],
) -> None:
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

    out_dir = Path(args.out).resolve()
    writer = DatasetWriter(out_dir)

    if args.workers > 1 and args.num_shards == 1:
        writer.write_static_metadata(cands, references, skip_existing=args.resume)
        num_shards = int(args.workers)
        procs: list[tuple[int, subprocess.Popen]] = []
        for shard_idx in range(num_shards):
            cmd = [
                sys.executable,
                "-m",
                "rysen_data.cli",
                subcommand,
                "--registry",
                str(args.registry),
                "--run-dir",
                str(args.run_dir),
                "--out",
                str(out_dir),
                "--batch-envs",
                str(args.batch_envs),
                "--device",
                str(args.device),
                "--workers",
                "1",
                "--shard-idx",
                str(shard_idx),
                "--num-shards",
                str(num_shards),
                *extra_worker_args,
            ]
            if args.no_619:
                cmd.append("--no-619")
            if args.resume:
                cmd.append("--resume")
            procs.append((shard_idx, subprocess.Popen(cmd)))

        failed = [(idx, p.wait()) for idx, p in procs]
        failed = [(idx, rc) for idx, rc in failed if rc != 0]
        if failed:
            raise RuntimeError(f"{subcommand} shard workers failed: {failed}")

        rows_by_ep: dict[str, EpisodeManifestRow] = {}
        routing_accs: list[dict[str, Any]] = []
        for shard_idx in range(num_shards):
            shard_mf = out_dir / "shards" / f"shard_{shard_idx}_manifest.jsonl"
            if shard_mf.is_file():
                for row_dict in read_jsonl(shard_mf):
                    row = EpisodeManifestRow(**row_dict)
                    rows_by_ep[row.episode_id] = row
            shard_ra = out_dir / "shards" / f"shard_{shard_idx}_routing_acc.json"
            if shard_ra.is_file():
                routing_accs.append(json.loads(shard_ra.read_text(encoding="utf-8")))

        ordered_rows = [rows_by_ep[req.episode_id] for req in requests if req.episode_id in rows_by_ep]
        summary = writer.finalize_manifest(
            ordered_rows, num_candidates=len(cands), num_references=len(references)
        )
        if routing_accs:
            merged_acc = _merge_routing_accumulators(routing_accs)
            routing_summary = RLTrackingExecutor.summarize_routing_accumulators(merged_acc)
            (out_dir / "moe_routing_summary.json").write_text(
                json.dumps(routing_summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            summary["moe_routing_summary"] = {
                k: v for k, v in routing_summary.items() if k != "by_grasp_type"
            }
        print(json.dumps(summary, indent=2))
        return

    all_requests = list(requests)
    if args.num_shards > 1:
        all_oids = sorted({r.obj.object_id for r in requests})
        shard_oids = {oid for i, oid in enumerate(all_oids) if i % args.num_shards == args.shard_idx}
        requests = [r for r in requests if r.obj.object_id in shard_oids]
        ref_rel_by_id = {ref.ref_id: f"references/{ref.ref_id}.npz" for ref in references}
        progress_path = out_dir / "shards" / f"shard_{args.shard_idx}_manifest.jsonl"
        progress_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        ref_rel_by_id = writer.write_static_metadata(cands, references, skip_existing=args.resume)
        progress_path = out_dir / "manifest_progress.jsonl"

    rows_by_ep = {}
    if args.resume:
        cand_manifest_files = [progress_path]
        if args.num_shards == 1:
            cand_manifest_files.insert(0, out_dir / "manifest.jsonl")
        for mf in cand_manifest_files:
            if mf.is_file():
                for row_dict in read_jsonl(mf):
                    row = EpisodeManifestRow(**row_dict)
                    if (out_dir / row.episode_path).is_file():
                        rows_by_ep[row.episode_id] = row

    pending_requests = [r for r in requests if r.episode_id not in rows_by_ep]
    executor = make_executor()

    if pending_requests:
        with progress_path.open("a" if args.resume else "w", encoding="utf-8") as prog_fh:
            def _on_chunk(chunk_results: list[ExecutionResult]) -> None:
                for res in chunk_results:
                    row = writer.write_episode(res, ref_rel_by_id.get(res.ref_id, ""))
                    rows_by_ep[row.episode_id] = row
                    prog_fh.write(row.to_json() + "\n")
                prog_fh.flush()

            executor.execute_batch(pending_requests, on_chunk_complete=_on_chunk)
    elif args.num_shards > 1 and not progress_path.is_file():
        progress_path.write_text("", encoding="utf-8")

    ordered_rows = [rows_by_ep[req.episode_id] for req in requests if req.episode_id in rows_by_ep]

    if args.num_shards > 1:
        progress_path.write_text(
            "".join(row.to_json() + "\n" for row in ordered_rows),
            encoding="utf-8",
        )
        if isinstance(executor, RLTrackingExecutor):
            r_acc = executor.get_routing_accumulators()
            if r_acc is not None:
                ra_path = out_dir / "shards" / f"shard_{args.shard_idx}_routing_acc.json"
                ra_path.write_text(json.dumps(r_acc, ensure_ascii=False), encoding="utf-8")
        print(
            json.dumps(
                {
                    "shard_idx": args.shard_idx,
                    "num_shards": args.num_shards,
                    "episodes_completed": len(ordered_rows),
                },
                indent=2,
            )
        )
        return

    full_ordered = [rows_by_ep[req.episode_id] for req in all_requests if req.episode_id in rows_by_ep]
    summary = writer.finalize_manifest(
        full_ordered, num_candidates=len(cands), num_references=len(references)
    )
    if progress_path.exists():
        progress_path.unlink()
    if isinstance(executor, RLTrackingExecutor):
        r_acc = executor.get_routing_accumulators()
        if r_acc is not None:
            routing_summary = RLTrackingExecutor.summarize_routing_accumulators(r_acc)
            (out_dir / "moe_routing_summary.json").write_text(
                json.dumps(routing_summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            summary["moe_routing_summary"] = {
                k: v for k, v in routing_summary.items() if k != "by_grasp_type"
            }
    print(json.dumps(summary, indent=2))


def _cmd_execute_scripted(args: argparse.Namespace) -> None:
    _run_execution_cli(
        args,
        subcommand="execute-scripted",
        make_executor=lambda: ScriptedExecutor(
            ScriptedExecConfig(
                device=args.device,
                max_batch_envs=args.batch_envs,
                include_619=not args.no_619,
            )
        ),
        extra_worker_args=[],
    )


def _cmd_validate_dataset(args: argparse.Namespace) -> None:
    reader = DatasetReader(Path(args.dir))
    report = reader.validate_all()
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


_RL_TEACHER_CLI_DEFAULTS: dict[str, object] = {
    "registry": str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"),
    "run_dir": None,
    "out": None,
    "state_pool_dataset": None,
    "successful_state_pool_dataset": None,
    "t0_prob": 0.50,
    "residual_mode": None,
    "reverse_curriculum": None,
    "force619": None,
    "grasp_acquisition_reward": False,
    "initial_checkpoint": None,
    "exploration_std": 0.10,
    "privileged_actor": False,
    "recipe": "legacy",
    "num_experts": 6,
    "averaged_mapo": False,
    "max_objects_per_shard": None,
    "shard_rotate_iters": 10,
    "lr_schedule": None,
    "learning_rate": None,
    "desired_kl": None,
    "save_interval": None,
    "num_envs": 128,
    "iterations": 200,
    "seed": 42,
    "device": "cuda:0",
    "smoke_test": None,
    "swanlab": None,
    "swanlab_project": None,
    "swanlab_name": None,
    "swanlab_mode": None,
    "swanlab_tags": None,
}


def _apply_rl_teacher_yaml_config(args: argparse.Namespace) -> None:
    """Merge YAML config into parsed CLI args, letting explicit CLI flags win."""
    if not getattr(args, "config", None):
        return
    import yaml

    cfg_path = Path(args.config)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise SystemExit(f"Invalid YAML config (expected mapping): {cfg_path}")
    for key, val in raw.items():
        if key not in _RL_TEACHER_CLI_DEFAULTS:
            raise SystemExit(f"Unknown key '{key}' in {cfg_path}")
        if getattr(args, key) == _RL_TEACHER_CLI_DEFAULTS[key]:
            setattr(args, key, val)


def _cmd_train_rl_teacher(args: argparse.Namespace) -> None:
    _apply_rl_teacher_yaml_config(args)
    if not args.run_dir:
        raise SystemExit("train-rl-teacher requires --run-dir (or run_dir in --config).")
    if not args.out:
        raise SystemExit("train-rl-teacher requires --out (or out in --config).")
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
        successful_state_pool_dir=args.successful_state_pool_dataset,
        t0_prob=args.t0_prob,
        residual_mode=args.residual_mode or "full",
        reverse_curriculum=bool(args.reverse_curriculum),
        force619=bool(args.force619),
        grasp_acquisition_reward=args.grasp_acquisition_reward,
        initial_checkpoint=args.initial_checkpoint,
        exploration_std=args.exploration_std,
        privileged_actor=args.privileged_actor,
        recipe=args.recipe,
        num_experts=args.num_experts,
        averaged_mapo=args.averaged_mapo,
        max_objects_per_shard=args.max_objects_per_shard,
        shard_rotate_iters=args.shard_rotate_iters,
        lr_schedule=args.lr_schedule,
        learning_rate=args.learning_rate,
        desired_kl=args.desired_kl,
        save_interval=args.save_interval,
        device=args.device,
        seed=args.seed,
        swanlab_enabled=args.swanlab,
        smoke_test=args.smoke_test,
        swanlab_project=args.swanlab_project,
        swanlab_run_name=args.swanlab_name,
        swanlab_mode=args.swanlab_mode,
        swanlab_tags=args.swanlab_tags,
    )
    print(json.dumps(meta, indent=2))


def _cmd_execute_rl(args: argparse.Namespace) -> None:
    if not args.zero_residual and not args.checkpoint:
        raise SystemExit("execute-rl requires either --checkpoint or --zero-residual.")

    extra_args: list[str] = [
        "--approach-residual-gain",
        str(args.approach_residual_gain),
    ]
    if args.residual_mode:
        extra_args.extend(["--residual-mode", args.residual_mode])
    if args.checkpoint:
        extra_args.extend(["--checkpoint", str(args.checkpoint)])
    if args.meta_path:
        extra_args.extend(["--meta-path", str(args.meta_path)])
    if args.zero_residual:
        extra_args.append("--zero-residual")
    if args.track_tabletop_displacement:
        extra_args.append("--track-tabletop-displacement")

    _run_execution_cli(
        args,
        subcommand="execute-rl",
        make_executor=lambda: RLTrackingExecutor(
            RLExecConfig(
                checkpoint_path=args.checkpoint,
                meta_path=args.meta_path,
                zero_residual=args.zero_residual,
                residual_mode=args.residual_mode,
                approach_residual_gain=args.approach_residual_gain,
                track_tabletop_displacement=args.track_tabletop_displacement,
                device=args.device,
                max_batch_envs=args.batch_envs,
                include_619=not args.no_619,
            )
        ),
        extra_worker_args=extra_args,
    )


def _cmd_split_run(args: argparse.Namespace) -> None:
    import os

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cands = read_jsonl(run_dir / "candidates.jsonl")
    ref_index = read_jsonl(run_dir / "reference_index.jsonl")
    valid_obj_ids = sorted({str(r["object_id"]) for r in ref_index})
    if args.test_objects <= 0 or args.test_objects >= len(valid_obj_ids):
        raise ValueError(
            f"test_objects={args.test_objects} invalid for {len(valid_obj_ids)} valid objects."
        )

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(valid_obj_ids))
    shuffled_oids = [valid_obj_ids[int(i)] for i in perm]

    test_objs = set(shuffled_oids[: args.test_objects])
    train_pool = shuffled_oids[args.test_objects :]
    train_objs = set(train_pool)
    train_eval_objs = set(train_pool[: min(args.train_eval_objects, len(train_pool))])
    assert train_objs.isdisjoint(test_objs)
    assert train_eval_objs.issubset(train_objs)

    def _write_split(name: str, obj_set: set[str]) -> dict[str, int]:
        split_dir = out_dir / name
        refs_out = split_dir / "references"
        refs_out.mkdir(parents=True, exist_ok=True)

        sub_cands = [c for c in cands if c.get("object_id") in obj_set]
        write_jsonl(split_dir / "candidates.jsonl", sub_cands)

        sub_refs: list[dict[str, Any]] = []
        for row in ref_index:
            if row.get("object_id") not in obj_set:
                continue
            ref_id = str(row["ref_id"])
            src_npz = (run_dir / "references" / f"{ref_id}.npz").resolve()
            dst_npz = refs_out / f"{ref_id}.npz"
            if dst_npz.is_symlink() or dst_npz.exists():
                dst_npz.unlink()
            os.symlink(src_npz, dst_npz)
            sub_row = dict(row)
            sub_row["ref_path"] = str(dst_npz)
            sub_refs.append(sub_row)
        write_jsonl(split_dir / "reference_index.jsonl", sub_refs)
        return {
            "num_objects": len(obj_set),
            "num_candidates": len(sub_cands),
            "num_references": len(sub_refs),
        }

    train_stats = _write_split("train", train_objs)
    test_stats = _write_split("test", test_objs)
    train_eval_stats = _write_split("train_eval", train_eval_objs)

    val40_overlap: dict[str, Any] = {"checked": False}
    if args.val40_dir:
        vdir = Path(args.val40_dir)
        v_ref_idx = vdir / "reference_index.jsonl"
        if v_ref_idx.is_file():
            v_objs = {str(r["object_id"]) for r in read_jsonl(v_ref_idx)}
            val40_overlap = {
                "checked": True,
                "val40_objects": len(v_objs),
                "overlap_with_train": sorted(v_objs & train_objs),
                "overlap_with_test": sorted(v_objs & test_objs),
            }

    summary = {
        "run_dir": str(run_dir),
        "seed": int(args.seed),
        "total_valid_objects": len(valid_obj_ids),
        "train": train_stats,
        "test": test_stats,
        "train_eval": train_eval_stats,
        "train_test_object_overlap": len(train_objs & test_objs),
        "val40_overlap": val40_overlap,
        "test_object_ids": sorted(test_objs),
        "train_eval_object_ids": sorted(train_eval_objs),
    }
    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_ids")}, indent=2))


def _cmd_compare_executors(args: argparse.Namespace) -> None:
    from .schemas import PHASE_TO_ID

    def _stats(r: DatasetReader) -> dict:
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

    scripted = DatasetReader(Path(args.scripted))
    rl = DatasetReader(Path(args.rl))
    report = {"scripted_d1": _stats(scripted), "rl_teacher_d2": _stats(rl)}
    scripted_by_ref = {row.ref_id: row.success for row in scripted.manifest}
    rl_by_ref = {row.ref_id: row.success for row in rl.manifest}
    if (
        len(scripted_by_ref) == len(scripted.manifest)
        and len(rl_by_ref) == len(rl.manifest)
        and scripted_by_ref.keys() == rl_by_ref.keys()
    ):
        paired = {"both_pass": 0, "regressed": 0, "rescued": 0, "both_fail": 0}
        outcomes = {
            (True, True): "both_pass",
            (True, False): "regressed",
            (False, True): "rescued",
            (False, False): "both_fail",
        }
        for ref_id, scripted_success in scripted_by_ref.items():
            paired[outcomes[scripted_success, rl_by_ref[ref_id]]] += 1
        report["paired_by_reference"] = paired
    print(json.dumps(report, indent=2))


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


def _cmd_diagnose_dataset(args: argparse.Namespace) -> None:
    report = diagnose_dataset(
        dataset_dir=Path(args.dir),
        max_examples_per_cat=args.examples,
    )
    print(json.dumps(report, indent=2))


def _cmd_eval_human_hoi(args: argparse.Namespace) -> None:
    report = evaluate_human_hoi_dataset(
        dataset_dir=Path(args.dataset),
        run_dir=Path(args.run_dir),
        wall_time_s=args.wall_time_s,
    )
    print(json.dumps(report, indent=2))


def _cmd_import_dexx_force(args: argparse.Namespace) -> None:
    report = import_dexx_force_references(
        dexx_root=Path(args.dexx_root),
        registry_path=Path(args.registry),
        out_dir=Path(args.out),
        max_refs=args.max_refs,
        shard_names=args.shards,
        cfg=DexxRetargetConfig(
            device=args.device,
            opt_steps=args.opt_steps,
            squeeze_rad=args.squeeze_rad,
        ),
    )
    print(json.dumps(report, indent=2))


def _cmd_import_dexx_dexycb(args: argparse.Namespace) -> None:
    report = import_dexx_dexycb_references(
        dexx_root=Path(args.dexx_root),
        object_assets_root=Path(args.object_assets_root),
        out_dir=Path(args.out),
        max_refs=args.max_refs,
        cfg=DexxRetargetConfig(
            device=args.device,
            opt_steps=args.opt_steps,
            squeeze_rad=args.squeeze_rad,
        ),
    )
    print(json.dumps(report, indent=2))


def _cmd_import_spider_sharpa(args: argparse.Namespace) -> None:
    exclude: set[str] | None = None
    if args.exclude_tasks_file:
        exclude = set(Path(args.exclude_tasks_file).read_text(encoding="utf-8").splitlines())
    report = import_spider_sharpa_references(
        spider_root=Path(args.spider_root),
        out_dir=Path(args.out),
        dataset_name=args.dataset_name,
        exclude_tasks=exclude,
        max_refs=args.max_refs,
        use_mjwp=not args.use_kinematic,
        cfg=DexxRetargetConfig(
            device=args.device,
            opt_steps=args.opt_steps,
            squeeze_rad=args.squeeze_rad,
        ),
    )
    print(json.dumps(report, indent=2))


def _cmd_migrate_shadow_templates(args: argparse.Namespace) -> None:
    report = migrate_shadow_templates_to_apex(
        output_json=Path(args.out),
        device=args.device,
        opt_steps=args.opt_steps,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _select_diverse_candidates(cands: list[GraspCandidate], max_k: int = 4) -> list[GraspCandidate]:
    """Select up to max_k diverse candidates per grasp type using joint-space L2 FPS."""
    if len(cands) <= max_k:
        return list(cands)
    q_mat = np.asarray([c.grasp_finger_qpos for c in cands], dtype=np.float32)
    chosen = [0]
    while len(chosen) < max_k:
        dists = np.linalg.norm(q_mat[:, None, :] - q_mat[chosen][None, :, :], axis=-1).min(axis=-1)
        nxt = int(np.argmax(dists))
        if nxt in chosen:
            break
        chosen.append(nxt)
    return [cands[i] for i in chosen]


def _cmd_synthesize_matched_ab(args: argparse.Namespace) -> None:
    import time
    import mujoco

    reg = ObjectRegistry.load(Path(args.registry))
    tax_reg = GraspTaxonomyRegistry.load(Path(args.taxonomy))
    ref_cands = [GraspCandidate.from_dict(r) for r in read_jsonl(Path(args.ref_candidates))]

    synth = NativeApexGraspSynthesizer(
        cfg=SynthConfig(
            device=args.device,
            n_init_points=args.n_init_points,
        ),
        taxonomy_registry=tax_reg,
    )
    planner = TrajectoryPlanner(
        MotionPlannerConfig(
            control_hz=args.control_hz,
            approach_mode=args.approach_mode,
        )
    )
    rng = np.random.default_rng(args.seed)

    out_dir = Path(args.out)
    refs_dir = out_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)

    case_records: list[dict[str, Any]] = []
    case_cands: dict[int, list[GraspCandidate]] = {}
    case_refs: dict[int, list[tuple[Any, dict[str, str]]]] = {}

    def _run_case_with_templates(
        idx: int,
        rc: GraspCandidate,
        templates: list[Any],
        grasp_id_prefix: str,
    ) -> tuple[dict[str, Any], list[GraspCandidate], list[tuple[Any, dict[str, str]]]]:
        obj = reg.get(rc.object_id)
        if not templates or all(t.validation_status != "valid" for t in templates):
            reason = "invalid_template:none_valid"
            return (
                {
                    "index": idx,
                    "matched_grasp_id": rc.grasp_id,
                    "object_id": rc.object_id,
                    "grasp_type": rc.grasp_type,
                    "synth_valid": False,
                    "planned_valid": False,
                    "reason": reason,
                },
                [],
                [],
            )

        cands, dbg = synth.synthesize_for_case_templates(
            obj,
            rc.object_initial_pose,
            templates,
            pose_index=rc.pose_index,
            max_candidates=args.max_candidates,
            grasp_id_prefix=grasp_id_prefix,
        )
        if not cands:
            reason = str(dbg.get("reason") or "synthesis_failed")
            return (
                {
                    "index": idx,
                    "matched_grasp_id": rc.grasp_id,
                    "object_id": rc.object_id,
                    "grasp_type": rc.grasp_type,
                    "synth_valid": False,
                    "planned_valid": False,
                    "reason": reason,
                    "counters": dbg.get("counters", {}),
                },
                [],
                [],
            )

        planned_pairs: list[tuple[Any, dict[str, str]]] = []
        plan_fail_reason = ""
        tax_seed = tax_reg.get(rc.grasp_type)
        for cand in cands:
            cand.source_reference["matched_ref_grasp_id"] = rc.grasp_id
            for ep_idx in range(args.episodes_per_grasp):
                ref = planner.plan(cand, obj, tax_seed, episode_idx=ep_idx, rng=rng)
                if ref.planner_status == "valid":
                    ref_path = refs_dir / f"{ref.ref_id}.npz"
                    planned_pairs.append(
                        (
                            ref,
                            {
                                "ref_id": ref.ref_id,
                                "grasp_id": ref.grasp_id,
                                "matched_ref_grasp_id": rc.grasp_id,
                                "object_id": ref.object_id,
                                "grasp_type": ref.grasp_type,
                                "ref_path": str(ref_path),
                            },
                        )
                    )
                else:
                    plan_fail_reason = f"plan:{ref.failure_reason}"

        planned_ok = len(planned_pairs) > 0
        rec = {
            "index": idx,
            "matched_grasp_id": rc.grasp_id,
            "object_id": rc.object_id,
            "grasp_type": rc.grasp_type,
            "synth_valid": True,
            "planned_valid": planned_ok,
            "planned_episodes": len(planned_pairs),
            "reason": "" if planned_ok else plan_fail_reason,
            "template_id": cands[0].template_id,
            "retargeting_error": cands[0].retargeting_error,
        }
        return rec, cands, planned_pairs

    t0 = time.time()
    for idx, rc in enumerate(ref_cands):
        templates = tax_reg.get_templates(rc.grasp_type, valid_only=True)
        rec, cands, planned_pairs = _run_case_with_templates(
            idx, rc, templates, grasp_id_prefix=f"native__{rc.grasp_id}"
        )
        case_records.append(rec)
        if cands:
            case_cands[idx] = cands
        if planned_pairs:
            case_refs[idx] = planned_pairs

    num_evolved_added = 0
    evolved_by_type: dict[str, int] = {}
    rescued_by_evolution = 0
    evolve_out_path: Path | None = None

    if args.evolve_rounds > 0:
        spec_fk = load_native_apex_spec(
            with_tactile=False, add_freejoint=False, reset_options_for_scene=False
        )
        m_fk = spec_fk.compile()
        d_fk = mujoco.MjData(m_fk)
        fk_pair = (m_fk, d_fk)

        for r_idx in range(1, args.evolve_rounds + 1):
            cands_by_type: dict[str, list[GraspCandidate]] = defaultdict(list)
            for idx, rec in enumerate(case_records):
                if rec["planned_valid"] and idx in case_cands:
                    cands_by_type[rec["grasp_type"]].extend(case_cands[idx])

            new_evo_by_type: dict[str, list[Any]] = {}
            for gtype, pool in sorted(cands_by_type.items()):
                diverse = _select_diverse_candidates(pool, max_k=4)
                seed_tax = tax_reg.get(gtype)
                added_for_type: list[Any] = []
                for cand in diverse:
                    evo_entry = evolve_template_from_candidate(
                        cand, seed_tax, round_idx=r_idx, fk_model=fk_pair
                    )
                    if evo_entry is not None and evo_entry.template_id not in tax_reg._template_ids:
                        tax_reg.add_entry(evo_entry)
                        added_for_type.append(evo_entry)
                        num_evolved_added += 1
                if added_for_type:
                    new_evo_by_type[gtype] = added_for_type
                    evolved_by_type[gtype] = evolved_by_type.get(gtype, 0) + len(added_for_type)

            # Retry failed Round-(r-1) cases using newly evolved templates of the SAME grasp_type.
            for idx, rc in enumerate(ref_cands):
                rec = case_records[idx]
                if rec["synth_valid"] and rec["planned_valid"]:
                    continue
                evo_tmpls = new_evo_by_type.get(rc.grasp_type, [])
                if not evo_tmpls:
                    continue
                new_rec, new_cands, new_pairs = _run_case_with_templates(
                    idx, rc, evo_tmpls, grasp_id_prefix=f"native__{rc.grasp_id}__evo{r_idx}"
                )
                if new_rec["planned_valid"]:
                    new_rec["rescued_by_evolution"] = True
                    case_records[idx] = new_rec
                    case_cands[idx] = new_cands
                    case_refs[idx] = new_pairs
                    rescued_by_evolution += 1

        evolve_out_path = (
            Path(args.evolve_templates_out)
            if args.evolve_templates_out
            else (out_dir / f"evolved_templates_evo{args.evolve_rounds}.json")
        )
        tax_reg.save(evolve_out_path)

    valid_cands: list[GraspCandidate] = []
    ref_index: list[dict[str, str]] = []
    by_type: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "synth_valid": 0, "planned_valid": 0}
    )
    fail_reasons: dict[str, int] = defaultdict(int)

    for idx, rec in enumerate(case_records):
        gtype = rec["grasp_type"]
        by_type[gtype]["total"] += 1
        if rec["synth_valid"]:
            by_type[gtype]["synth_valid"] += 1
            valid_cands.extend(case_cands.get(idx, []))
        if rec["planned_valid"]:
            by_type[gtype]["planned_valid"] += 1
            for ref, ref_meta in case_refs.get(idx, []):
                save_reference_npz(ref, Path(ref_meta["ref_path"]))
                ref_index.append(ref_meta)
        elif rec.get("reason"):
            fail_reasons[rec["reason"]] += 1

    write_jsonl(out_dir / "candidates.jsonl", [c.to_dict() for c in valid_cands])
    write_jsonl(out_dir / "reference_index.jsonl", ref_index)
    summary = {
        "ref_candidates": str(args.ref_candidates),
        "taxonomy": str(args.taxonomy),
        "approach_mode": args.approach_mode,
        "evolve_rounds": int(args.evolve_rounds),
        "num_evolved_templates_added": int(num_evolved_added),
        "evolved_templates_by_type": dict(sorted(evolved_by_type.items())),
        "rescued_by_evolution": int(rescued_by_evolution),
        "evolve_templates_out": str(evolve_out_path) if evolve_out_path else None,
        "elapsed_s": round(time.time() - t0, 2),
        "total_cases": len(ref_cands),
        "synth_valid_cases": sum(1 for r in case_records if r["synth_valid"]),
        "planned_valid_cases": sum(1 for r in case_records if r["planned_valid"]),
        "total_valid_candidates": len(valid_cands),
        "total_planned_references": len(ref_index),
        "failure_reasons": dict(fail_reasons),
        "by_grasp_type": {k: dict(v) for k, v in sorted(by_type.items())},
        "cases": case_records,
    }
    (out_dir / "ab_synthesis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2, ensure_ascii=False))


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
    p_syn.add_argument("--n-coarse-keep", type=int, default=24)
    p_syn.add_argument("--workers", type=int, default=1)
    p_syn.add_argument("--shard-idx", type=int, default=0)
    p_syn.add_argument("--num-shards", type=int, default=1)
    p_syn.add_argument("--resume", action="store_true")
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
    p_pln.add_argument(
        "--approach-mode",
        choices=["random_init", "pregrasp_standoff"],
        default="random_init",
    )
    p_pln.add_argument("--seed", type=int, default=42)
    p_pln.add_argument("--out", required=True)
    p_pln.set_defaults(func=_cmd_plan_trajectories)

    p_exe = sub.add_parser("execute-scripted", help="Stage D1: Scripted MuJoCo-Warp execution")
    p_exe.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_exe.add_argument("--run-dir", required=True)
    p_exe.add_argument("--out", required=True)
    p_exe.add_argument("--batch-envs", type=int, default=16)
    p_exe.add_argument("--no-619", action="store_true")
    p_exe.add_argument("--workers", type=int, default=1)
    p_exe.add_argument("--shard-idx", type=int, default=0)
    p_exe.add_argument("--num-shards", type=int, default=1)
    p_exe.add_argument("--resume", action="store_true")
    p_exe.add_argument("--device", default="cuda:0")
    p_exe.set_defaults(func=_cmd_execute_scripted)

    p_val = sub.add_parser("validate-dataset", help="Validate saved dataset schema & sanity")
    p_val.add_argument("--dir", required=True)
    p_val.set_defaults(func=_cmd_validate_dataset)

    p_trn = sub.add_parser("train-rl-teacher", help="Stage D2: Train multi-object PPO tracking teacher")
    p_trn.add_argument("--config", default=None, help="Optional YAML config file (e.g. config/train/rl_teacher.yaml)")
    p_trn.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_trn.add_argument("--run-dir", default=None)
    p_trn.add_argument("--out", default=None)
    p_trn.add_argument("--state-pool-dataset", default=None)
    p_trn.add_argument("--successful-state-pool-dataset", default=None)
    p_trn.add_argument("--residual-mode", choices=["full", "finger", "contact", "contact22"])
    p_trn.add_argument("--force619", action=argparse.BooleanOptionalAction, default=None)
    p_trn.add_argument("--reverse-curriculum", action=argparse.BooleanOptionalAction, default=None)
    p_trn.add_argument("--t0-prob", type=float, default=0.50)
    p_trn.add_argument("--grasp-acquisition-reward", action="store_true")
    p_trn.add_argument("--initial-checkpoint", default=None, help="Initialize actor and critic from a teacher checkpoint")
    p_trn.add_argument("--exploration-std", type=float, default=0.10)
    p_trn.add_argument("--privileged-actor", action="store_true", help="Give the teacher actor the critic's full state and lookahead")
    p_trn.add_argument(
        "--recipe",
        choices=[
            "legacy",
            "local_priv_fixed_lr",
            "dexx_geom_only",
            "dexx_imitation",
            "dexx_geom_only_moe6",
            "dexx_geom_only_mapo6",
        ],
        default="legacy",
        help="RL teacher training recipe",
    )
    p_trn.add_argument("--num-experts", type=int, default=6, help="Number of MoE experts for moe6/mapo6 recipes")
    p_trn.add_argument("--averaged-mapo", action="store_true", help="Scale MAPO surrogate sum by 0.5 (Averaged-MAPO)")
    p_trn.add_argument("--max-objects-per-shard", type=int, default=None, help="Rotate balanced object shards of <= N objects to bound VRAM")
    p_trn.add_argument("--shard-rotate-iters", type=int, default=10, help="Rotate to next object shard every N PPO iterations")
    p_trn.add_argument("--lr-schedule", choices=["fixed", "adaptive"], default=None, help="Override PPO LR schedule")
    p_trn.add_argument("--learning-rate", type=float, default=None, help="Override PPO initial learning rate")
    p_trn.add_argument("--desired-kl", type=float, default=None, help="Override PPO adaptive desired_kl target")
    p_trn.add_argument("--save-interval", type=int, default=None, help="Override checkpoint save interval (iterations)")
    p_trn.add_argument("--num-envs", type=int, default=128)
    p_trn.add_argument("--iterations", type=int, default=200)
    p_trn.add_argument("--seed", type=int, default=42)
    p_trn.add_argument("--device", default="cuda:0")
    p_trn.add_argument(
        "--smoke-test",
        action="store_true",
        default=None,
        help="Mark run as a smoke test and skip SwanLab upload (auto-detected by default)",
    )
    p_trn.add_argument(
        "--swanlab",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable SwanLab logging (default: auto-enabled except smoke tests)",
    )
    p_trn.add_argument("--swanlab-project", default=None, help="SwanLab project name (default: rysen-rl-teacher)")
    p_trn.add_argument("--swanlab-name", default=None, help="SwanLab run name (default: output directory name)")
    p_trn.add_argument(
        "--swanlab-mode",
        choices=["online", "offline", "local", "disabled"],
        default=None,
        help="SwanLab mode (default: SWANLAB_MODE env or online)",
    )
    p_trn.add_argument("--swanlab-tags", nargs="*", default=None, help="Additional SwanLab tags")
    p_trn.set_defaults(func=_cmd_train_rl_teacher)

    p_erl = sub.add_parser("execute-rl", help="Stage D2: Rollout RLTrackingExecutor dataset")
    p_erl.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_erl.add_argument("--run-dir", required=True)
    p_erl.add_argument("--checkpoint", default=None)
    p_erl.add_argument("--meta-path", default=None)
    p_erl.add_argument("--residual-mode", choices=["full", "finger", "contact", "contact22"])
    p_erl.add_argument("--zero-residual", action="store_true")
    p_erl.add_argument("--approach-residual-gain", type=float, default=1.0)
    p_erl.add_argument("--track-tabletop-displacement", action="store_true")
    p_erl.add_argument("--out", required=True)
    p_erl.add_argument("--batch-envs", type=int, default=16)
    p_erl.add_argument("--no-619", action="store_true")
    p_erl.add_argument("--workers", type=int, default=1)
    p_erl.add_argument("--shard-idx", type=int, default=0)
    p_erl.add_argument("--num-shards", type=int, default=1)
    p_erl.add_argument("--resume", action="store_true")
    p_erl.add_argument("--device", default="cuda:0")
    p_erl.set_defaults(func=_cmd_execute_rl)

    p_spl = sub.add_parser("split-run", help="Split planned run-dir into fixed object-disjoint train/test/train_eval dirs")
    p_spl.add_argument("--run-dir", required=True)
    p_spl.add_argument("--out", required=True)
    p_spl.add_argument("--test-objects", type=int, default=100)
    p_spl.add_argument("--train-eval-objects", type=int, default=200)
    p_spl.add_argument("--val40-dir", default="data/datasets/dexonomy/dexonomy_val_40_native_apex_v2")
    p_spl.add_argument("--seed", type=int, default=42)
    p_spl.set_defaults(func=_cmd_split_run)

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

    p_diag = sub.add_parser("diagnose-dataset", help="Stage-by-stage failure analysis & telemetry audit")
    p_diag.add_argument("--dir", required=True)
    p_diag.add_argument("--examples", type=int, default=3)
    p_diag.set_defaults(func=_cmd_diagnose_dataset)

    p_eh = sub.add_parser("eval-human-hoi", help="Evaluate human-HOI physical/tracking/tactile/throughput")
    p_eh.add_argument("--dataset", required=True)
    p_eh.add_argument("--run-dir", required=True)
    p_eh.add_argument("--wall-time-s", type=float, default=None)
    p_eh.set_defaults(func=_cmd_eval_human_hoi)

    p_imp = sub.add_parser("import-dexx-force", help="Import & retarget DexX-Force trajectories to Rysen APEX")
    p_imp.add_argument("--dexx-root", default="data/dexx_force")
    p_imp.add_argument("--registry", default=str(DEFAULT_REGISTRY_DIR / "object_registry.jsonl"))
    p_imp.add_argument("--out", required=True)
    p_imp.add_argument("--max-refs", type=int, default=None)
    p_imp.add_argument("--shards", nargs="*", default=None)
    p_imp.add_argument("--opt-steps", type=int, default=180)
    p_imp.add_argument("--squeeze-rad", type=float, default=0.0)
    p_imp.add_argument("--device", default="cuda:0")
    p_imp.set_defaults(func=_cmd_import_dexx_force)

    p_dy = sub.add_parser("import-dexx-dexycb", help="Import & retarget 82 DexX-Force DexYCB trajectories")
    p_dy.add_argument("--dexx-root", default="data/dexx_force")
    p_dy.add_argument("--object-assets-root", required=True)
    p_dy.add_argument("--out", required=True)
    p_dy.add_argument("--max-refs", type=int, default=None)
    p_dy.add_argument("--opt-steps", type=int, default=180)
    p_dy.add_argument("--squeeze-rad", type=float, default=0.0)
    p_dy.add_argument("--device", default="cuda:0")
    p_dy.set_defaults(func=_cmd_import_dexx_dexycb)

    p_sp = sub.add_parser("import-spider-sharpa", help="Import & retarget SPIDER retarget_full Sharpa trajectories")
    p_sp.add_argument("--spider-root", required=True)
    p_sp.add_argument("--dataset-name", default="dexycb_lifted")
    p_sp.add_argument("--exclude-tasks-file", default=None)
    p_sp.add_argument("--out", required=True)
    p_sp.add_argument("--max-refs", type=int, default=None)
    p_sp.add_argument("--use-kinematic", action="store_true")
    p_sp.add_argument("--opt-steps", type=int, default=180)
    p_sp.add_argument("--squeeze-rad", type=float, default=0.0)
    p_sp.add_argument("--device", default="cuda:0")
    p_sp.set_defaults(func=_cmd_import_spider_sharpa)

    p_mig = sub.add_parser("migrate-shadow-templates", help="Migrate all 33 Feix Shadow templates to APEX")
    p_mig.add_argument("--out", default=str(DEXONOMY33_TAXONOMY_PATH))
    p_mig.add_argument("--opt-steps", type=int, default=250)
    p_mig.add_argument("--device", default="cuda:0")
    p_mig.set_defaults(func=_cmd_migrate_shadow_templates)

    p_ab = sub.add_parser("synthesize-matched-ab", help="Synthesize & plan native APEX grasps matched to reference candidates")
    p_ab.add_argument("--ref-candidates", required=True)
    p_ab.add_argument("--registry", required=True)
    p_ab.add_argument("--taxonomy", default=str(DEXONOMY33_TAXONOMY_PATH))
    p_ab.add_argument("--out", required=True)
    p_ab.add_argument("--episodes-per-grasp", type=int, default=1)
    p_ab.add_argument("--max-candidates", type=int, default=1)
    p_ab.add_argument("--n-init-points", type=int, default=512)
    p_ab.add_argument("--control-hz", type=float, default=50.0)
    p_ab.add_argument(
        "--approach-mode",
        choices=["random_init", "pregrasp_standoff"],
        default="pregrasp_standoff",
    )
    p_ab.add_argument("--evolve-rounds", type=int, default=0)
    p_ab.add_argument("--evolve-templates-out", default=None)
    p_ab.add_argument("--seed", type=int, default=42)
    p_ab.add_argument("--device", default="cuda:0")
    p_ab.set_defaults(func=_cmd_synthesize_matched_ab)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
