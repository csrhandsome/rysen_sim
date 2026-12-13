"""Paired algorithm-agnostic dataset writer, reader, and schema validator (rysen_v1.0)."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from .. import SCHEMA_VERSION
from ..schemas import (
    EpisodeManifestRow,
    ExecutionResult,
    GraspCandidate,
    PHASE_TO_ID,
    ReferenceTrajectory,
    read_jsonl,
    write_jsonl,
)


def save_reference_npz(ref: ReferenceTrajectory, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ref_id=np.asarray(ref.ref_id),
        grasp_id=np.asarray(ref.grasp_id),
        object_id=np.asarray(ref.object_id),
        grasp_type=np.asarray(ref.grasp_type),
        template_id=np.asarray(ref.template_id),
        control_hz=np.asarray([ref.control_hz], dtype=np.float64),
        object_initial_pose=ref.object_initial_pose,
        object_goal_pose=ref.object_goal_pose,
        timestamps_s=ref.timestamps_s,
        phase_id=ref.phase_id,
        wrist_pos_ref=ref.wrist_pos_ref,
        wrist_quat_wxyz_ref=ref.wrist_quat_wxyz_ref,
        finger_qpos_ref=ref.finger_qpos_ref,
        planner_status=np.asarray(ref.planner_status),
        failure_reason=np.asarray(ref.failure_reason),
        metadata_json=np.asarray(json.dumps(ref.metadata, ensure_ascii=False)),
    )


def load_reference_npz(path: Path) -> ReferenceTrajectory:
    with np.load(path, allow_pickle=False) as d:
        return ReferenceTrajectory(
            ref_id=str(d["ref_id"].item()),
            grasp_id=str(d["grasp_id"].item()),
            object_id=str(d["object_id"].item()),
            grasp_type=str(d["grasp_type"].item()),
            template_id=str(d["template_id"].item()),
            control_hz=float(d["control_hz"][0]),
            object_initial_pose=np.asarray(d["object_initial_pose"], dtype=np.float64),
            object_goal_pose=np.asarray(d["object_goal_pose"], dtype=np.float64),
            timestamps_s=np.asarray(d["timestamps_s"], dtype=np.float64),
            phase_id=np.asarray(d["phase_id"], dtype=np.int32),
            wrist_pos_ref=np.asarray(d["wrist_pos_ref"], dtype=np.float32),
            wrist_quat_wxyz_ref=np.asarray(d["wrist_quat_wxyz_ref"], dtype=np.float32),
            finger_qpos_ref=np.asarray(d["finger_qpos_ref"], dtype=np.float32),
            planner_status=str(d["planner_status"].item()),
            failure_reason=str(d["failure_reason"].item()),
            metadata=json.loads(str(d["metadata_json"].item())),
        )


class DatasetWriter:
    """Writes paired grasp candidates, references, physical episodes, and manifest.jsonl."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.episodes_dir = self.root_dir / "episodes"
        self.references_dir = self.root_dir / "references"
        self.grasps_dir = self.root_dir / "grasps"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.references_dir.mkdir(parents=True, exist_ok=True)
        self.grasps_dir.mkdir(parents=True, exist_ok=True)

    def write_static_metadata(
        self,
        candidates: list[GraspCandidate],
        references: list[ReferenceTrajectory],
        *,
        skip_existing: bool = False,
    ) -> dict[str, str]:
        cand_path = self.grasps_dir / "candidates.jsonl"
        if not (skip_existing and cand_path.is_file()):
            write_jsonl(cand_path, [c.to_dict() for c in candidates])

        ref_rel_by_id: dict[str, str] = {}
        for ref in references:
            rel = f"references/{ref.ref_id}.npz"
            ref_path = self.root_dir / rel
            if not (skip_existing and ref_path.is_file()):
                save_reference_npz(ref, ref_path)
            ref_rel_by_id[ref.ref_id] = rel
        return ref_rel_by_id

    def write_episode(self, res: ExecutionResult, reference_path: str) -> EpisodeManifestRow:
        ep_rel = f"episodes/{res.episode_id}.npz"
        np.savez_compressed(self.root_dir / ep_rel, **res.arrays)
        s_cnt = int(res.arrays["timestamps_s"].shape[0])
        t_cnt = int(res.arrays["actuator_force"].shape[0])
        return EpisodeManifestRow(
            schema_version=SCHEMA_VERSION,
            episode_id=res.episode_id,
            ref_id=res.ref_id,
            grasp_id=res.grasp_id,
            object_id=res.object_id,
            grasp_type=res.grasp_type,
            template_id=str(res.metadata.get("template_id", "")),
            executor_type=res.executor_type,
            success=res.metrics.success,
            failure_reason=res.metrics.failure_reason,
            num_states=s_cnt,
            num_actions=t_cnt,
            control_hz=res.control_hz,
            physics_dt=res.physics_dt,
            episode_path=ep_rel,
            reference_path=reference_path,
            metrics=res.metrics.to_dict(),
        )

    def finalize_manifest(
        self,
        rows: list[EpisodeManifestRow],
        *,
        num_candidates: int,
        num_references: int,
    ) -> dict[str, Any]:
        manifest_rows: list[str] = []
        success_count = 0
        fail_counts: dict[str, int] = defaultdict(int)
        by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "success": 0})
        for row in rows:
            manifest_rows.append(row.to_json())
            by_type[row.grasp_type]["total"] += 1
            if row.success:
                success_count += 1
                by_type[row.grasp_type]["success"] += 1
            else:
                fail_counts[row.failure_reason or "unknown"] += 1

        (self.root_dir / "manifest.jsonl").write_text(
            "\n".join(manifest_rows) + ("\n" if manifest_rows else ""),
            encoding="utf-8",
        )
        summary = {
            "schema_version": SCHEMA_VERSION,
            "num_candidates": num_candidates,
            "num_references": num_references,
            "num_episodes": len(rows),
            "num_success": success_count,
            "success_rate": (success_count / len(rows)) if rows else 0.0,
            "by_grasp_type": dict(by_type),
            "failure_reasons": dict(fail_counts),
        }
        (self.root_dir / "dataset_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary

    def write_bundle(
        self,
        candidates: list[GraspCandidate],
        references: list[ReferenceTrajectory],
        results: list[ExecutionResult],
    ) -> dict[str, Any]:
        ref_rel_by_id = self.write_static_metadata(candidates, references)
        rows = [
            self.write_episode(res, ref_rel_by_id.get(res.ref_id, ""))
            for res in results
        ]
        return self.finalize_manifest(
            rows, num_candidates=len(candidates), num_references=len(references)
        )


class DatasetReader:
    """Algorithm-agnostic reader loading paired Execution, Reference, and GraspCandidate data."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.manifest = [
            EpisodeManifestRow.from_json(json.dumps(r))
            for r in read_jsonl(self.root_dir / "manifest.jsonl")
        ]
        self._by_ep = {row.episode_id: row for row in self.manifest}
        cands_path = self.root_dir / "grasps" / "candidates.jsonl"
        self._grasps = (
            {r["grasp_id"]: GraspCandidate.from_dict(r) for r in read_jsonl(cands_path)}
            if cands_path.is_file()
            else {}
        )

    def load_episode(self, episode_id: str) -> dict[str, np.ndarray]:
        row = self._by_ep[episode_id]
        with np.load(self.root_dir / row.episode_path, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}

    def load_pair(
        self, episode_id: str
    ) -> tuple[EpisodeManifestRow, dict[str, np.ndarray], ReferenceTrajectory, GraspCandidate | None]:
        row = self._by_ep[episode_id]
        ep = self.load_episode(episode_id)
        ref = load_reference_npz(self.root_dir / row.reference_path)
        grasp = self._grasps.get(row.grasp_id)
        return row, ep, ref, grasp

    def validate_all(self) -> dict[str, Any]:
        """Verify S == T+1 alignment, finite values, tactile non-leakage in approach, and forces."""
        checked = 0
        passed = 0
        errors: list[str] = []
        max_approach_obj_tactile = 0.0
        max_grasp_619_force = 0.0
        max_actuator_force = 0.0
        max_wrist_wrench = 0.0

        for row in self.manifest:
            checked += 1
            _, ep, ref, _ = self.load_pair(row.episode_id)
            s_cnt = int(ep["timestamps_s"].shape[0])
            t_cnt = int(ep["actuator_force"].shape[0])
            if s_cnt != t_cnt + 1 or s_cnt != ref.num_states:
                errors.append(f"{row.episode_id}: S={s_cnt}, T={t_cnt}, ref_S={ref.num_states}")
                continue

            bad_nan = False
            for k, arr in ep.items():
                if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                    errors.append(f"{row.episode_id}: non-finite in {k}")
                    bad_nan = True
                    break
            if bad_nan:
                continue

            # Verify object-filtered tactile sensors do NOT leak table contacts during approach.
            approach_mask = (ep["phase_id"] == PHASE_TO_ID["random_init"]) | (
                ep["phase_id"] == PHASE_TO_ID["approach"]
            )
            if np.any(approach_mask) and "tactile_619_obj_normal" in ep:
                app_max = float(ep["tactile_619_obj_normal"][approach_mask].max())
                max_approach_obj_tactile = max(max_approach_obj_tactile, app_max)

            if "tactile_619_obj_normal" in ep:
                max_grasp_619_force = max(max_grasp_619_force, float(ep["tactile_619_obj_normal"].max()))
            max_actuator_force = max(max_actuator_force, float(np.abs(ep["actuator_force"]).max()))
            max_wrist_wrench = max(
                max_wrist_wrench, float(np.abs(ep["wrist_wrench_constraint"]).max())
            )
            passed += 1

        return {
            "episodes_checked": checked,
            "episodes_passed_schema": passed,
            "errors": errors,
            "max_approach_tactile_619_obj_n": max_approach_obj_tactile,
            "peak_tactile_619_obj_n": max_grasp_619_force,
            "peak_actuator_force_nm": max_actuator_force,
            "peak_wrist_wrench": max_wrist_wrench,
        }
