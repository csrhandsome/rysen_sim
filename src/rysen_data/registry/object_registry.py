"""Stage A: Unified Object Registry for DGN_5k and physics tabletop pose verification."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..schemas import ObjectRecord, read_jsonl, write_jsonl

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DGN5K_ROOT = REPO_ROOT / "assets" / "objects" / "DGN_5k"
DEFAULT_REGISTRY_DIR = REPO_ROOT / "data" / "registries"

_SOURCE_LICENSE_MAP: dict[str, tuple[str, str]] = {
    "core": ("ShapeNetCore (via Dexonomy DGN_5k)", "ShapeNet Terms + Dexonomy CC BY-NC 4.0"),
    "sem": ("ShapeNetSem (via Dexonomy DGN_5k)", "ShapeNet Terms + Dexonomy CC BY-NC 4.0"),
    "mujoco": (
        "Google Scanned Objects (via Dexonomy DGN_5k)",
        "CC BY 4.0 (GSO) + Dexonomy CC BY-NC 4.0",
    ),
    "ddg": ("DDG / YCB / KIT / BigBIRD (via Dexonomy DGN_5k)", "Upstream DDG/YCB + Dexonomy CC BY-NC 4.0"),
}


def _parse_object_source_and_category(object_id: str) -> tuple[str, str, str]:
    parts = object_id.split("_")
    prefix = parts[0] if parts else "unknown"
    asset_source, license_str = _SOURCE_LICENSE_MAP.get(
        prefix, (f"Unknown ({prefix})", "Unknown / Check upstream")
    )
    if prefix == "ddg" and len(parts) >= 3:
        category = f"{parts[1]}_{parts[2]}"
    elif len(parts) >= 2:
        category = parts[1]
    else:
        category = "unknown"
    return asset_source, license_str, category


def _choose_graspable_scale(unit_obb: list[float], available_scales: list[float]) -> float:
    """Pick a physically graspable scale from available scales or continuous range."""
    max_dim = max(float(v) for v in unit_obb) if unit_obb else 1.0
    max_dim = max(max_dim, 1e-3)
    # Target largest OBB dimension around ~0.11 m for single-hand dexterous manipulation.
    ideal = float(np.clip(0.11 / max_dim, 0.05, 0.20))
    if available_scales:
        best = min(available_scales, key=lambda s: abs(s - ideal))
        return float(best)
    return round(ideal, 3)


def _count_coacd_hulls(coacd_xml: Path) -> int:
    try:
        tree = ET.parse(coacd_xml)
        root = tree.getroot()
        return sum(
            1
            for g in root.iter("geom")
            if g.attrib.get("contype", "1") != "0" or g.attrib.get("conaffinity", "1") != "0"
        )
    except Exception:
        return 0


def build_dgn5k_object_registry(
    dgn_root: Path = DEFAULT_DGN5K_ROOT,
    output_jsonl: Path | None = None,
    summary_json: Path | None = None,
    *,
    default_friction: tuple[float, float, float] = (1.0, 0.01, 0.001),
    default_density: float = 600.0,
    mass_range_kg: tuple[float, float] = (0.05, 0.50),
) -> dict[str, Any]:
    """Scan all DGN_5k object directories and produce a validated ObjectRegistry JSONL."""
    dgn_root = dgn_root.resolve()
    processed_dir = dgn_root / "processed_data"
    scene_cfg_dir = dgn_root / "scene_cfg"
    split_dir = dgn_root / "valid_split"

    if output_jsonl is None:
        output_jsonl = DEFAULT_REGISTRY_DIR / "object_registry.jsonl"
    if summary_json is None:
        summary_json = DEFAULT_REGISTRY_DIR / "object_registry_summary.json"

    train_ids = set(json.loads((split_dir / "train.json").read_text(encoding="utf-8")))
    test_ids = set(json.loads((split_dir / "test.json").read_text(encoding="utf-8")))
    all_valid_ids = set(json.loads((split_dir / "all.json").read_text(encoding="utf-8")))

    obj_dirs = sorted(p for p in processed_dir.iterdir() if p.is_dir())
    records: list[dict[str, Any]] = []
    status_counts: dict[str, int] = defaultdict(int)
    source_counts: dict[str, int] = defaultdict(int)
    category_counts: dict[str, int] = defaultdict(int)

    for obj_dir in obj_dirs:
        obj_id = obj_dir.name
        asset_source, license_str, category = _parse_object_source_and_category(obj_id)
        split = "train" if obj_id in train_ids else ("test" if obj_id in test_ids else "excluded")

        visual_mesh = obj_dir / "mesh" / "normalized.obj"
        simplified_mesh = obj_dir / "mesh" / "simplified.obj"
        coacd_xml = obj_dir / "urdf" / "coacd.xml"
        info_json = obj_dir / "info" / "simplified.json"
        poses_json = obj_dir / "info" / "tabletop_pose.json"
        floating_dir = scene_cfg_dir / obj_id / "floating"

        available_scales: list[float] = []
        if floating_dir.is_dir():
            for npy in sorted(floating_dir.glob("scale*.npy")):
                m = re.match(r"scale(\d+)\.npy$", npy.name)
                if m:
                    available_scales.append(int(m.group(1)) / 100.0)

        missing: list[str] = []
        for label, path in (
            ("normalized.obj", visual_mesh),
            ("simplified.obj", simplified_mesh),
            ("coacd.xml", coacd_xml),
            ("simplified.json", info_json),
            ("tabletop_pose.json", poses_json),
        ):
            if not path.is_file():
                missing.append(label)

        if missing:
            status = "invalid_missing_files"
            reason = f"Missing files: {', '.join(missing)}"
            rec = ObjectRecord(
                object_id=obj_id,
                category=category,
                asset_source=asset_source,
                license=license_str,
                split=split,
                visual_mesh=str(visual_mesh),
                collision_xml=str(coacd_xml),
                simplified_mesh=str(simplified_mesh),
                info_json=str(info_json),
                tabletop_pose_json=str(poses_json),
                scale=[0.08, 0.08, 0.08],
                available_scales=available_scales,
                unit_volume=0.0,
                unit_obb=[0.0, 0.0, 0.0],
                unit_gravity_center=[0.0, 0.0, 0.0],
                mass_kg=0.1,
                density_kg_m3=default_density,
                inertia_diag=[1e-4, 1e-4, 1e-4],
                friction=list(default_friction),
                num_convex_hulls=0,
                stable_tabletop_poses=[],
                validation_status=status,
                failure_reason=reason,
            )
            records.append(rec.to_dict())
            status_counts[status] += 1
            source_counts[asset_source] += 1
            continue

        info = json.loads(info_json.read_text(encoding="utf-8"))
        poses_raw = json.loads(poses_json.read_text(encoding="utf-8"))
        unit_obb = [float(x) for x in info.get("obb", [1.0, 1.0, 1.0])]
        unit_com = [float(x) for x in info.get("gravity_center", [0.0, 0.0, 0.0])]
        unit_vol = float(info.get("mass", 0.0))
        num_hulls = _count_coacd_hulls(coacd_xml)

        if not poses_raw:
            status = "invalid_empty_poses"
            reason = "tabletop_pose.json has 0 poses"
        elif unit_vol <= 1e-8 or min(unit_obb) <= 1e-5 or num_hulls <= 0:
            status = "invalid_degenerate_mesh"
            reason = f"unit_vol={unit_vol:.3e}, num_hulls={num_hulls}"
        elif obj_id not in all_valid_ids:
            status = "invalid_not_in_valid_split"
            reason = "Excluded from DGN_5k valid_split/all.json"
        else:
            status = "valid_static"
            reason = ""

        scale_val = _choose_graspable_scale(unit_obb, available_scales)
        scale_vec = [scale_val, scale_val, scale_val]
        scaled_vol = max(unit_vol * (scale_val**3), 1e-7)
        mass_kg = float(np.clip(scaled_vol * default_density, mass_range_kg[0], mass_range_kg[1]))
        density = float(mass_kg / scaled_vol)

        # Box-approximation inertia tensor at target scale (used as registry summary;
        # MuJoCo computes exact mesh-union inertia from density during MjSpec compilation).
        sx, sy, sz = (max(d * scale_val, 1e-3) for d in unit_obb)
        inertia_diag = [
            float(mass_kg * (sy**2 + sz**2) / 12.0),
            float(mass_kg * (sx**2 + sz**2) / 12.0),
            float(mass_kg * (sx**2 + sy**2) / 12.0),
        ]

        scaled_poses: list[list[float]] = []
        for p in poses_raw:
            if len(p) == 7 and all(np.isfinite(x) for x in p):
                q = np.asarray(p[3:7], dtype=np.float64)
                qn = float(np.linalg.norm(q))
                if qn > 1e-6:
                    q = q / qn
                    scaled_poses.append(
                        [
                            float(p[0] * scale_val),
                            float(p[1] * scale_val),
                            float(p[2] * scale_val),
                            float(q[0]),
                            float(q[1]),
                            float(q[2]),
                            float(q[3]),
                        ]
                    )

        if status == "valid_static" and not scaled_poses:
            status = "invalid_empty_poses"
            reason = "No finite poses in tabletop_pose.json"

        rec = ObjectRecord(
            object_id=obj_id,
            category=category,
            asset_source=asset_source,
            license=license_str,
            split=split,
            visual_mesh=str(visual_mesh),
            collision_xml=str(coacd_xml),
            simplified_mesh=str(simplified_mesh),
            info_json=str(info_json),
            tabletop_pose_json=str(poses_json),
            scale=scale_vec,
            available_scales=available_scales,
            unit_volume=unit_vol,
            unit_obb=unit_obb,
            unit_gravity_center=unit_com,
            mass_kg=mass_kg,
            density_kg_m3=density,
            inertia_diag=inertia_diag,
            friction=list(default_friction),
            num_convex_hulls=num_hulls,
            stable_tabletop_poses=scaled_poses,
            validation_status=status,
            failure_reason=reason,
        )
        records.append(rec.to_dict())
        status_counts[status] += 1
        source_counts[asset_source] += 1
        if status.startswith("valid"):
            category_counts[category] += 1

    write_jsonl(output_jsonl, records)
    summary = {
        "dgn_root": str(dgn_root),
        "total_scanned": len(records),
        "status_counts": dict(status_counts),
        "source_counts": dict(source_counts),
        "num_valid_categories": len(category_counts),
        "top_categories": sorted(category_counts.items(), key=lambda kv: -kv[1])[:20],
        "registry_path": str(output_jsonl),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def build_object_mjspec(record: ObjectRecord, *, static: bool = False) -> mujoco.MjSpec:
    """Compile a DGN_5k object coacd.xml into an MjSpec with calibrated uniform density."""
    xml_path = Path(record.collision_xml).resolve()
    spec = mujoco.MjSpec.from_file(str(xml_path))
    urdf_dir = xml_path.parent
    spec.modelfiledir = str(urdf_dir)

    for mesh in spec.meshes:
        if mesh.file:
            mesh.file = str((urdf_dir / mesh.file).resolve())
        mesh.scale = list(record.scale)

    obj_body = spec.body("object")
    if not static:
        obj_body.add_freejoint(name="object_free")

    # Apply calibrated physical parameters uniformly across convex hulls via density.
    # Visual geoms remain non-colliding with zero mass.
    for geom in obj_body.geoms:
        is_visual = geom.contype == 0 and geom.conaffinity == 0
        if is_visual:
            geom.density = 0.0
            geom.mass = 0.0
        else:
            geom.condim = 3
            geom.friction = list(record.friction)
            geom.density = float(record.density_kg_m3)
            geom.solref = [0.01, 1.0]
            geom.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]

    return spec


def validate_tabletop_poses_physics(
    registry_jsonl: Path,
    object_ids: list[str] | None = None,
    *,
    max_objects: int = 20,
    max_poses_per_obj: int = 4,
    settle_steps: int = 250,
    max_disp_m: float = 0.025,
    max_tilt_deg: float = 12.0,
) -> dict[str, Any]:
    """Verify tabletop resting poses under real MuJoCo gravity (-9.81 m/s^2) on a flat plane."""
    rows = read_jsonl(registry_jsonl)
    by_id = {r["object_id"]: r for r in rows}

    if object_ids is None:
        candidates = [r["object_id"] for r in rows if r["validation_status"].startswith("valid")]
        target_ids = candidates[:max_objects]
    else:
        target_ids = object_ids[:max_objects]

    tested = 0
    passed_objs = 0
    total_poses_checked = 0
    total_poses_stable = 0

    for oid in target_ids:
        row = by_id.get(oid)
        if row is None or not row["validation_status"].startswith("valid"):
            continue
        rec = ObjectRecord.from_dict(row)
        if not rec.stable_tabletop_poses:
            continue

        tested += 1
        obj_spec = build_object_mjspec(rec, static=False)
        scene = mujoco.MjSpec()
        scene.option.timestep = 0.002
        scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        scene.option.gravity = [0.0, 0.0, -9.81]
        scene.worldbody.add_geom(
            name="table",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[2.0, 2.0, 0.1],
            pos=[0.0, 0.0, 0.0],
            friction=[1.0, 0.01, 0.001],
            condim=3,
        )
        frame = scene.worldbody.add_frame()
        scene.attach(obj_spec, prefix="obj/", frame=frame)
        m = scene.compile()
        d = mujoco.MjData(m)

        stable_poses: list[list[float]] = []
        for pose in rec.stable_tabletop_poses[:max_poses_per_obj]:
            total_poses_checked += 1
            mujoco.mj_resetData(m, d)
            d.qpos[:7] = np.asarray(pose, dtype=np.float64)
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            for _ in range(settle_steps):
                mujoco.mj_step(m, d)
            final_pose = d.qpos[:7].copy()
            disp = float(np.linalg.norm(final_pose[:3] - np.asarray(pose[:3])))
            r_init = Rotation.from_quat(pose[3:7], scalar_first=True)
            r_fin = Rotation.from_quat(final_pose[3:7], scalar_first=True)
            tilt_deg = float(np.rad2deg((r_init.inv() * r_fin).magnitude()))
            if disp <= max_disp_m and tilt_deg <= max_tilt_deg and final_pose[2] > -0.05:
                stable_poses.append([float(x) for x in final_pose])
                total_poses_stable += 1

        if stable_poses:
            passed_objs += 1
            row["stable_tabletop_poses"] = stable_poses + rec.stable_tabletop_poses[max_poses_per_obj:]
            row["validation_status"] = "valid_physics"
            row["failure_reason"] = ""
        else:
            row["validation_status"] = "invalid_unstable_pose"
            row["failure_reason"] = "All tested tabletop poses tipped or drifted during gravity settle"

    write_jsonl(registry_jsonl, rows)
    return {
        "tested_objects": tested,
        "passed_objects": passed_objs,
        "poses_checked": total_poses_checked,
        "poses_stable": total_poses_stable,
    }


def _relocate_asset_path(path_str: str) -> str:
    """Resolve an object asset path locally when registry JSONL came from another host."""
    if not path_str or Path(path_str).exists():
        return path_str
    marker = "assets/objects/"
    idx = path_str.find(marker)
    if idx != -1:
        candidate = REPO_ROOT / path_str[idx:]
        if candidate.exists():
            return str(candidate)
    return path_str


class ObjectRegistry:
    """Query interface over object_registry.jsonl."""

    def __init__(self, records: list[ObjectRecord]) -> None:
        self.records = records
        self._by_id = {r.object_id: r for r in records}

    @classmethod
    def load(cls, path: Path = DEFAULT_REGISTRY_DIR / "object_registry.jsonl") -> ObjectRegistry:
        records: list[ObjectRecord] = []
        for row in read_jsonl(path):
            rec = ObjectRecord.from_dict(row)
            rec.visual_mesh = _relocate_asset_path(rec.visual_mesh)
            rec.collision_xml = _relocate_asset_path(rec.collision_xml)
            rec.simplified_mesh = _relocate_asset_path(rec.simplified_mesh)
            rec.info_json = _relocate_asset_path(rec.info_json)
            rec.tabletop_pose_json = _relocate_asset_path(rec.tabletop_pose_json)
            records.append(rec)
        return cls(records)

    def get(self, object_id: str) -> ObjectRecord:
        return self._by_id[object_id]

    def valid_records(
        self,
        *,
        split: str | None = None,
        max_hulls: int | None = None,
        category: str | None = None,
    ) -> list[ObjectRecord]:
        out: list[ObjectRecord] = []
        for r in self.records:
            if not r.validation_status.startswith("valid"):
                continue
            if split is not None and r.split != split:
                continue
            if max_hulls is not None and r.num_convex_hulls > max_hulls:
                continue
            if category is not None and r.category != category:
                continue
            out.append(r)
        return out

    def sample_diverse(
        self,
        num_objects: int,
        *,
        split: str | None = None,
        max_hulls: int = 48,
        seed: int = 42,
    ) -> list[ObjectRecord]:
        """Deterministically sample objects spanning distinct categories first."""
        valid = self.valid_records(split=split, max_hulls=max_hulls)
        by_cat: dict[str, list[ObjectRecord]] = defaultdict(list)
        for r in valid:
            by_cat[r.category].append(r)
        rng = np.random.default_rng(seed)
        cats = sorted(by_cat.keys())
        rng.shuffle(cats)
        for c in cats:
            by_cat[c].sort(key=lambda r: r.object_id)

        selected: list[ObjectRecord] = []
        round_idx = 0
        while len(selected) < num_objects:
            added = False
            for c in cats:
                if round_idx < len(by_cat[c]):
                    selected.append(by_cat[c][round_idx])
                    added = True
                    if len(selected) >= num_objects:
                        break
            if not added:
                break
            round_idx += 1
        return selected
