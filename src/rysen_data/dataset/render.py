"""Offline MuJoCo + PIL HUD showcase renderer for rysen_v1.0 physical execution episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..registry.object_registry import DEFAULT_REGISTRY_DIR, ObjectRegistry
from ..robot.apex_model import (
    ALL_HAND_JOINTS,
    FINGER_NAMES,
    FINGER_PAD_MAP,
    TACTILE_PAD_BODIES,
    load_native_apex_spec,
)
from ..schemas import EpisodeManifestRow, ObjectRecord, PHASE_NAMES
from .storage import DatasetReader


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _build_render_scene(obj: ObjectRecord) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build a visualization-only MuJoCo scene (smooth object mesh + high-res APEX hand)."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    # Studio 3-point lighting + tabletop.
    spec.worldbody.add_light(
        pos=[0.65, -0.65, 1.4],
        dir=[-0.4, 0.4, -0.8],
        diffuse=[0.85, 0.85, 0.85],
        specular=[0.35, 0.35, 0.35],
    )
    spec.worldbody.add_light(
        pos=[-0.60, 0.55, 1.1],
        dir=[0.4, -0.4, -0.7],
        diffuse=[0.45, 0.48, 0.52],
    )
    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.75, 0.75, 0.04],
        pos=[0.0, 0.0, -0.04],
        rgba=[0.86, 0.84, 0.80, 1.0],
    )

    # Load smooth simplified visual mesh of the object with a crisp cobalt tint.
    obj_mesh_path = Path(obj.simplified_mesh).resolve()
    obj_spec = mujoco.MjSpec()
    obj_spec.add_mesh(name="obj_mesh", file=str(obj_mesh_path), scale=list(obj.scale))
    ob = obj_spec.worldbody.add_body(name="object")
    ob.add_freejoint(name="object_free")
    ob.add_geom(
        name="obj_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="obj_mesh",
        rgba=[0.20, 0.56, 0.86, 1.0],
        contype=0,
        conaffinity=0,
    )
    obj_frame = spec.worldbody.add_frame()
    spec.attach(obj_spec, prefix="obj/", frame=obj_frame)

    # Load high-res APEX hand without tactile point spheres (clean visual surface).
    hand_spec = load_native_apex_spec(
        with_tactile=False,
        add_freejoint=True,
        reset_options_for_scene=True,
    )
    hand_frame = spec.worldbody.add_frame()
    spec.attach(hand_spec, prefix="hand/", frame=hand_frame)

    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    meta = {
        "obj_qadr": m.jnt_qposadr[m.joint("obj/object_free").id],
        "palm_qadr": m.jnt_qposadr[m.joint("hand/right_palm_free").id],
        "hand_qadr_21": [m.jnt_qposadr[m.joint(f"hand/{j}").id] for j in ALL_HAND_JOINTS],
    }
    return m, d, meta


def _draw_hud_panel(
    *,
    hud_w: int,
    height: int,
    row: EpisodeManifestRow,
    obj: ObjectRecord,
    step_idx: int,
    total_steps: int,
    t_sec: float,
    phase_id: int,
    lift_cm: float,
    wrist_force_n: float,
    peak_act_nm: float,
    pad_forces_16: np.ndarray,
    taxel_619: np.ndarray | None,
    fonts: tuple[Any, Any, Any],
) -> np.ndarray:
    f_title, f_body, f_small = fonts
    panel = Image.new("RGB", (hud_w, height), (20, 24, 32))
    draw = ImageDraw.Draw(panel)

    x0 = 16
    y = 14
    draw.text((x0, y), "RYSEN APEX DATA PIPELINE", fill=(96, 196, 255), font=f_title)
    y += 24
    exec_label = "D2 RL Teacher (PPO)" if row.executor_type == "rl_teacher" else "D1 Scripted Baseline"
    exec_col = (110, 235, 160) if row.executor_type == "rl_teacher" else (255, 200, 100)
    draw.text((x0, y), f"Backend: {exec_label}", fill=exec_col, font=f_body)
    y += 22

    short_obj = obj.object_id if len(obj.object_id) <= 28 else obj.object_id[:25] + "..."
    draw.text((x0, y), f"Obj: {short_obj}", fill=(230, 235, 242), font=f_small)
    y += 18
    draw.text((x0, y), f"Cat: {obj.category[:18]} | {obj.mass_kg*1000:.0f}g", fill=(175, 185, 200), font=f_small)
    y += 18
    draw.text((x0, y), f"Grasp: {row.grasp_type}", fill=(255, 215, 120), font=f_body)
    y += 26

    # Stage progress pill bar (8 stages: random_init..transfer).
    draw.line([(x0, y), (hud_w - x0, y)], fill=(50, 58, 72), width=1)
    y += 8
    pname = PHASE_NAMES[phase_id] if 0 <= phase_id < len(PHASE_NAMES) else "unknown"
    draw.text((x0, y), f"Phase [{phase_id+1}/8]: {pname.upper()}", fill=(255, 255, 255), font=f_body)
    y += 20
    bar_w = (hud_w - 2 * x0 - 7 * 3) // 8
    for p_i in range(8):
        bx = x0 + p_i * (bar_w + 3)
        col = (72, 205, 140) if p_i < phase_id else ((96, 196, 255) if p_i == phase_id else (48, 54, 68))
        draw.rectangle([bx, y, bx + bar_w, y + 10], fill=col)
    y += 20

    # Live kinematics & forces.
    draw.line([(x0, y), (hud_w - x0, y)], fill=(50, 58, 72), width=1)
    y += 8
    draw.text((x0, y), f"Time: {t_sec:5.2f}s  (Frame {step_idx}/{total_steps})", fill=(210, 220, 230), font=f_small)
    y += 18
    draw.text((x0, y), f"Obj Lift dz:  {lift_cm:+6.1f} cm", fill=(130, 230, 175), font=f_small)
    y += 18
    draw.text((x0, y), f"Wrist Wrench: {wrist_force_n:6.2f} N", fill=(210, 220, 230), font=f_small)
    y += 18
    draw.text((x0, y), f"Peak Act Tau: {peak_act_nm:6.2f} Nm", fill=(210, 220, 230), font=f_small)
    y += 24

    # 6-Region Object Contact Force Bars (Palm + 5 Fingers).
    draw.line([(x0, y), (hud_w - x0, y)], fill=(50, 58, 72), width=1)
    y += 8
    draw.text((x0, y), "Object Contact Forces (N):", fill=(180, 200, 220), font=f_body)
    y += 22

    pad_idx = {p: i for i, p in enumerate(TACTILE_PAD_BODIES)}
    reg_vals = [("Palm", float(pad_forces_16[pad_idx["right_palm_tactile"]]))]
    for f in FINGER_NAMES:
        cols = [pad_idx[p] for p in FINGER_PAD_MAP[f]]
        reg_vals.append((f.capitalize(), float(pad_forces_16[cols].sum())))

    max_bar = hud_w - x0 - 115
    for label, val in reg_vals:
        draw.text((x0, y), f"{label:<6}", fill=(220, 225, 235), font=f_small)
        bx0 = x0 + 60
        draw.rectangle([bx0, y + 2, bx0 + max_bar, y + 13], fill=(40, 46, 58))
        frac = min(val / 6.0, 1.0)
        fill_w = int(max_bar * frac)
        if fill_w > 0:
            col = (255, 115, 90) if val > 3.0 else (90, 210, 155)
            draw.rectangle([bx0, y + 2, bx0 + fill_w, y + 13], fill=col)
        draw.text((bx0 + max_bar + 6, y), f"{val:4.1f}", fill=(220, 225, 235), font=f_small)
        y += 20

    y += 8
    draw.line([(x0, y), (hud_w - x0, y)], fill=(50, 58, 72), width=1)
    y += 8
    # 619-taxel tactile summary + 4x4 pad heatmap.
    if taxel_619 is not None and taxel_619.size > 0:
        n_active = int((taxel_619 > 0.05).sum())
        peak_t = float(taxel_619.max())
        draw.text(
            (x0, y),
            f"Tactile 619: {n_active:3d} active | peak {peak_t:4.2f}N",
            fill=(255, 195, 110),
            font=f_small,
        )
    else:
        draw.text((x0, y), "16-Pad Tactile Map (N):", fill=(255, 195, 110), font=f_small)
    y += 22

    # 4x4 pad grid.
    cell_w, cell_h = 64, 22
    for idx_p in range(16):
        r, c = divmod(idx_p, 4)
        cx = x0 + c * (cell_w + 6)
        cy = y + r * (cell_h + 6)
        val = float(pad_forces_16[idx_p])
        intensity = min(val / 4.0, 1.0)
        bg = (
            int(38 + 210 * intensity),
            int(44 + 140 * intensity * (1.0 - 0.5 * intensity)),
            int(58 + 50 * (1.0 - intensity)),
        )
        draw.rectangle([cx, cy, cx + cell_w, cy + cell_h], fill=bg, outline=(70, 78, 92))
        short_p = TACTILE_PAD_BODIES[idx_p].removeprefix("right_").replace("tactile", "t")
        draw.text((cx + 4, cy + 4), short_p[:8], fill=(245, 245, 250), font=f_small)

    return np.asarray(panel, dtype=np.uint8)


def render_episode_frames(
    ep_arrays: dict[str, np.ndarray],
    obj: ObjectRecord,
    row: EpisodeManifestRow,
    *,
    width: int = 768,
    height: int = 576,
    hud_width: int = 320,
    stride: int = 2,
) -> list[np.ndarray]:
    """Render one recorded physical rollout with side-by-side 3D scene and tactile HUD."""
    m, d, meta = _build_render_scene(obj)
    renderer = mujoco.Renderer(m, height=height, width=width)

    vopt = mujoco.MjvOption()
    vopt.geomgroup[3] = 0
    vopt.geomgroup[4] = 0

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    init_obj = ep_arrays["object_pos"][0]
    cam.lookat[:] = [float(init_obj[0]), float(init_obj[1]), float(init_obj[2]) + 0.08]
    cam.distance = 0.48
    cam.elevation = -24.0
    cam.azimuth = 132.0

    fonts = (_load_font(17), _load_font(14), _load_font(12))
    s_cnt = int(ep_arrays["timestamps_s"].shape[0])
    init_z = float(ep_arrays["object_pos"][0, 2])
    frames: list[np.ndarray] = []

    for k in range(0, s_cnt, stride):
        mujoco.mj_resetData(m, d)
        d.qpos[meta["obj_qadr"] : meta["obj_qadr"] + 3] = ep_arrays["object_pos"][k]
        d.qpos[meta["obj_qadr"] + 3 : meta["obj_qadr"] + 7] = ep_arrays["object_quat_wxyz"][k]
        d.qpos[meta["palm_qadr"] : meta["palm_qadr"] + 3] = ep_arrays["wrist_pos"][k]
        d.qpos[meta["palm_qadr"] + 3 : meta["palm_qadr"] + 7] = ep_arrays["wrist_quat_wxyz"][k]
        for j_i, qadr in enumerate(meta["hand_qadr_21"]):
            d.qpos[qadr] = float(ep_arrays["hand_joint_pos"][k, j_i])
        mujoco.mj_forward(m, d)

        # Gentle camera follow as object lifts.
        cam.lookat[2] = float(0.6 * cam.lookat[2] + 0.4 * (ep_arrays["object_pos"][k, 2] + 0.06))
        renderer.update_scene(d, camera=cam, scene_option=vopt)
        rgb = renderer.render()

        act_idx = min(k, int(ep_arrays["actuator_force"].shape[0]) - 1)
        pad_f = np.linalg.norm(ep_arrays["tactile_pad_obj_force_w"][k], axis=-1)
        taxel_619 = ep_arrays["tactile_619_obj_normal"][k] if "tactile_619_obj_normal" in ep_arrays else None
        hud = _draw_hud_panel(
            hud_w=hud_width,
            height=height,
            row=row,
            obj=obj,
            step_idx=k,
            total_steps=s_cnt - 1,
            t_sec=float(ep_arrays["timestamps_s"][k]),
            phase_id=int(ep_arrays["phase_id"][k]),
            lift_cm=(float(ep_arrays["object_pos"][k, 2]) - init_z) * 100.0,
            wrist_force_n=float(np.linalg.norm(ep_arrays["wrist_wrench_constraint"][k, :3])),
            peak_act_nm=float(np.abs(ep_arrays["actuator_force"][act_idx]).max()) if act_idx >= 0 else 0.0,
            pad_forces_16=pad_f,
            taxel_619=taxel_619,
            fonts=fonts,
        )
        frames.append(np.concatenate([rgb, hud], axis=1))

    renderer.close()
    return frames


def render_dataset_showcase(
    dataset_dir: Path,
    output_mp4: Path,
    *,
    registry_path: Path = DEFAULT_REGISTRY_DIR / "object_registry.jsonl",
    max_clips: int = 6,
    fps: int = 25,
    stride: int = 2,
) -> dict[str, Any]:
    """Select diverse successful rollouts and encode an H.264 showcase .mp4."""
    reader = DatasetReader(dataset_dir)
    reg = ObjectRegistry.load(registry_path)

    succ_rows = [r for r in reader.manifest if r.success]
    if not succ_rows:
        succ_rows = list(reader.manifest)

    # Sort by richness of tactile contact + lift height, then pick distinct (grasp_type, object_id).
    succ_rows.sort(
        key=lambda r: (
            r.metrics.get("peak_tactile_619_force_n", 0.0) > 0.2,
            r.metrics.get("lift_height_m", 0.0) + 0.05 * r.metrics.get("mean_object_force_n", 0.0),
        ),
        reverse=True,
    )

    selected: list[EpisodeManifestRow] = []
    seen_types: set[str] = set()
    seen_objs: set[str] = set()
    # Pass 1: maximize unique grasp types and unique objects.
    for r in succ_rows:
        if r.grasp_type not in seen_types and r.object_id not in seen_objs:
            selected.append(r)
            seen_types.add(r.grasp_type)
            seen_objs.add(r.object_id)
            if len(selected) >= max_clips:
                break
    # Pass 2: fill remaining slots with unseen grasp types or unseen objects.
    if len(selected) < max_clips:
        for r in succ_rows:
            if r in selected:
                continue
            if r.grasp_type not in seen_types or r.object_id not in seen_objs:
                selected.append(r)
                seen_types.add(r.grasp_type)
                seen_objs.add(r.object_id)
                if len(selected) >= max_clips:
                    break
    if len(selected) < max_clips:
        for r in succ_rows:
            if r not in selected:
                selected.append(r)
                if len(selected) >= max_clips:
                    break

    output_mp4 = output_mp4.resolve()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_mp4),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
    )
    total_frames = 0
    rendered_meta: list[dict[str, Any]] = []
    for row in selected:
        ep = reader.load_episode(row.episode_id)
        obj = reg.get(row.object_id)
        frames = render_episode_frames(ep, obj, row, stride=stride)
        for fr in frames:
            writer.append_data(fr)
        # Brief 0.4s hold on final frame between clips.
        if frames:
            for _ in range(int(round(0.4 * fps))):
                writer.append_data(frames[-1])
                total_frames += 1
        total_frames += len(frames)
        rendered_meta.append(
            {
                "episode_id": row.episode_id,
                "object_id": row.object_id,
                "grasp_type": row.grasp_type,
                "executor_type": row.executor_type,
                "lift_height_m": row.metrics.get("lift_height_m", 0.0),
                "peak_tactile_619_force_n": row.metrics.get("peak_tactile_619_force_n", 0.0),
                "num_frames": len(frames),
            }
        )
    writer.close()

    return {
        "output_mp4": str(output_mp4),
        "fps": fps,
        "total_frames": total_frames,
        "duration_s": total_frames / float(fps),
        "clips": rendered_meta,
    }
