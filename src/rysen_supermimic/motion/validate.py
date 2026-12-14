"""Physics replay validation and video rendering for retargeted PenSpinReference clips."""

from __future__ import annotations

from pathlib import Path

import mujoco as mj
import numpy as np

from ..assets.apex_mjlab import get_apex_fixed_spec
from ..assets.hand import (
    APEX_ACTIVE_JOINTS,
    APEX_ALL_JOINTS,
    PALM_ORIGIN,
    PALM_QUAT,
    expand_active_to_21,
)
from ..assets.pen import get_tracking_pen_spec
from .reference import PenSpinReference


def validate_pen_reference_physics(
    ref: PenSpinReference,
    *,
    hold_steps: int = 10,
    video_path: Path | None = None,
    pen_mass: float = 0.030,
) -> dict[str, float]:
    """Replay a retargeted ``PenSpinReference`` in MuJoCo (PD tracking) and measure stability."""
    hand = get_apex_fixed_spec(tactiles_619=False)
    palm = hand.body("right_palm_link")
    palm.pos = list(PALM_ORIGIN)
    palm.quat = list(PALM_QUAT)
    pen = get_tracking_pen_spec(mass=pen_mass)
    hand.attach(pen, prefix="object_", frame=hand.worldbody.add_frame())
    if video_path is not None:
        cam = hand.worldbody.add_camera(
            name="validate_cam",
            pos=[0.32, -0.26, 0.56],
            xyaxes=[0.63, 0.77, 0.0, -0.25, 0.21, 0.94],
        )
        del cam
    model = hand.compile()
    model.opt.timestep = 0.005
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.impratio = 2.0
    data = mj.MjData(model)

    active_jids = np.array([model.joint(n).id for n in APEX_ACTIVE_JOINTS])
    all_jids = np.array([model.joint(n).id for n in APEX_ALL_JOINTS])
    drives = np.array([model.actuator(f"act_{n}").id for n in APEX_ACTIVE_JOINTS])
    all_qadr = model.jnt_qposadr[all_jids]
    all_vadr = model.jnt_dofadr[all_jids]
    obj_qadr = model.joint("object_cube_freejoint").qposadr.item()
    obj_vadr = model.joint("object_cube_freejoint").dofadr.item()
    palm_id = model.body("right_palm_link").id

    mj.mj_resetData(model, data)
    mj.mj_forward(model, data)
    palm_pos_w = np.array(PALM_ORIGIN, dtype=np.float64)
    palm_rot_w = data.xmat[palm_id].reshape(3, 3).copy()

    def _to_world_pose(pos_l: np.ndarray, quat_l: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_w = palm_pos_w + palm_rot_w @ pos_l
        R_l = np.zeros(9)
        mj.mju_quat2Mat(R_l, quat_l.astype(np.float64))
        R_w = palm_rot_w @ R_l.reshape(3, 3)
        q_w = np.zeros(4)
        mj.mju_mat2Quat(q_w, R_w.reshape(9))
        return p_w, q_w

    # Initialize at t=0.
    p0, q0 = _to_world_pose(ref.pen_pos[0], ref.pen_quat[0])
    data.qpos[all_qadr] = ref.hand_qpos[0]
    data.qpos[obj_qadr : obj_qadr + 3] = p0
    data.qpos[obj_qadr + 3 : obj_qadr + 7] = q0
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)

    frames = []
    renderer = None
    if video_path is not None:
        renderer = mj.Renderer(model, height=480, width=640)

    substeps = max(1, round(ref.frame_dt / model.opt.timestep))
    pos_errors = []
    shaft_errors_deg = []
    min_z_rel = 1.0
    dropped_step = None
    T = ref.time.shape[0]

    for step_idx in range(-hold_steps, T):
        t = max(0, step_idx)
        data.ctrl[drives] = ref.hand_ctrl[t]
        mj.mj_step(model, data, nstep=substeps)

        cur_p_l = palm_rot_w.T @ (data.qpos[obj_qadr : obj_qadr + 3] - palm_pos_w)
        R_cur_w = np.zeros(9)
        mj.mju_quat2Mat(R_cur_w, data.qpos[obj_qadr + 3 : obj_qadr + 7])
        R_cur_l = palm_rot_w.T @ R_cur_w.reshape(3, 3)
        R_ref_l = np.zeros(9)
        mj.mju_quat2Mat(R_ref_l, ref.pen_quat[t].astype(np.float64))
        R_ref_l = R_ref_l.reshape(3, 3)

        pos_err = float(np.linalg.norm(cur_p_l - ref.pen_pos[t]))
        cos_axis = float(np.clip(np.dot(R_cur_l[:, 0], R_ref_l[:, 0]), -1.0, 1.0))
        ang_err = float(np.degrees(np.arccos(cos_axis)))
        pos_errors.append(pos_err)
        shaft_errors_deg.append(ang_err)
        min_z_rel = min(min_z_rel, float(data.qpos[obj_qadr + 2] - palm_pos_w[2]))
        if dropped_step is None and pos_err > 0.08:
            dropped_step = step_idx

        if renderer is not None:
            renderer.update_scene(data, camera="validate_cam")
            frames.append(renderer.render().copy())

    if renderer is not None and video_path is not None:
        renderer.close()
        video_path = Path(video_path)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import imageio.v2 as imageio

            imageio.mimsave(str(video_path), frames, fps=round(1.0 / ref.frame_dt))
        except Exception:
            pass

    return {
        "frames": float(T),
        "mean_pos_err_cm": float(np.mean(pos_errors) * 100.0),
        "mean_shaft_err_deg": float(np.mean(shaft_errors_deg)),
        "first_1s_pos_err_cm": float(np.mean(pos_errors[: min(len(pos_errors), hold_steps + 50)]) * 100.0),
        "survived_steps": float(dropped_step if dropped_step is not None else T),
        "init_pen_z_rel_m": float(min_z_rel),
    }
