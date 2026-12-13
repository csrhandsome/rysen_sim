"""Force-closure contact wrench QP solvers (PyTorch batched + SciPy single-sample)."""

from __future__ import annotations

from pathlib import Path
import sys
import types

import numpy as np
from scipy.optimize import lsq_linear
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
DEXONOMY_ROOT = REPO_ROOT / "third_party" / "Dexonomy"


def ensure_dexonomy_warp_ready() -> None:
    """Expose third_party/Dexonomy and provide Warp >= 1.12 wp.torch shim."""
    import warp as wp

    if not hasattr(wp, "torch"):
        wp_torch = types.ModuleType("warp.torch")
        wp_torch.device_from_torch = wp.device_from_torch
        wp_torch.from_torch = wp.from_torch
        wp_torch.stream_from_torch = wp.stream_from_torch
        wp.torch = wp_torch
    path_str = str(DEXONOMY_ROOT)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def batched_force_closure_qp(
    pos_w: torch.Tensor,
    normal_w: torch.Tensor,
    ext_wrench: torch.Tensor,
    ext_center: torch.Tensor,
    miu_coef: tuple[float, float] = (0.4, 0.01),
    max_batch: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Dexonomy's GPU-batched RELU-QP force-closure check in bounded chunks."""
    ensure_dexonomy_warp_ready()
    from dexonomy.qp.qp_batched import get_qp_error_batched

    n_total = int(pos_w.shape[0])
    if n_total == 0:
        return (
            torch.zeros((0, pos_w.shape[1], 3), dtype=pos_w.dtype, device=pos_w.device),
            torch.zeros((0,), dtype=pos_w.dtype, device=pos_w.device),
        )
    if max_batch <= 0 or n_total <= max_batch:
        return get_qp_error_batched(pos_w, normal_w, ext_wrench, ext_center, miu_coef=miu_coef)

    forces_chunks: list[torch.Tensor] = []
    err_chunks: list[torch.Tensor] = []
    for start in range(0, n_total, max_batch):
        end = min(start + max_batch, n_total)
        f_chunk, err_chunk = get_qp_error_batched(
            pos_w[start:end],
            normal_w[start:end],
            ext_wrench[start:end],
            ext_center[start:end],
            miu_coef=miu_coef,
        )
        forces_chunks.append(f_chunk)
        err_chunks.append(err_chunk)
    return torch.cat(forces_chunks, dim=0), torch.cat(err_chunks, dim=0)


def _orthonormal_tangent_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-8)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, ref)
    t1 /= max(float(np.linalg.norm(t1)), 1e-8)
    t2 = np.cross(n, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-8)
    return n, t1, t2


def solve_single_contact_qp(
    positions_w: np.ndarray,
    normals_w: np.ndarray,
    ext_wrench: np.ndarray,
    com_w: np.ndarray,
    *,
    mu: float = 0.5,
    max_normal_force: float = 6.0,
    min_total_force: float = 1.5,
) -> tuple[np.ndarray, float]:
    """Solve bounded least-squares contact force closure without external QP binaries.

    Each contact i has 5 non-negative friction-pyramid / normal basis weights:
      f_i = n_i * (c_0 + c_1 + c_2 + c_3) + mu * (c_0*t1 - c_1*t1 + c_2*t2 - c_3*t2)
    Wait: summing 4 edge rays of the linearized friction cone guarantees ||f_t|| <= mu * f_n
    and f_n >= 0 automatically via simple box bounds [0, max_normal_force / 4].
    """
    num_c = int(positions_w.shape[0])
    if num_c == 0:
        return np.zeros((0, 3), dtype=np.float64), float(np.linalg.norm(ext_wrench))

    n_cols = 4 * num_c
    # Add 1 soft-penalty row encouraging total normal force >= min_total_force.
    A = np.zeros((7, n_cols), dtype=np.float64)
    b = np.zeros(7, dtype=np.float64)
    b[:6] = -np.asarray(ext_wrench, dtype=np.float64)
    b[6] = 0.25 * min_total_force

    ray_forces = np.zeros((num_c, 4, 3), dtype=np.float64)
    for i in range(num_c):
        n, t1, t2 = _orthonormal_tangent_basis(normals_w[i])
        r = positions_w[i] - com_w
        rays = (
            n + mu * t1,
            n - mu * t1,
            n + mu * t2,
            n - mu * t2,
        )
        for k, f_ray in enumerate(rays):
            col = 4 * i + k
            ray_forces[i, k] = f_ray
            A[:3, col] = f_ray
            A[3:6, col] = np.cross(r, f_ray)
            A[6, col] = 0.25

    ub = max_normal_force / 2.0
    res = lsq_linear(A, b, bounds=(0.0, ub), lsmr_tol="auto")
    weights = res.x.reshape(num_c, 4)
    forces = np.einsum("ck,ckd->cd", weights, ray_forces)
    residual = float(np.linalg.norm(A[:6] @ res.x - b[:6]))
    return forces, residual
