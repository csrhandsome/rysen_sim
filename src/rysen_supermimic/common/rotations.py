"""Shared SO(3), quaternion (wxyz), and 6D rotation helpers for PyTorch and NumPy."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Matrix multiply avoiding Triton bmm JIT bugs on small batch dims."""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(dim=-2)


def mv(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Matrix-vector multiply."""
    return (a * b.unsqueeze(-2)).sum(dim=-1)


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(eps)


def quat_unique(q: torch.Tensor) -> torch.Tensor:
    return torch.where(q[..., :1] < 0, -q, q)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_xyz = q[..., 1:]
    t = 2.0 * torch.cross(q_xyz, v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q_xyz, t, dim=-1)


def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_conj(q), v)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_normalize(q).unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    row1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    row2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def mat_to_rot6d(mat: torch.Tensor) -> torch.Tensor:
    """First two columns of rotation matrix -> 6D continuous representation."""
    return torch.cat((mat[..., :, 0], mat[..., :, 1]), dim=-1)


def rot6d_to_mat(rot6d: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt orthonormalization of 6D columns -> [..., 3, 3]."""
    c1 = F.normalize(rot6d[..., :3], dim=-1, eps=1e-6)
    c2_raw = rot6d[..., 3:6]
    c2 = F.normalize(c2_raw - (c1 * c2_raw).sum(dim=-1, keepdim=True) * c1, dim=-1, eps=1e-6)
    c3 = torch.cross(c1, c2, dim=-1)
    return torch.stack((c1, c2, c3), dim=-1)


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    axis = F.normalize(axis, dim=-1, eps=1e-8)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack(
        (
            torch.stack((zero, -z, y), dim=-1),
            torch.stack((z, zero, -x), dim=-1),
            torch.stack((-y, x, zero), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=axis.device, dtype=axis.dtype).expand(*axis.shape[:-1], 3, 3)
    s = torch.sin(angle)[..., None, None]
    c = torch.cos(angle)[..., None, None]
    return eye + s * K + (1.0 - c) * mm(K, K)


def so3_exp(v: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    small = angle < 1e-4
    safe_angle = torch.where(small, torch.ones_like(angle), angle)
    s = torch.where(small, 1.0 - angle * angle / 6.0, torch.sin(safe_angle) / safe_angle)
    c = torch.where(small, 0.5 - angle * angle / 24.0, (1.0 - torch.cos(safe_angle)) / (safe_angle * safe_angle))
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack(
        (
            torch.stack((zero, -z, y), dim=-1),
            torch.stack((z, zero, -x), dim=-1),
            torch.stack((-y, x, zero), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand(*v.shape[:-1], 3, 3)
    return eye + s[..., None] * K + c[..., None] * mm(K, K)


def so3_log(mat: torch.Tensor) -> torch.Tensor:
    trace = mat.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    vee = (
        torch.stack(
            (
                mat[..., 2, 1] - mat[..., 1, 2],
                mat[..., 0, 2] - mat[..., 2, 0],
                mat[..., 1, 0] - mat[..., 0, 1],
            ),
            dim=-1,
        )
        * 0.5
    )
    sine = torch.linalg.vector_norm(vee, dim=-1)
    angle = torch.atan2(sine, cosine)
    scale = torch.where(sine < 1e-4, 1.0 + angle * angle / 6.0, angle / sine.clamp_min(1e-8))
    return vee * scale.unsqueeze(-1)


def angle_error_mat(r: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    rel = mm(r, goal.transpose(-1, -2))
    vee = (
        torch.stack(
            (
                rel[..., 2, 1] - rel[..., 1, 2],
                rel[..., 0, 2] - rel[..., 2, 0],
                rel[..., 1, 0] - rel[..., 0, 1],
            ),
            dim=-1,
        )
        * 0.5
    )
    sine = torch.linalg.vector_norm(vee, dim=-1)
    cosine = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.atan2(sine, cosine)


def random_quat_uniform(n: int, device: torch.device | str) -> torch.Tensor:
    """Shoemake uniform random quaternion on SO(3) in (w, x, y, z) format."""
    u = torch.rand((n, 3), device=device)
    u1, u2, u3 = u[:, 0], u[:, 1], u[:, 2]
    r1 = torch.sqrt((1.0 - u1).clamp_min(0.0))
    r2 = torch.sqrt(u1.clamp_min(0.0))
    t1 = 2.0 * torch.pi * u2
    t2 = 2.0 * torch.pi * u3
    # w, x, y, z
    q = torch.stack((r2 * torch.cos(t2), r1 * torch.sin(t1), r1 * torch.cos(t1), r2 * torch.sin(t2)), dim=-1)
    return quat_unique(q)
