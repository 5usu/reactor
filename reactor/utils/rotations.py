from __future__ import annotations

import torch


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions in (w, x, y, z)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_inv(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
    return quat_mul(quat_mul(q, qv), quat_inv(q))[..., 1:]


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return R.reshape(*q.shape[:-1], 3, 3)


def matrix_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Stable conversion of rotation matrices to (w, x, y, z) quaternions."""
    m = R
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    eps = 1e-8
    s = torch.sqrt(torch.clamp(1.0 + t, min=eps)) * 2.0
    w = 0.25 * s
    x = (m[..., 2, 1] - m[..., 1, 2]) / s
    y = (m[..., 0, 2] - m[..., 2, 0]) / s
    z = (m[..., 1, 0] - m[..., 0, 1]) / s
    return torch.stack([w, x, y, z], dim=-1)


def expmap_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula. axis_angle: [..., 3] -> [..., 3, 3]."""
    theta = axis_angle.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    axis = axis_angle / theta
    K = _skew(axis)
    eye = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).expand(*axis_angle.shape[:-1], 3, 3)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    return eye + sin_t * K + (1 - cos_t) * (K @ K)


def _skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )


def matrix_log(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix [..., 3, 3] -> rotation vector [..., 3]."""
    cos_t = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]) - 1.0) * 0.5
    cos_t = cos_t.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_t).unsqueeze(-1)
    skew = (R - R.transpose(-1, -2)) * 0.5
    vec = torch.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], dim=-1)
    sin_t = torch.sin(theta).clamp(min=1e-8)
    return vec * (theta / sin_t)


def geodesic_rotation_loss(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """Squared angle between two rotation matrices."""
    return matrix_log(R_a.transpose(-1, -2) @ R_b).pow(2).sum(-1)


def swing_twist_decomposition(q: torch.Tensor, twist_axis: torch.Tensor):
    """Decompose quaternion q into swing * twist about `twist_axis`."""
    raise NotImplementedError
