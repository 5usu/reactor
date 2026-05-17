from __future__ import annotations

import torch

from ..utils.rotations import geodesic_rotation_loss


def body_position_error(ref_pos: torch.Tensor, sim_pos: torch.Tensor) -> torch.Tensor:
    return (ref_pos - sim_pos).norm(dim=-1).mean()


def body_orientation_error(ref_rot: torch.Tensor, sim_rot: torch.Tensor) -> torch.Tensor:
    return geodesic_rotation_loss(ref_rot, sim_rot).sqrt().mean()


def foot_sliding(
    foot_pos: torch.Tensor, contacts: torch.Tensor, dt: float
) -> torch.Tensor:
    """Mean horizontal displacement per frame while a foot is reported in contact."""
    if foot_pos.shape[0] < 2:
        return torch.zeros((), device=foot_pos.device)
    horiz = foot_pos[..., :2]
    delta = (horiz[1:] - horiz[:-1]).norm(dim=-1) / dt
    mask = contacts[1:].float() * contacts[:-1].float()
    return (delta * mask).sum() / mask.sum().clamp(min=1.0)


def foot_floating(
    foot_pos: torch.Tensor, contacts: torch.Tensor, floor_z: float = 0.0
) -> torch.Tensor:
    """Mean vertical gap above the floor while a foot is reported in contact."""
    gap = (foot_pos[..., 2] - floor_z).clamp(min=0.0)
    mask = contacts.float()
    return (gap * mask).sum() / mask.sum().clamp(min=1.0)


def ground_penetration(body_pos: torch.Tensor, floor_z: float = 0.0) -> torch.Tensor:
    return (floor_z - body_pos[..., 2]).clamp(min=0.0).mean()


def self_collision_rate(collision_counts: torch.Tensor) -> torch.Tensor:
    return (collision_counts > 0).float().mean()


def tracking_success_rate(
    pos_error: torch.Tensor, threshold: float = 0.5
) -> torch.Tensor:
    return (pos_error < threshold).float().mean()
