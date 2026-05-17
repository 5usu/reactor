from __future__ import annotations

from dataclasses import dataclass

import torch

from ..utils.rotations import geodesic_rotation_loss
from .mapping import TargetReference


@dataclass
class LossWeights:
    position: float = 1.0
    orientation: float = 0.5
    linear_velocity: float = 0.1
    angular_velocity: float = 0.1


@dataclass
class SimulatedState:
    """Per-target-body state extracted from the physics rollout."""

    positions: torch.Tensor       # [T, K, 3]
    rotations: torch.Tensor       # [T, K, 3, 3]
    linear_vels: torch.Tensor     # [T, K, 3]
    angular_vels: torch.Tensor    # [T, K, 3]


def retargeting_loss(
    reference: TargetReference,
    simulated: SimulatedState,
    weights: LossWeights,
) -> torch.Tensor:
    """Upper-level loss L(p, phi*(p)): squared errors on translation/velocity, geodesic on rotation."""
    pos_loss = ((reference.positions - simulated.positions) ** 2).sum(-1).mean()
    lin_loss = ((reference.linear_vels - simulated.linear_vels) ** 2).sum(-1).mean()
    ang_loss = ((reference.angular_vels - simulated.angular_vels) ** 2).sum(-1).mean()
    rot_loss = geodesic_rotation_loss(reference.rotations, simulated.rotations).mean()

    return (
        weights.position * pos_loss
        + weights.orientation * rot_loss
        + weights.linear_velocity * lin_loss
        + weights.angular_velocity * ang_loss
    )
