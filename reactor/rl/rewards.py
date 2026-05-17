from __future__ import annotations

from dataclasses import dataclass

import torch

from ..retargeting.losses import SimulatedState
from ..retargeting.mapping import TargetReference
from ..utils.rotations import geodesic_rotation_loss


@dataclass
class RewardConfig:
    w_pos: float = 1.0
    w_rot: float = 0.5
    w_vel: float = 0.1
    w_alive: float = 0.1
    w_torque: float = 1e-3
    w_action_smooth: float = 1e-2
    w_root_force: float = 1e-2

    pos_scale: float = 10.0
    rot_scale: float = 5.0
    vel_scale: float = 1.0


def compute_reward(
    sim: SimulatedState,
    reference: TargetReference,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    torques: torch.Tensor,
    aux_root_wrench: torch.Tensor,
    alive: torch.Tensor,
    cfg: RewardConfig,
) -> dict[str, torch.Tensor]:
    """Per-step tracking reward + smoothness/effort penalties. Returns components for logging."""
    pos_err = ((sim.positions - reference.positions) ** 2).sum(-1).mean(-1)
    rot_err = geodesic_rotation_loss(sim.rotations, reference.rotations).mean(-1)
    vel_err = ((sim.linear_vels - reference.linear_vels) ** 2).sum(-1).mean(-1)

    r_pos = torch.exp(-cfg.pos_scale * pos_err)
    r_rot = torch.exp(-cfg.rot_scale * rot_err)
    r_vel = torch.exp(-cfg.vel_scale * vel_err)
    r_alive = alive.float()

    p_torque = (torques ** 2).sum(-1)
    p_smooth = ((action - prev_action) ** 2).sum(-1)
    p_root = (aux_root_wrench ** 2).sum(-1)

    total = (
        cfg.w_pos * r_pos
        + cfg.w_rot * r_rot
        + cfg.w_vel * r_vel
        + cfg.w_alive * r_alive
        - cfg.w_torque * p_torque
        - cfg.w_action_smooth * p_smooth
        - cfg.w_root_force * p_root
    )

    return {
        "reward": total,
        "r_pos": r_pos,
        "r_rot": r_rot,
        "r_vel": r_vel,
        "p_torque": p_torque,
        "p_smooth": p_smooth,
        "p_root": p_root,
    }
