from __future__ import annotations

import torch

from .motion_clip import MotionClip


def estimate_ground_height(clip: MotionClip, foot_indices: list[int]) -> float:
    """Estimate the ground plane height from foot vertical minima across a clip."""
    foot_z = clip.positions[:, foot_indices, 2]
    return float(foot_z.min().item())


def compute_nominal_vertical_offset(
    clip: MotionClip, foot_indices: list[int], target_floor_z: float = 0.0
) -> float:
    """Vertical offset to apply so that the lowest foot rests at `target_floor_z`."""
    ground = estimate_ground_height(clip, foot_indices)
    return target_floor_z - ground


def detect_foot_contacts(
    clip: MotionClip,
    foot_indices: list[int],
    height_threshold: float = 0.05,
    velocity_threshold: float = 0.1,
) -> torch.Tensor:
    """Boolean contact labels [T, len(foot_indices)] using height + velocity heuristics."""
    foot_pos = clip.positions[:, foot_indices, :]
    foot_vel = clip.linear_vels[:, foot_indices, :]
    low = foot_pos[..., 2] < height_threshold
    slow = foot_vel.norm(dim=-1) < velocity_threshold
    return low & slow
