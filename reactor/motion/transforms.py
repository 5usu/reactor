from __future__ import annotations

import torch


def finite_difference_linear_velocity(positions: torch.Tensor, dt: float) -> torch.Tensor:
    """positions: [T, B, 3] -> linear velocities [T, B, 3] via central differences."""
    vel = torch.zeros_like(positions)
    vel[1:-1] = (positions[2:] - positions[:-2]) / (2.0 * dt)
    vel[0] = (positions[1] - positions[0]) / dt
    vel[-1] = (positions[-1] - positions[-2]) / dt
    return vel


def finite_difference_angular_velocity(rotations: torch.Tensor, dt: float) -> torch.Tensor:
    """Rotation matrices [T, B, 3, 3] -> angular velocities [T, B, 3] in world frame."""
    raise NotImplementedError


def resample_clip_to_fps(clip, target_fps: float):
    """Resample a MotionClip to a new framerate via linear / slerp interpolation."""
    raise NotImplementedError
