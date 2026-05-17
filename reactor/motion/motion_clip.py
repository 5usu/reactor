from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class MotionClip:
    """A single human motion clip in world frame.

    Shapes:
        positions:    [T, B, 3]
        rotations:    [T, B, 3, 3]
        linear_vels:  [T, B, 3]
        angular_vels: [T, B, 3]
    """

    body_names: list[str]
    positions: torch.Tensor
    rotations: torch.Tensor
    linear_vels: torch.Tensor
    angular_vels: torch.Tensor
    fps: float
    name: str = ""

    @property
    def num_frames(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_bodies(self) -> int:
        return int(self.positions.shape[1])

    @property
    def dt(self) -> float:
        return 1.0 / float(self.fps)

    def slice(self, start: int, length: int) -> "MotionClip":
        end = start + length
        return MotionClip(
            body_names=self.body_names,
            positions=self.positions[start:end],
            rotations=self.rotations[start:end],
            linear_vels=self.linear_vels[start:end],
            angular_vels=self.angular_vels[start:end],
            fps=self.fps,
            name=self.name,
        )

    def to(self, device: torch.device | str) -> "MotionClip":
        return MotionClip(
            body_names=self.body_names,
            positions=self.positions.to(device),
            rotations=self.rotations.to(device),
            linear_vels=self.linear_vels.to(device),
            angular_vels=self.angular_vels.to(device),
            fps=self.fps,
            name=self.name,
        )
