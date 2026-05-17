from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class RobotModel:
    """Kinematic + descriptive metadata for the target robot.

    Pose, FK, and joint limits live here. Backed by a URDF/MJCF parser of your choice
    (e.g. yourdfpy, urdfpy, mujoco, pinocchio).
    """

    urdf_path: Path
    body_names: list[str] = field(default_factory=list)
    joint_names: list[str] = field(default_factory=list)
    joint_lower: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    joint_upper: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    nominal_joint_pos: torch.Tensor = field(default_factory=lambda: torch.empty(0))

    @classmethod
    def from_urdf(cls, urdf_path: str | Path) -> "RobotModel":
        raise NotImplementedError("Wire up the URDF parser of your choice.")

    def body_index(self, name: str) -> int:
        return self.body_names.index(name)

    def joint_index(self, name: str) -> int:
        return self.joint_names.index(name)

    def forward_kinematics(self, joint_pos: torch.Tensor, root_transform: torch.Tensor) -> dict:
        """joint_pos: [..., n_joints], root_transform: [..., 4, 4] -> per-body transforms."""
        raise NotImplementedError

    def nominal_body_transforms(self) -> torch.Tensor:
        """Per-body 4x4 transforms in the nominal pose, root at origin."""
        raise NotImplementedError
