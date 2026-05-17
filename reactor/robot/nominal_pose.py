from __future__ import annotations

import torch

from .correspondence import Correspondence
from .robot_model import RobotModel


def compute_nominal_offsets(
    source_nominal: dict[str, torch.Tensor],
    target_nominal: dict[str, torch.Tensor],
    correspondence: Correspondence,
    global_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Constant per-pair transforms relating source and target bodies in nominal pose.

    Returns a dict pair_index -> 4x4 nominal offset T_nominal such that
        target_body_world = source_body_world * T_nominal
    when both characters stand in the nominal configuration.
    """
    raise NotImplementedError


def compute_robot_nominal_transforms(robot: RobotModel) -> dict[str, torch.Tensor]:
    """Per-body world transforms when the robot is in its nominal joint pose."""
    raise NotImplementedError
