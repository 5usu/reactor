from __future__ import annotations

import torch


class PDController:
    """Per-joint PD controller producing torques from position targets."""

    def __init__(self, kp: torch.Tensor, kd: torch.Tensor, torque_limit: torch.Tensor | None = None):
        self.kp = kp
        self.kd = kd
        self.torque_limit = torque_limit

    def compute_torque(
        self, q_target: torch.Tensor, q: torch.Tensor, qd: torch.Tensor
    ) -> torch.Tensor:
        tau = self.kp * (q_target - q) - self.kd * qd
        if self.torque_limit is not None:
            tau = tau.clamp(-self.torque_limit, self.torque_limit)
        return tau
