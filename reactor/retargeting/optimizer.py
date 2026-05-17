from __future__ import annotations

import torch

from .parameters import ParamLimits, RetargetingParams


class RetargetingOptimizer:
    """Wraps the outer-level optimizer over `p` with a projection step."""

    def __init__(self, params: RetargetingParams, limits: ParamLimits, lr: float = 1e-3):
        self.params = params
        self.limits = limits
        self.optimizer = torch.optim.Adam(params.parameters(), lr=lr)

    def step(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.params.project_(self.limits)

    def state_dict(self) -> dict:
        return {"optimizer": self.optimizer.state_dict(), "params": self.params.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.params.load_state_dict(state["params"])
