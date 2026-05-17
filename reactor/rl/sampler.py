from __future__ import annotations

import torch


class AdaptiveMotionSampler:
    """Reweights clip sampling toward motions the policy currently fails on."""

    def __init__(self, num_clips: int, alpha: float = 1.0, min_weight: float = 0.1):
        self.weights = torch.ones(num_clips)
        self.alpha = alpha
        self.min_weight = min_weight

    def sample(self, batch_size: int) -> torch.Tensor:
        return torch.multinomial(self.weights, batch_size, replacement=True)

    def update(self, clip_ids: torch.Tensor, failures: torch.Tensor) -> None:
        """failures: float per-sample signal in [0, 1] (e.g. 1 - tracking_success)."""
        for cid, f in zip(clip_ids.tolist(), failures.tolist()):
            self.weights[cid] = (1 - self.alpha) * self.weights[cid] + self.alpha * (
                self.min_weight + f
            )
        self.weights.clamp_(min=self.min_weight)
        self.weights /= self.weights.mean()
