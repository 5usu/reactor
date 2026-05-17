from __future__ import annotations

import torch

from ..rl.policy import Policy
from ..sim.env import RetargetingEnv


def evaluate_downstream_tracking(
    env: RetargetingEnv,
    policy: Policy,
    references: list,
    num_rollouts_per_clip: int = 5,
) -> dict[str, float]:
    """Train-frozen evaluation: how well does the policy track a held-out reference?

    Returns aggregate metrics: tracking success rate, mean tracking error, etc.
    """
    raise NotImplementedError
