from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .policy import Policy
from .rollout_buffer import RolloutBuffer


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.0
    value_coef: float = 1.0
    max_grad_norm: float = 1.0
    epochs: int = 5
    minibatch_size: int = 4096
    normalize_advantage: bool = True


class PPOTrainer:
    """Standard PPO with clipped objective and GAE."""

    def __init__(self, policy: Policy, cfg: PPOConfig):
        self.policy = policy
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate)
        self.metrics: dict[str, float] = {}

    def collect_rollouts(self, env, buffer: RolloutBuffer) -> torch.Tensor:
        """Run the policy in `env` for `buffer.horizon` steps, filling the buffer.

        Returns the bootstrap value for the final observation.
        """
        obs = env.get_observation()
        buffer.reset()

        for _ in range(buffer.horizon):
            with torch.no_grad():
                action, log_prob, value = self.policy.act(obs)
            next_obs, reward, done, _info = env.step(action)
            buffer.add(obs, action, log_prob, value, reward, done.float())
            obs = next_obs

        with torch.no_grad():
            last_value = self.policy.value(obs)
        return last_value

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        cfg = self.cfg
        if cfg.normalize_advantage:
            adv = buffer.advantages
            buffer.advantages = (adv - adv.mean()) / (adv.std().clamp(min=1e-8))

        losses: list[float] = []
        for _ in range(cfg.epochs):
            for batch in buffer.iterate_minibatches(cfg.minibatch_size):
                log_prob, entropy, value = self.policy.evaluate(batch["obs"], batch["actions"])

                ratio = (log_prob - batch["log_probs"]).exp()
                surr1 = ratio * batch["advantages"]
                surr2 = ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * batch["advantages"]
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = (value - batch["returns"]).pow(2).mean()
                entropy_loss = -entropy.mean()

                loss = policy_loss + cfg.value_coef * value_loss + cfg.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                losses.append(float(loss.item()))

        self.metrics = {"ppo/loss": sum(losses) / max(len(losses), 1)}
        return self.metrics

    def train_step(self, env, buffer: RolloutBuffer) -> dict[str, float]:
        last_value = self.collect_rollouts(env, buffer)
        buffer.compute_gae(last_value, self.cfg.gamma, self.cfg.lam)
        return self.update(buffer)
