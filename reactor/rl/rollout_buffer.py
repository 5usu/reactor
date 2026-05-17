from __future__ import annotations

import torch


class RolloutBuffer:
    """On-policy buffer for PPO. Stores a fixed horizon across parallel envs."""

    def __init__(
        self,
        num_envs: int,
        horizon: int,
        obs_dim: int,
        action_dim: int,
        device: torch.device | str = "cpu",
    ):
        self.num_envs = num_envs
        self.horizon = horizon
        self.device = torch.device(device)

        self.obs = torch.zeros(horizon, num_envs, obs_dim, device=self.device)
        self.actions = torch.zeros(horizon, num_envs, action_dim, device=self.device)
        self.log_probs = torch.zeros(horizon, num_envs, device=self.device)
        self.values = torch.zeros(horizon, num_envs, device=self.device)
        self.rewards = torch.zeros(horizon, num_envs, device=self.device)
        self.dones = torch.zeros(horizon, num_envs, device=self.device)

        self.advantages = torch.zeros_like(self.rewards)
        self.returns = torch.zeros_like(self.rewards)

        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def add(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        t = self._step
        self.obs[t].copy_(obs)
        self.actions[t].copy_(action)
        self.log_probs[t].copy_(log_prob)
        self.values[t].copy_(value)
        self.rewards[t].copy_(reward)
        self.dones[t].copy_(done)
        self._step += 1

    def compute_gae(self, last_value: torch.Tensor, gamma: float, lam: float) -> None:
        adv = torch.zeros_like(self.rewards)
        gae = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.horizon)):
            next_value = last_value if t == self.horizon - 1 else self.values[t + 1]
            next_nonterminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * next_nonterminal - self.values[t]
            gae = delta + gamma * lam * next_nonterminal * gae
            adv[t] = gae
        self.advantages = adv
        self.returns = adv + self.values

    def iterate_minibatches(self, batch_size: int):
        flat_obs = self.obs.reshape(-1, self.obs.shape[-1])
        flat_actions = self.actions.reshape(-1, self.actions.shape[-1])
        flat_log_probs = self.log_probs.reshape(-1)
        flat_values = self.values.reshape(-1)
        flat_advantages = self.advantages.reshape(-1)
        flat_returns = self.returns.reshape(-1)

        n = flat_obs.shape[0]
        idx = torch.randperm(n, device=self.device)
        for start in range(0, n, batch_size):
            sel = idx[start : start + batch_size]
            yield {
                "obs": flat_obs[sel],
                "actions": flat_actions[sel],
                "log_probs": flat_log_probs[sel],
                "values": flat_values[sel],
                "advantages": flat_advantages[sel],
                "returns": flat_returns[sel],
            }
