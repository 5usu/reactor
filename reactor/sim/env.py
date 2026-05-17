from __future__ import annotations

from dataclasses import dataclass

import torch

from ..retargeting.losses import SimulatedState
from ..retargeting.mapping import TargetReference
from ..robot.robot_model import RobotModel
from .pd_controller import PDController
from .physics_backend import PhysicsBackend


@dataclass
class EnvConfig:
    num_envs: int = 4096
    horizon: int = 24
    control_dt: float = 1.0 / 50.0
    episode_length: int = 300
    termination_height: float = 0.3
    use_aux_root_wrench: bool = True


class RetargetingEnv:
    """Wraps a physics backend with reference-conditioned obs, actions, and termination.

    The env keeps a current reference clip per parallel env, advances a phase index each
    step, and exposes per-target-body simulated state for the outer loss.
    """

    def __init__(
        self,
        backend: PhysicsBackend,
        robot: RobotModel,
        pd: PDController,
        cfg: EnvConfig,
    ):
        self.backend = backend
        self.robot = robot
        self.pd = pd
        self.cfg = cfg
        self.device = torch.device("cpu")

        self.obs_dim: int = 0
        self.action_dim: int = len(robot.joint_names) + (6 if cfg.use_aux_root_wrench else 0)

        self.current_reference: TargetReference | None = None
        self._phase: torch.Tensor | None = None
        self._prev_action: torch.Tensor | None = None

    def set_reference(self, reference: TargetReference) -> None:
        self.current_reference = reference
        self._phase = torch.zeros(self.cfg.num_envs, dtype=torch.long, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def get_observation(self) -> torch.Tensor:
        raise NotImplementedError

    def step(self, action: torch.Tensor):
        """action: [N, action_dim] -> next_obs, reward, done, info"""
        raise NotImplementedError

    def get_simulated_state(self) -> SimulatedState:
        """Extract per-target-body state for the upper-level loss."""
        raise NotImplementedError

    def rollout(self, policy, reference: TargetReference, length: int | None = None) -> SimulatedState:
        """Roll out a policy for evaluation and return the trajectory of simulated states."""
        raise NotImplementedError
