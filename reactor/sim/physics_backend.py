from __future__ import annotations

from typing import Protocol

import torch


class PhysicsBackend(Protocol):
    """Minimal interface a physics engine must implement to plug into RetargetingEnv.

    Implement this against Isaac Lab, MuJoCo MJX, Genesis, or PyBullet — whatever
    you choose. The env stays backend-agnostic.
    """

    num_envs: int
    dt: float

    def reset(self, env_ids: torch.Tensor, root_state: torch.Tensor, joint_state: torch.Tensor) -> None: ...

    def step(self, torques: torch.Tensor, aux_root_wrench: torch.Tensor | None = None) -> None: ...

    def get_body_states(self) -> dict[str, torch.Tensor]: ...
    def get_joint_states(self) -> dict[str, torch.Tensor]: ...
    def get_contacts(self) -> torch.Tensor: ...
