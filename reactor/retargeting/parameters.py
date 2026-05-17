from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ParamLimits:
    max_pos_offset: float = 0.25
    max_rot_offset_rad: float = 0.75
    max_vertical_offset: float = 0.20
    min_global_scale: float = 0.5
    max_global_scale: float = 1.5


class RetargetingParams(nn.Module):
    """Learnable retargeting parameters `p`.

    All tensors are leaf parameters so they participate in autograd / the outer optimizer.
    """

    def __init__(self, num_pairs: int, num_clips: int, init_scale: float = 1.0):
        super().__init__()
        self.num_pairs = num_pairs
        self.num_clips = num_clips

        self.global_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.pos_offsets = nn.Parameter(torch.zeros(num_pairs, 3))
        self.rot_offsets = nn.Parameter(torch.zeros(num_pairs, 3))
        self.vertical_offsets = nn.Parameter(torch.zeros(num_clips))

    @torch.no_grad()
    def project_(self, limits: ParamLimits) -> None:
        self.global_scale.clamp_(limits.min_global_scale, limits.max_global_scale)

        pos_norm = self.pos_offsets.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        excess = (pos_norm > limits.max_pos_offset).float()
        scale = (1.0 - excess) + excess * (limits.max_pos_offset / pos_norm)
        self.pos_offsets.mul_(scale)

        rot_norm = self.rot_offsets.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        excess = (rot_norm > limits.max_rot_offset_rad).float()
        scale = (1.0 - excess) + excess * (limits.max_rot_offset_rad / rot_norm)
        self.rot_offsets.mul_(scale)

        self.vertical_offsets.clamp_(-limits.max_vertical_offset, limits.max_vertical_offset)

    def tensors(self) -> list[torch.Tensor]:
        return [self.global_scale, self.pos_offsets, self.rot_offsets, self.vertical_offsets]
