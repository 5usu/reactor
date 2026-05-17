from __future__ import annotations

from dataclasses import dataclass

import torch

from ..motion.motion_clip import MotionClip
from ..robot.correspondence import Correspondence
from ..robot.robot_model import RobotModel
from ..utils.rotations import expmap_to_matrix
from .parameters import RetargetingParams


@dataclass
class TargetReference:
    """Retargeted reference motion expressed in the target robot's body frames."""

    target_body_names: list[str]
    positions: torch.Tensor       # [T, K, 3]
    rotations: torch.Tensor       # [T, K, 3, 3]
    linear_vels: torch.Tensor     # [T, K, 3]
    angular_vels: torch.Tensor    # [T, K, 3]


def retarget_motion(
    source_clip: MotionClip,
    robot: RobotModel,
    correspondence: Correspondence,
    params: RetargetingParams,
    clip_id: int = 0,
    nominal_offsets: dict[int, torch.Tensor] | None = None,
) -> TargetReference:
    """Map a source human clip into a per-target-body reference using parameters `p`.

    Implements:
        target_pos  = scale * src_pos + R_src * pos_offset + nominal_offset + vertical_offset
        target_rot  = R_src @ exp(rot_offset)
        target_vel  = scale * src_vel
        target_omega = src_omega
    """
    T = source_clip.num_frames
    K = correspondence.num_pairs

    device = source_clip.positions.device
    out_pos = torch.zeros(T, K, 3, device=device)
    out_rot = torch.zeros(T, K, 3, 3, device=device)
    out_lin = torch.zeros(T, K, 3, device=device)
    out_ang = torch.zeros(T, K, 3, device=device)
    target_names: list[str] = []

    scale = params.global_scale
    vshift = params.vertical_offsets[clip_id]

    for k, pair in enumerate(correspondence.pairs):
        src_idx = source_clip.body_names.index(pair.source)
        target_names.append(pair.target)

        src_pos = source_clip.positions[:, src_idx]
        src_rot = source_clip.rotations[:, src_idx]
        src_lin = source_clip.linear_vels[:, src_idx]
        src_ang = source_clip.angular_vels[:, src_idx]

        rot_offset = expmap_to_matrix(params.rot_offsets[k])
        pos_offset_world = torch.einsum("tij,j->ti", src_rot, params.pos_offsets[k])

        out_pos[:, k] = scale * src_pos + pos_offset_world
        out_pos[:, k, 2] = out_pos[:, k, 2] + vshift

        if nominal_offsets is not None and k in nominal_offsets:
            T_nominal = nominal_offsets[k]
            R_nominal = T_nominal[:3, :3]
            out_rot[:, k] = src_rot @ R_nominal @ rot_offset
        else:
            out_rot[:, k] = src_rot @ rot_offset

        out_lin[:, k] = scale * src_lin
        out_ang[:, k] = src_ang

    return TargetReference(
        target_body_names=target_names,
        positions=out_pos,
        rotations=out_rot,
        linear_vels=out_lin,
        angular_vels=out_ang,
    )
