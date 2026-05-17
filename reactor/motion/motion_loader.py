from __future__ import annotations

from pathlib import Path

import torch

from .motion_clip import MotionClip


class MotionDataset:
    """Collection of human motion clips with random sampling."""

    def __init__(self, path: str | Path, device: torch.device | str = "cpu"):
        self.path = Path(path)
        self.device = torch.device(device)
        self.clips: list[MotionClip] = []
        self._load()

    def _load(self) -> None:
        raise NotImplementedError("Implement loader for your motion format (AMASS, BVH, NPZ, ...).")

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> MotionClip:
        return self.clips[index]

    def sample(self, batch_size: int, clip_length: int) -> list[MotionClip]:
        """Sample `batch_size` random windows of length `clip_length`."""
        out: list[MotionClip] = []
        for _ in range(batch_size):
            clip_id = int(torch.randint(0, len(self.clips), (1,)).item())
            clip = self.clips[clip_id]
            max_start = max(clip.num_frames - clip_length, 0)
            start = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start > 0 else 0
            out.append(clip.slice(start, clip_length))
        return out

    def sample_with_weights(
        self, batch_size: int, clip_length: int, weights: torch.Tensor
    ) -> tuple[list[MotionClip], torch.Tensor]:
        """Weighted sampling for the adaptive motion sampler."""
        clip_ids = torch.multinomial(weights, batch_size, replacement=True)
        clips = []
        for cid in clip_ids.tolist():
            clip = self.clips[cid]
            max_start = max(clip.num_frames - clip_length, 0)
            start = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start > 0 else 0
            clips.append(clip.slice(start, clip_length))
        return clips, clip_ids
