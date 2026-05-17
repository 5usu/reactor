from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class BodyPair:
    source: str
    target: str
    weight_pos: float = 1.0
    weight_rot: float = 1.0
    weight_lin_vel: float = 1.0
    weight_ang_vel: float = 1.0


@dataclass
class Correspondence:
    root_source: str
    root_target: str
    pairs: list[BodyPair] = field(default_factory=list)

    @property
    def num_pairs(self) -> int:
        return len(self.pairs)


def load_correspondence(path: str | Path) -> Correspondence:
    with open(path) as f:
        cfg = yaml.safe_load(f)

    root = cfg["root_pair"]
    pairs = [BodyPair(**p) for p in cfg["pairs"]]
    return Correspondence(
        root_source=root["source"],
        root_target=root["target"],
        pairs=pairs,
    )
