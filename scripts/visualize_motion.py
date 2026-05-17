"""Quick viewer for source vs retargeted motions (Open3D / rerun / matplotlib)."""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--robot_config", type=Path, default=Path("configs/robot_g1.yaml"))
    parser.add_argument("--params", type=Path, help="Optional checkpoint of RetargetingParams")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError("Hook up your visualizer of choice (rerun-py works well for skeletons).")


if __name__ == "__main__":
    main()
