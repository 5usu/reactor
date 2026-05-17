"""Convert raw AMASS .npz files into the MotionClip schema used by reactor.MotionDataset."""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Directory of raw AMASS .npz files")
    parser.add_argument("--output", type=Path, required=True, help="Directory for processed clips")
    parser.add_argument("--target_fps", type=float, default=30.0)
    parser.add_argument("--body_model", type=Path, help="Path to SMPL/SMPL-H body model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError("Implement AMASS -> MotionClip conversion (SMPL forward pass + resampling).")


if __name__ == "__main__":
    main()
