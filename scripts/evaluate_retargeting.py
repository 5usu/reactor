"""Evaluate retargeting quality: tracking errors, foot artifacts, success rate."""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num_eval_clips", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError("Load checkpoint, roll out on eval clips, compute metrics from reactor.evaluation.metrics.")


if __name__ == "__main__":
    main()
