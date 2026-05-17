"""Export retargeted reference motions to disk for downstream consumption (e.g. tracking policies)."""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--format", choices=["npz", "pt"], default="npz")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError("Load `RetargetingParams`, apply to source clips, write outputs.")


if __name__ == "__main__":
    main()
