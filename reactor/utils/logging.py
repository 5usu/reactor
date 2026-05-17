from __future__ import annotations

from pathlib import Path
from typing import Any


class MetricLogger:
    """Thin wrapper that forwards metrics to TensorBoard, wandb, or stdout."""

    def __init__(self, log_dir: str | Path | None = None, backend: str = "stdout"):
        self.backend = backend
        self.log_dir = Path(log_dir) if log_dir else None
        self._writer: Any = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.backend == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(log_dir=str(self.log_dir))
        elif self.backend == "wandb":
            import wandb

            wandb.init(dir=str(self.log_dir) if self.log_dir else None)
            self._writer = wandb
        elif self.backend == "stdout":
            self._writer = None
        else:
            raise ValueError(f"Unknown logging backend: {self.backend}")

    def log(self, metrics: dict[str, float], step: int) -> None:
        if self.backend == "tensorboard":
            for k, v in metrics.items():
                self._writer.add_scalar(k, v, step)
        elif self.backend == "wandb":
            self._writer.log(metrics, step=step)
        else:
            msg = " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"[step {step}] {msg}")

    def close(self) -> None:
        if self.backend == "tensorboard" and self._writer is not None:
            self._writer.close()
