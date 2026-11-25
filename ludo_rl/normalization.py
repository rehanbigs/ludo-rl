"""Running mean / variance observation normaliser (parallel Welford update)."""

from __future__ import annotations

import torch


class RunningMeanStd:
    def __init__(self, shape: int, device="cpu"):
        self.mean = torch.zeros(shape, device=device)
        self.var = torch.ones(shape, device=device)
        self.count = 1e-4

    def update(self, x: torch.Tensor) -> None:
        n = x.shape[0]
        batch_mean = x.mean(0)
        # A single sample has no spread; torch.var would return NaN.
        batch_var = x.var(0, unbiased=False) if n > 1 else torch.zeros_like(self.mean)
        delta = batch_mean - self.mean
        total = self.count + n
        m2 = self.var * self.count + batch_var * n + delta.pow(2) * self.count * n / total
        self.mean = self.mean + delta * n / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x: torch.Tensor, update: bool = True) -> torch.Tensor:
        if update:
            self.update(x)
        return (x - self.mean) / (self.var.sqrt() + 1e-8)

    def to(self, device) -> "RunningMeanStd":
        self.mean = self.mean.to(device)
        self.var = self.var.to(device)
        return self

    def state_dict(self) -> dict:
        return {"mean": self.mean.cpu(), "var": self.var.cpu(), "count": float(self.count)}

    def load_state_dict(self, d: dict) -> None:
        device = self.mean.device
        self.mean = d["mean"].to(device).float()
        self.var = d["var"].to(device).float()
        self.count = float(d["count"])
