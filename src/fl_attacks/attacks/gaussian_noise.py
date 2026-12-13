from __future__ import annotations

import torch
from torch import Tensor

from .base import ModelAttack, validate_non_negative


class GaussianNoiseAttack(ModelAttack):
    """Добавляет гауссовский шум относительно RMS обновления."""

    def __init__(self, noise_std: float) -> None:
        self.noise_std = validate_non_negative(noise_std, "noise-std")

    def transform_delta(self, delta: Tensor) -> Tensor:
        if self.noise_std == 0.0:
            return delta

        # RMS остаётся на GPU до применения шума.
        rms = delta.detach().float().square().mean().sqrt().clamp_min(1e-12)
        sigma = self.noise_std * rms
        noise = torch.randn_like(delta) * sigma
        return delta + noise
