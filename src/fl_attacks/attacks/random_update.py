from __future__ import annotations

import torch
from torch import Tensor

from .base import ModelAttack, validate_positive


class RandomUpdateAttack(ModelAttack):
    """Заменяет обновление случайным вектором заданной нормы."""

    def __init__(self, scale: float) -> None:
        self.scale = validate_positive(scale, "random-update-scale")

    def transform_delta(self, delta: Tensor) -> Tensor:
        if delta.numel() == 0:
            return delta

        random_delta = torch.randn_like(delta)
        random_norm = torch.linalg.vector_norm(random_delta.float())
        honest_norm = torch.linalg.vector_norm(delta.detach().float())

        # Нижняя граница нормы обеспечивает устойчивость нулевых обновлений.
        target_norm = self.scale * honest_norm.clamp_min(1e-12)
        return random_delta * (target_norm / random_norm.clamp_min(1e-12))
