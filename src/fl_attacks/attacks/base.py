from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
import math

import torch
from torch import Tensor

StateDict = Mapping[str, Tensor]


@dataclass(frozen=True)
class AttackDiagnostics:
    """Норма и направление клиентского обновления до и после атаки."""

    update_l2_before: float
    update_l2_after: float
    # Для нулевого обновления косинус не определён.
    update_cosine: float = 0.0
    update_cosine_defined: int = 0

    @property
    def update_l2_ratio(self) -> float:
        """Отношение норм обновления после и до атаки."""
        if self.update_l2_before <= 1e-12:
            if self.update_l2_after <= 1e-12:
                return 0.0
            return self.update_l2_after / 1e-12
        return self.update_l2_after / self.update_l2_before


class ModelAttack(ABC):
    """Интерфейс преобразования обновлений модели."""

    @abstractmethod
    def transform_delta(self, delta: Tensor) -> Tensor:
        """Преобразует разность локальных и глобальных параметров."""


def validate_positive(value: float, name: str) -> float:
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    if normalized <= 0.0:
        raise ValueError(f"{name} must be greater than zero")
    return normalized


def validate_non_negative(value: float, name: str) -> float:
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    if normalized < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return normalized


def relative_rms(delta: Tensor, minimum: float = 1e-12) -> float:
    if delta.numel() == 0:
        return minimum

    rms = torch.sqrt(torch.mean(delta.detach().float().pow(2))).item()
    return max(float(rms), minimum)


def update_l2_norm(
    state: StateDict,
    global_state: StateDict,
) -> float:
    """L2-норма обновления по всем вещественным параметрам модели."""
    squared_norm: Tensor | None = None
    for name, tensor in state.items():
        if not torch.is_floating_point(tensor):
            continue
        reference = global_state[name].to(device=tensor.device, dtype=tensor.dtype)
        delta = (tensor.detach() - reference).to(torch.float64)
        value = torch.sum(delta * delta)
        squared_norm = value if squared_norm is None else squared_norm + value
    return float(torch.sqrt(squared_norm).item()) if squared_norm is not None else 0.0
