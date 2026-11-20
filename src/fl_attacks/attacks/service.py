from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .base import AttackDiagnostics, update_l2_norm
from .factory import create_attack


def apply_model_attack(
    model: nn.Module,
    global_state: Mapping[str, torch.Tensor],
    attack: str,
    config: Mapping[str, Any],
) -> AttackDiagnostics:
    """Изменяет клиентское обновление перед передачей серверу."""
    attack_impl = create_attack(attack=attack, config=config)

    local_state = model.state_dict()
    before = update_l2_norm(local_state, global_state)

    if attack_impl is None:
        return AttackDiagnostics(
            update_l2_before=before,
            update_l2_after=before,
            update_cosine=1.0 if before > 1e-12 else 0.0,
            update_cosine_defined=int(before > 1e-12),
        )

    poisoned_state: dict[str, torch.Tensor] = {}
    # Скалярное произведение накапливается без синхронизации GPU в цикле.
    dot: torch.Tensor | None = None

    for name, local_tensor in local_state.items():
        if not torch.is_floating_point(local_tensor):
            poisoned_state[name] = local_tensor
            continue

        global_tensor = global_state[name].to(
            device=local_tensor.device,
            dtype=local_tensor.dtype,
        )
        delta = local_tensor - global_tensor
        attacked_delta = attack_impl.transform_delta(delta)
        poisoned_state[name] = global_tensor + attacked_delta
        actual_delta = poisoned_state[name].detach() - global_tensor
        value = (delta.detach().to(torch.float64) *
                 actual_delta.to(torch.float64)).sum()
        dot = value if dot is None else dot + value

    model.load_state_dict(poisoned_state, strict=True)
    after = update_l2_norm(model.state_dict(), global_state)

    defined = before > 1e-12 and after > 1e-12
    cosine = 0.0
    if defined and dot is not None:
        cosine = float((dot / (before * after)).clamp(-1.0, 1.0).item())

    return AttackDiagnostics(
        update_l2_before=before,
        update_l2_after=after,
        update_cosine=cosine,
        update_cosine_defined=int(defined),
    )
