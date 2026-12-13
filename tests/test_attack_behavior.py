"""Атаки проверяются численно относительно исходного глобального обновления."""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch
from torch import nn

from fl_attacks.attacks import apply_model_attack, attack_is_active, malicious_client_ids


class TwoTensorModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Parameter(torch.tensor([4., 0.]))
        self.second = nn.Parameter(torch.tensor([-1.]))
        self.register_buffer("step", torch.tensor(7, dtype=torch.long))


class PoisoningBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.model = TwoTensorModel()
        self.global_weights = {
            "first": torch.tensor([1., 2.]),
            "second": torch.tensor([2.]),
            "step": torch.tensor(7, dtype=torch.long),
        }
        self.config = {
            "model-attack-scale": 2., "scaling-factor": 5.,
            "noise-std": 2., "random-update-scale": 1.5,
        }

    def deltas(self):
        return torch.cat([
            (self.model.state_dict()[key] - self.global_weights[key]).flatten()
            for key in ("first", "second")
        ])

    def test_sign_flip_reverses_each_coordinate_and_norm(self):
        honest = self.deltas().clone()
        diagnostics = apply_model_attack(self.model, self.global_weights, "sign_flip", self.config)
        torch.testing.assert_close(self.deltas(), -2 * honest, atol=1e-6, rtol=0)
        self.assertAlmostEqual(diagnostics.update_l2_before, honest.norm().item(), places=6)
        self.assertAlmostEqual(diagnostics.update_l2_ratio, 2., places=6)
        self.assertAlmostEqual(diagnostics.update_cosine, -1., places=6)
        self.assertEqual(diagnostics.update_cosine_defined, 1)
        self.assertEqual(self.model.step.item(), 7)

    def test_scaling_only_changes_magnitude(self):
        honest = self.deltas().clone()
        diagnostics = apply_model_attack(self.model, self.global_weights, "scaling", self.config)
        torch.testing.assert_close(self.deltas(), 5 * honest, atol=1e-6, rtol=0)
        self.assertAlmostEqual(diagnostics.update_l2_ratio, 5., places=6)
        self.assertAlmostEqual(diagnostics.update_cosine, 1., places=6)

    def test_random_update_preserves_requested_per_tensor_norm_not_direction(self):
        honest = self.deltas().clone()
        torch.manual_seed(71)
        diagnostics = apply_model_attack(self.model, self.global_weights, "random_update", self.config)
        attacked = self.deltas()
        self.assertAlmostEqual(attacked[:2].norm().item(), 1.5 * honest[:2].norm().item(), places=5)
        self.assertAlmostEqual(attacked[2:].norm().item(), 1.5 * honest[2:].norm().item(), places=5)
        self.assertAlmostEqual(diagnostics.update_l2_ratio, 1.5, places=5)
        self.assertTrue(math.isfinite(diagnostics.update_cosine))

    def test_gaussian_noise_is_reproducible_and_zero_noise_is_identity(self):
        honest = self.deltas().clone()
        torch.manual_seed(73)
        apply_model_attack(self.model, self.global_weights, "gaussian_noise", self.config)
        noisy = self.deltas().clone()
        self.assertGreater((noisy - honest).norm().item(), 0.01)
        second = TwoTensorModel()
        torch.manual_seed(73)
        apply_model_attack(second, self.global_weights, "gaussian_noise", self.config)
        torch.testing.assert_close(second.first, self.model.first, atol=0, rtol=0)
        torch.testing.assert_close(second.second, self.model.second, atol=0, rtol=0)
        clean = TwoTensorModel()
        apply_model_attack(clean, self.global_weights, "gaussian_noise", self.config | {"noise-std": 0.})
        torch.testing.assert_close(clean.first, torch.tensor([4., 0.]))

    def test_zero_update_is_not_assigned_fake_cosine(self):
        self.model.load_state_dict(self.global_weights)
        for attack in ("none", "sign_flip", "scaling"):
            with self.subTest(attack=attack):
                diagnostic = apply_model_attack(self.model, self.global_weights, attack, self.config)
                self.assertEqual(diagnostic.update_cosine_defined, 0)
                self.assertEqual(diagnostic.update_l2_before, 0)
                self.assertEqual(diagnostic.update_l2_after, 0)

    def test_attack_window_and_nested_malicious_selection(self):
        sets = [malicious_client_ids(20, n / 20, seed=42) for n in (1, 2, 4, 6, 8)]
        for n, selected in zip((1, 2, 4, 6, 8), sets):
            self.assertEqual(len(selected), n)
        for previous, following in zip(sets, sets[1:]):
            self.assertTrue(previous.issubset(following))
        chosen = next(iter(sets[0]))
        clean_client = next(n for n in range(20) if n not in sets[0])
        for rnd, expected in ((20, False), (21, True), (100, True)):
            self.assertEqual(attack_is_active(chosen, rnd, 20, .05, 21, -1, 42), expected)
            self.assertFalse(attack_is_active(clean_client, rnd, 20, .05, 21, -1, 42))


if __name__ == "__main__":
    unittest.main()
