"""Регрессии: проверка коэффициентов атак и обработки буферов state_dict."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from fl_attacks.attacks.base import validate_non_negative, validate_positive
from fl_attacks.attacks.factory import create_attack
from fl_attacks.attacks.service import apply_model_attack


class SmallBufferedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0, 2.0]))
        self.register_buffer("running_mean", torch.tensor([0.5, 1.5]))
        self.register_buffer("num_batches_tracked", torch.tensor(3, dtype=torch.long))


class AttackParameterValidationTests(unittest.TestCase):
    def test_positive_rejects_nan_and_infinity(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                validate_positive(value, "scale")

    def test_non_negative_rejects_nan_and_infinity(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                validate_non_negative(value, "noise-std")

    def test_boundaries_and_valid_values(self) -> None:
        self.assertEqual(validate_positive(2.0, "scale"), 2.0)
        self.assertEqual(validate_non_negative(0.0, "noise-std"), 0.0)
        with self.assertRaises(ValueError):
            validate_positive(0.0, "scale")
        with self.assertRaises(ValueError):
            validate_non_negative(-0.1, "noise-std")
        with self.assertRaises(ValueError):
            validate_positive("not-a-number", "scale")

    def test_all_four_attacks_reject_nonfinite_config(self) -> None:
        configurations = (
            ("sign_flip", "model-attack-scale"),
            ("gaussian_noise", "noise-std"),
            ("scaling", "scaling-factor"),
            ("random_update", "random-update-scale"),
        )
        for attack_name, parameter_name in configurations:
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(attack=attack_name, value=value):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        create_attack(attack_name, {parameter_name: value})


class FloatingBufferBehaviorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = SmallBufferedModel()
        self.global_state = {
            name: tensor.detach().clone()
            for name, tensor in self.model.state_dict().items()
        }
        with torch.no_grad():
            self.model.weight.add_(torch.tensor([0.5, -0.25]))
            self.model.running_mean.add_(torch.tensor([0.25, -0.5]))
            self.model.num_batches_tracked.add_(2)

    def test_scaling_transforms_floating_parameter_and_buffer(self) -> None:
        local_state = {
            name: tensor.detach().clone()
            for name, tensor in self.model.state_dict().items()
        }
        diagnostics = apply_model_attack(
            self.model, self.global_state, "scaling", {"scaling-factor": 2.0}
        )
        after = self.model.state_dict()
        for name in ("weight", "running_mean"):
            with self.subTest(name=name):
                expected = self.global_state[name] + 2.0 * (
                    local_state[name] - self.global_state[name]
                )
                torch.testing.assert_close(after[name], expected)
        # Целочисленные буферы не преобразуются в обновления модели.
        torch.testing.assert_close(
            after["num_batches_tracked"], local_state["num_batches_tracked"]
        )
        self.assertAlmostEqual(diagnostics.update_l2_ratio, 2.0, places=5)
        self.assertAlmostEqual(diagnostics.update_cosine, 1.0, places=5)

    def test_no_attack_preserves_all_buffers(self) -> None:
        before = {
            name: tensor.detach().clone()
            for name, tensor in self.model.state_dict().items()
        }
        apply_model_attack(self.model, self.global_state, "none", {})
        after = self.model.state_dict()
        for name in before:
            with self.subTest(name=name):
                torch.testing.assert_close(after[name], before[name])


if __name__ == "__main__":
    unittest.main()
