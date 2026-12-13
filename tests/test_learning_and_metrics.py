"""Независимые численные эталоны: SGD, потери, метрики по каждому классу."""
from __future__ import annotations

import copy
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fl_attacks.train_utils import evaluate_classification, train_model


class InputIsLogits(nn.Module):
    def forward(self, x):
        return x


class LearningAndMetricTests(unittest.TestCase):
    def test_training_parameters_match_independent_sgd_reference_over_two_epochs(self):
        data = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 0.], [0., -1.]])
        labels = torch.tensor([0, 1, 0, 1, 1])
        loader = DataLoader(TensorDataset(data, labels), batch_size=2, shuffle=False)
        model = nn.Linear(2, 2)
        torch.manual_seed(5)
        nn.init.normal_(model.weight, std=.1)
        nn.init.zeros_(model.bias)
        oracle = copy.deepcopy(model)
        optimizer = torch.optim.SGD(oracle.parameters(), lr=.1, momentum=.7, weight_decay=.01)
        expected_loss = 0.
        expected_correct = 0
        for _ in range(2):
            for x, y in loader:
                optimizer.zero_grad()
                pred = oracle(x)
                loss = F.cross_entropy(pred, y)
                expected_loss += loss.item() * len(y)
                expected_correct += int((pred.argmax(1) == y).sum())
                loss.backward()
                optimizer.step()
        observed_loss, observed_acc = train_model(
            model, loader, 2, .1, .7, .01, torch.device("cpu")
        )
        for key in oracle.state_dict():
            torch.testing.assert_close(model.state_dict()[key], oracle.state_dict()[key], atol=1e-7, rtol=1e-6)
        self.assertAlmostEqual(observed_loss, expected_loss / 10, places=6)
        self.assertAlmostEqual(observed_acc, expected_correct / 10, places=6)

    def test_complete_confusion_matrix_and_metrics_from_hand_computed_sample(self):
        logits = torch.tensor([[9., 0., 0.], [0., 9., 0.], [0., 9., 0.],
                               [0., 0., 9.], [0., 9., 0.]])
        targets = torch.tensor([0, 1, 2, 2, 0])
        metric, cm, details = evaluate_classification(
            InputIsLogits(), DataLoader(TensorDataset(logits, targets), batch_size=2),
            torch.device("cpu"), 3
        )
        np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 1, 0], [0, 1, 1]])
        # TP=(1,1,1), predicted=(1,3,1), support=(2,1,2)
        self.assertAlmostEqual(metric["accuracy"], 3/5)
        self.assertAlmostEqual(metric["precision_macro"], (1 + 1/3 + 1)/3)
        self.assertAlmostEqual(metric["recall_macro"], (1/2 + 1 + 1/2)/3)
        self.assertAlmostEqual(metric["f1_macro"], (2/3 + 1/2 + 2/3)/3)
        self.assertAlmostEqual(metric["precision_weighted"], (2*1 + 1/3 + 2*1)/5)
        self.assertAlmostEqual(metric["recall_weighted"], 3/5)
        self.assertAlmostEqual(metric["f1_weighted"], (2*(2/3) + 1/2 + 2*(2/3))/5)
        self.assertEqual(details["support_per_class"], [2, 1, 2])
        self.assertAlmostEqual(metric["loss"], F.cross_entropy(logits, targets).item(), places=5)

    def test_loss_weighted_by_number_of_examples_with_short_final_batch(self):
        logits = torch.tensor([[3., -3.], [2., -2.], [-2., 2.]])
        targets = torch.tensor([0, 0, 0])
        metrics, _, _ = evaluate_classification(
            InputIsLogits(), DataLoader(TensorDataset(logits, targets), batch_size=2),
            torch.device("cpu"), 2)
        self.assertAlmostEqual(metrics["loss"], F.cross_entropy(logits, targets).item(), places=6)

    def test_absent_classes_have_zero_precision_recall_and_f1_without_nan(self):
        logits = torch.tensor([[5., 0., 0.], [4., 0., 0.]])
        targets = torch.tensor([0, 0])
        metrics, cm, details = evaluate_classification(
            InputIsLogits(), DataLoader(TensorDataset(logits, targets), batch_size=1),
            torch.device("cpu"), 3)
        np.testing.assert_array_equal(cm, [[2, 0, 0], [0, 0, 0], [0, 0, 0]])
        self.assertEqual(details["recall_per_class"], [1., 0., 0.])
        self.assertAlmostEqual(metrics["f1_macro"], 1/3)
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))

    def test_random_multiclass_results_match_direct_counting_oracle(self):
        rng = np.random.default_rng(110)
        for _ in range(25):
            n = 37
            logits = torch.from_numpy(rng.normal(size=(n, 5)).astype(np.float32))
            y = torch.from_numpy(rng.integers(0, 5, size=n).astype(np.int64))
            stats, cm, d = evaluate_classification(
                InputIsLogits(), DataLoader(TensorDataset(logits, y), batch_size=8),
                torch.device("cpu"), 5)
            pred = logits.argmax(1).numpy()
            labels = y.numpy()
            oracle = np.array([[int(np.sum((labels == i) & (pred == j))) for j in range(5)]
                               for i in range(5)])
            np.testing.assert_array_equal(cm, oracle)
            precisions, recalls, f1s = [], [], []
            for k in range(5):
                tp = oracle[k, k]
                p = tp / oracle[:, k].sum() if oracle[:, k].sum() else 0.
                r = tp / oracle[k, :].sum() if oracle[k, :].sum() else 0.
                precisions.append(p)
                recalls.append(r)
                f1s.append(2*p*r/(p+r) if p+r else 0.)
            self.assertAlmostEqual(stats["f1_macro"], np.mean(f1s))
            self.assertAlmostEqual(stats["precision_macro"], np.mean(precisions))
            self.assertAlmostEqual(stats["recall_macro"], np.mean(recalls))
            self.assertAlmostEqual(stats["accuracy"], np.mean(pred == labels))


if __name__ == "__main__":
    unittest.main()
