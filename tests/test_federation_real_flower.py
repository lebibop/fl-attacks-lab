"""Настоящие сообщения и стратегии Flower: НЕ имитация агрегатора.

Для этих тестов необходимы зависимости основного проекта (uv sync).
Они выполняют локальный проход SGD и реальную агрегацию в памяти;
ни SuperLink, ни сеть, ни CIFAR не нужны.
"""
from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

FLOWER_AVAILABLE = importlib.util.find_spec("flwr") is not None


@unittest.skipUnless(FLOWER_AVAILABLE, "Нужны реальные зависимости проекта: uv sync")
class FlowerComputationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FLOWER_AVAILABLE:
            return
        from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
        from fl_attacks import client_app, server_app
        cls.ArrayRecord = ArrayRecord
        cls.ConfigRecord = ConfigRecord
        cls.Message = Message
        cls.MetricRecord = MetricRecord
        cls.RecordDict = RecordDict
        cls.client = client_app
        cls.server = server_app

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def reply(self, cid, value, samples=1, malicious=0, *, stage="train"):
        # Сообщение настоящего Flower, которое мог бы отправить ClientApp.
        request = self.Message(
            content=self.RecordDict({"config": self.ConfigRecord({"server-round": 21})}),
            dst_node_id=cid + 1, message_type=stage,
        )
        metrics = self.MetricRecord({
            "client_id": cid, "num-examples": samples,
            **({"malicious": malicious, "train_accuracy": .75}
               if stage == "train" else {"eval_accuracy": .75}),
        })
        records = {"metrics": metrics}
        if stage == "train":
            records["arrays"] = self.ArrayRecord({"weight": torch.tensor([float(value)])})
        return self.Message(content=self.RecordDict(records), reply_to=request)

    def test_real_fedavg_weighted_average_and_audit_do_not_change_weights(self):
        plain = self.server.FedAvg(weighted_by_key="num-examples")
        audited = self.server.AuditedFedAvg(weighted_by_key="num-examples")
        audited.enable_audit(self.root)
        received = [self.reply(0, 0., 1, 0), self.reply(1, 4., 3, 1)]
        result, _ = audited.aggregate_train(21, iter(received))
        baseline, _ = plain.aggregate_train(21, iter(received))
        self.assertIsNotNone(result)
        torch.testing.assert_close(result.to_torch_state_dict()["weight"],
                                   torch.tensor([3.]), atol=1e-6, rtol=0)
        torch.testing.assert_close(result.to_torch_state_dict()["weight"],
                                   baseline.to_torch_state_dict()["weight"])
        stats = audited._audit_round_stats[21]
        self.assertEqual(stats["train_clients_completed"], 2)
        self.assertEqual(stats["malicious_clients_completed"], 1)
        self.assertAlmostEqual(stats["malicious_sample_share"], .75)
        with (self.root / "client_metrics.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([r["client_id"] for r in rows], ["0", "1"])
        self.assertEqual(rows[1]["malicious"], "1")

    def test_robust_aggregators_compute_expected_coordinates_with_outlier(self):
        # Один клиент с экстремальным значением не должен доминировать
        # по координате при медиане и отбрасывании 20% крайних значений.
        for name, kwargs in (("AuditedFedMedian", {}),
                             ("AuditedFedTrimmedAvg", {"beta": .2})):
            with self.subTest(strategy=name):
                strategy = getattr(self.server, name)(weighted_by_key="num-examples", **kwargs)
                strategy.enable_audit(self.root)
                messages = [self.reply(i, value) for i, value in
                            enumerate([0, 1, 2, 3, 100])]
                result, _ = strategy.aggregate_train(21, messages)
                self.assertIsNotNone(result)
                actual = result.to_torch_state_dict()["weight"].item()
                self.assertAlmostEqual(actual, 2., places=5)

    def test_20_clients_four_extreme_poisoned_updates_separate_robust_from_fedavg(self):
        # Четыре из двадцати узлов подменяют обновление значением 100.
        # Исходный средний вес FedAvg = (16*1 + 4*100)/20 = 20.8.
        # Median и trimmed-beta=.2 должны сохранить честное значение 1.
        # Каждый агрегатор получает НОВЫЕ объекты Message/ArrayRecord.
        # Flower-агрегаторы могут извлекать и изменять вложенные записи;
        # повторная передача одного списка между разными стратегиями
        # проверяет повторное использование сообщений, а не агрегацию.
        for name, kwargs, expected in (
            ("AuditedFedAvg", {}, 20.8),
            ("AuditedFedMedian", {}, 1.),
            ("AuditedFedTrimmedAvg", {"beta": .2}, 1.),
        ):
            with self.subTest(strategy=name):
                strategy = getattr(self.server, name)(weighted_by_key="num-examples", **kwargs)
                strategy.enable_audit(self.root)
                messages = [
                    self.reply(cid, 100. if cid >= 16 else 1.,
                               samples=50, malicious=int(cid >= 16))
                    for cid in range(20)
                ]
                result, _ = strategy.aggregate_train(21, messages)
                self.assertIsNotNone(result)
                self.assertAlmostEqual(result.to_torch_state_dict()["weight"].item(),
                                       expected, places=4)
                stats = strategy._audit_round_stats[21]
                self.assertEqual(stats["train_clients_completed"], 20)
                self.assertEqual(stats["malicious_clients_completed"], 4)
                self.assertAlmostEqual(stats["malicious_sample_share"], .2)

    def test_local_validation_evaluates_received_global_model_without_training(self):
        from fl_attacks.data import DatasetMetadata
        class TinyClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(2, 2)
            def forward(self, x):
                return self.fc(x)
        with torch.no_grad():
            reference = TinyClassifier()
            reference.fc.weight.copy_(torch.tensor([[2., 0.], [0., 2.]]))
            reference.fc.bias.zero_()
        initial = {k: v.detach().clone() for k, v in reference.state_dict().items()}
        x = torch.tensor([[2., 0.], [0., 2.], [0., 2.], [2., 0.]])
        y = torch.tensor([0, 1, 0, 0])
        dataset = TensorDataset(x, y)
        request = self.Message(
            content=self.RecordDict({"arrays": self.ArrayRecord(initial)}),
            dst_node_id=3, message_type="evaluate")
        context = SimpleNamespace(
            run_config={"dataset": "cifar10", "seed": 42, "batch-size": 3,
                        "data-root": "data", "partition": "iid",
                        "dirichlet-alpha": 1., "val-fraction": .1},
            node_config={"partition-id": 2, "num-partitions": 20},
        )
        with patch.object(self.client, "_load_local_datasets", return_value=(dataset, dataset)), \
             patch.object(self.client, "dataset_metadata", return_value=DatasetMetadata(2, 2, ("a", "b"))), \
             patch.object(self.client, "create_model", side_effect=lambda **_: TinyClassifier()), \
             patch.object(self.client, "_device", return_value=torch.device("cpu")):
            result = self.client._evaluate_impl(request, context)
        from torch.nn import functional as F
        expected = F.cross_entropy(reference(x), y).item()
        self.assertAlmostEqual(result.content["metrics"]["eval_loss"], expected, places=6)
        self.assertAlmostEqual(result.content["metrics"]["eval_accuracy"], .75, places=6)
        self.assertEqual(result.content["metrics"]["num-examples"], 4)
        self.assertNotIn("arrays", result.content)  # Валидация не отправляет параметры.
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(value, initial[key])

    def test_client_trains_then_poisoning_modifies_only_sent_weights(self):
        from fl_attacks.attacks import malicious_client_ids
        from fl_attacks.data import DatasetMetadata

        class TinyNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))

            def forward(self, x):
                return self.net(x)

        images = torch.tensor([
            [[[1., 0.], [0., 0.]]], [[[0., 1.], [0., 0.]]],
            [[[0., 0.], [1., 0.]]], [[[0., 0.], [0., 1.]]],
            [[[1., 1.], [0., 0.]]], [[[0., 0.], [1., 1.]]],
        ])
        data = TensorDataset(images, torch.tensor([0, 1, 0, 1, 0, 1]))
        torch.manual_seed(8)
        initial = {key: tensor.detach().clone() for key, tensor in TinyNet().state_dict().items()}
        bad = next(iter(malicious_client_ids(20, .05, 42)))
        cfg = {
            "dataset": "cifar10", "attack": "sign_flip", "seed": 42,
            "num-clients": 20, "malicious-fraction": .05,
            "attack-start-round": 21, "attack-end-round": -1,
            "model-attack-scale": 2., "data-root": "data", "partition": "iid",
            "dirichlet-alpha": 1., "val-fraction": .1,
            "batch-size": 3, "local-epochs": 2,
            "learning-rate": .1, "momentum": .0, "weight-decay": .0,
        }

        def train_once(round_id, cid, attack_name):
            message = self.Message(content=self.RecordDict({
                "config": self.ConfigRecord({"server-round": round_id}),
                "arrays": self.ArrayRecord(initial),
            }), dst_node_id=cid + 1, message_type="train")
            context = SimpleNamespace(
                run_config=cfg | {"attack": attack_name},
                node_config={"partition-id": cid, "num-partitions": 20},
            )
            # Меняем только внешний источник данных/размер модели: обучение,
            # случайные seed, создание Flower-ответа и само отравление НАСТОЯЩИЕ.
            with patch.object(self.client, "_load_local_datasets", return_value=(data, data)), \
                 patch.object(self.client, "dataset_metadata", return_value=DatasetMetadata(1, 2, ("0", "1"))), \
                 patch.object(self.client, "create_model", side_effect=lambda **_: TinyNet()), \
                 patch.object(self.client, "_device", return_value=torch.device("cpu")):
                return self.client._train_impl(message, context)

        before_attack = train_once(20, bad, "sign_flip")
        before_control = train_once(20, bad, "none")
        clean = train_once(21, bad, "none")
        poison = train_once(21, bad, "sign_flip")
        other_cid = next(cid for cid in range(20) if cid != bad)
        unaffected = train_once(21, other_cid, "sign_flip")
        unaffected_clean = train_once(21, other_cid, "none")

        self.assertEqual(before_attack.content["metrics"]["malicious"], 0)
        self.assertEqual(poison.content["metrics"]["malicious"], 1)
        self.assertEqual(clean.content["metrics"]["malicious"], 0)
        self.assertEqual(unaffected.content["metrics"]["malicious"], 0)
        self.assertEqual(poison.content["metrics"]["num-examples"], 6)
        self.assertAlmostEqual(poison.content["metrics"]["update_cosine"], -1., places=5)
        self.assertAlmostEqual(poison.content["metrics"]["update_l2_ratio"], 2., places=5)
        for name, initial_tensor in initial.items():
            torch.testing.assert_close(before_attack.content["arrays"].to_torch_state_dict()[name],
                                       before_control.content["arrays"].to_torch_state_dict()[name])
            honest = clean.content["arrays"].to_torch_state_dict()[name]
            attacked = poison.content["arrays"].to_torch_state_dict()[name]
            torch.testing.assert_close(attacked, initial_tensor - 2*(honest - initial_tensor), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(unaffected.content["arrays"].to_torch_state_dict()[name],
                                       unaffected_clean.content["arrays"].to_torch_state_dict()[name])
            self.assertGreater((honest - initial_tensor).abs().sum().item(), 0)

    def test_real_global_evaluator_persists_per_round_matrices_and_l2(self):
        from torch.utils.data import DataLoader
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = nn.Linear(2, 2)
            def forward(self, x):
                return self.projection(x)

        torch.manual_seed(23)
        initial = {name: t.detach().clone() for name, t in Net().state_dict().items()}
        dataset = TensorDataset(torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),
                                torch.tensor([0, 1, 0]))
        loader = DataLoader(dataset, batch_size=2)
        strategy = self.server.AuditedFedAvg()
        strategy.enable_audit(self.root)
        strategy._audit_round_stats[1] = {"train_clients_completed": 2,
                                           "eval_clients_completed": 2,
                                           "malicious_clients_completed": 1,
                                           "malicious_sample_share": .25}
        evaluator_state = self.server.EvaluationState(metrics={})
        with patch.object(self.server, "create_model", side_effect=lambda **_: Net()):
            evaluator = self.server._make_global_evaluator(
                2, 2, torch.device("cpu"), loader, self.root / "metrics.csv",
                evaluator_state, strategy, initial)
            evaluator(0, self.ArrayRecord(initial))
            altered = {name: t.clone() for name, t in initial.items()}
            altered["projection.bias"][0] += 1.5
            evaluator(1, self.ArrayRecord(altered))
        with (self.root / "metrics.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([int(row["round"]) for row in rows], [0, 1])
        self.assertAlmostEqual(float(rows[1]["global_update_l2"]), 1.5, places=6)
        self.assertEqual(rows[1]["malicious_clients_completed"], "1")
        self.assertAlmostEqual(float(rows[1]["malicious_sample_share"]), .25)
        import numpy as np
        with np.load(self.root / "confusion_matrices.npz") as archive:
            np.testing.assert_array_equal(archive["rounds"], [0, 1])
            self.assertEqual(archive["matrices"].shape, (2, 2, 2))
            np.testing.assert_array_equal(archive["matrices"].sum(axis=(1, 2)), [3, 3])
        self.assertEqual(set(evaluator_state.all_confusion_matrices), {0, 1})


if __name__ == "__main__":
    unittest.main()
