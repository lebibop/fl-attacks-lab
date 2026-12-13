"""Численные интеграционные тесты: 4 реальные атаки × 5 реальных стратегий.

Без сетевого Flower и CIFAR: используются настоящие классы Flower, Message,
ArrayRecord и ModelAttack проекта, но проверяемые ответы маленькие и детерминированы.
Нет заглушек для агрегаторов. Ошибки не проглатываются.
"""
from __future__ import annotations

import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fl_attacks.attacks import apply_model_attack, malicious_client_ids

HAS_FLOWER = importlib.util.find_spec("flwr") is not None


class VectorModel(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.weight = nn.Parameter(torch.as_tensor(initial, dtype=torch.float64).clone())


# Эталоны: обычный numpy, без вызова реализаций Flower.
STRATEGIES = ("fedavg", "fedavgm", "fedadam", "fedmedian", "fedtrimmedavg")
ATTACKS = ("sign_flip", "gaussian_noise", "scaling", "random_update")
ATTACK_CONFIG = {
    "model-attack-scale": 2.0,
    "noise-std": 2.0,
    "scaling-factor": 5.0,
    "random-update-scale": 2.0,
}


def reference_fedavg(updates: np.ndarray, samples: np.ndarray) -> np.ndarray:
    return np.sum(updates * (samples / samples.sum())[:, None], axis=0)


def reference_median(updates: np.ndarray) -> np.ndarray:
    return np.median(updates, axis=0)


def reference_trimmed(updates: np.ndarray, k: int) -> np.ndarray:
    ordered = np.sort(updates, axis=0)
    return np.mean(ordered[k:-k], axis=0)


class ReferenceMomentum:
    """Два раунда серверного SGD с momentum (не Flower)."""
    def __init__(self, lr=1.0, momentum=0.9):
        self.lr, self.momentum = lr, momentum
        self.velocity = None

    def step(self, current: np.ndarray, avg_clients: np.ndarray) -> np.ndarray:
        pseudo_gradient = current - avg_clients
        if self.velocity is None:
            self.velocity = pseudo_gradient.copy()
        else:
            self.velocity = self.momentum * self.velocity + pseudo_gradient
        return current - self.lr * self.velocity


class ReferenceAdam:
    """Эталон FedAdam с той же конвенцией раундов 1,2 у Flower 1.32.1.

    Flower использует delta = взвешенное_обновление - текущие_веса,
    m=β1*m+(1-β1)*delta, v=β2*v+(1-β2)*delta², а learning rate
    с поправкой sqrt(1-β2**(round+1))/(1-β1**(round+1)).
    """
    def __init__(self, eta=1.0, beta1=0.9, beta2=0.99, tau=0.001):
        self.eta, self.b1, self.b2, self.tau = eta, beta1, beta2, tau
        self.m = None
        self.v = None

    def step(self, current: np.ndarray, avg_clients: np.ndarray, rnd: int) -> np.ndarray:
        delta = avg_clients - current
        if self.m is None:
            self.m = np.zeros_like(delta)
            self.v = np.zeros_like(delta)
        self.m = self.b1 * self.m + (1 - self.b1) * delta
        self.v = self.b2 * self.v + (1 - self.b2) * delta**2
        eta_norm = self.eta * math.sqrt(1 - self.b2 ** (rnd + 1)) / (1 - self.b1 ** (rnd + 1))
        return current + eta_norm * self.m / (np.sqrt(self.v) + self.tau)


class IndependentGoldenValues(unittest.TestCase):
    """Эталоны считаются без Flower: проверяем сами контрольные числа."""

    def test_20_clients_four_outliers_goldens(self):
        honest = np.ones((20, 1), dtype=float)
        samples = np.full(20, 50, dtype=int)
        for injected, mean_expected in ((100., 20.8), (-2., 0.4), (5., 1.8)):
            with self.subTest(injected=injected):
                updates = honest.copy()
                updates[16:, :] = injected
                np.testing.assert_allclose(reference_fedavg(updates, samples), [mean_expected])
                np.testing.assert_allclose(reference_median(updates), [1.])
                np.testing.assert_allclose(reference_trimmed(updates, 4), [1.])

    def test_momentum_and_adam_two_round_reference_are_stateful(self):
        current = np.array([0., 0.])
        avg = np.array([20.8, -0.4])
        momentum = ReferenceMomentum(lr=1., momentum=.9)
        next_round = momentum.step(current, avg)
        np.testing.assert_allclose(next_round, [20.8, -0.4])
        final = momentum.step(next_round, next_round + avg)
        np.testing.assert_allclose(final, [60.32, -1.16], atol=1e-12)

        adam = ReferenceAdam()
        a1 = adam.step(current, avg, 1)
        a2 = adam.step(a1, a1 + avg, 2)
        self.assertTrue(np.all(np.isfinite(a2)))
        self.assertGreater(a2[0], a1[0])
        self.assertLess(a2[1], a1[1])
        # Adam не является обычным средним, масштабы шагов должны различаться.
        self.assertFalse(np.allclose(a2, final))


@unittest.skipUnless(HAS_FLOWER, "Нужен настоящий flwr из pyproject.toml; на Kaggle пропуски считаются ошибкой")
class CompletePoisoningAggregationMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
        from fl_attacks import server_app
        cls.ArrayRecord = ArrayRecord
        cls.ConfigRecord = ConfigRecord
        cls.Message = Message
        cls.MetricRecord = MetricRecord
        cls.RecordDict = RecordDict
        cls.server = server_app

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bad = malicious_client_ids(20, 0.20, seed=42)
        self.assertEqual(len(self.bad), 4)

    def replies(self, weights: np.ndarray, samples: np.ndarray, rnd: int = 1):
        """Каждый вызов создаёт свежие Flower Message: robust-агрегаторы могут pop-ать ArrayRecord."""
        result = []
        for cid in range(20):
            request = self.Message(
                content=self.RecordDict({"config": self.ConfigRecord({"server-round": rnd})}),
                dst_node_id=cid + 1, message_type="train",
            )
            metrics = self.MetricRecord({
                "client_id": cid,
                "num-examples": int(samples[cid]),
                "malicious": int(cid in self.bad),
                "train_loss": 0.5,
                "train_accuracy": 0.75,
            })
            result.append(self.Message(
                content=self.RecordDict({
                    "arrays": self.ArrayRecord({"weight": torch.as_tensor(weights[cid].copy(), dtype=torch.float64)}),
                    "metrics": metrics,
                }),
                reply_to=request,
            ))
        return result

    def strategy(self, name: str, output_name: str | None = None, *, audited: bool = True):
        """Для аудита — именно проектная фабрика _create_strategy, не подмена.

        Непосредственно базовые Flower-классы нужны лишь для контрольного
        сравнения «аудит не изменил вычисления».
        """
        aliases = {
            "fedavg": "FedAvg", "fedavgm": "FedAvgM", "fedadam": "FedAdam",
            "fedmedian": "FedMedian", "fedtrimmedavg": "FedTrimmedAvg",
        }
        if audited:
            folder = self.root / (output_name or name)
            folder.mkdir(parents=True, exist_ok=True)
            config = {
                "strategy": name,
                "fraction-train": 1.0,
                "fraction-evaluate": 1.0,
                "server-learning-rate": 1.0,
                "server-momentum": 0.9,
                "fedopt-client-learning-rate": 0.1,
                "fedopt-beta-1": 0.9,
                "fedopt-beta-2": 0.99,
                "fedopt-tau": 0.001,
                "trimmed-beta": 0.2,
            }
            instance = self.server._create_strategy(config, 20, folder)
            self.assertIsInstance(instance, getattr(self.server, "Audited" + aliases[name]))
            return instance

        params = {"weighted_by_key": "num-examples"}
        if name == "fedavgm":
            params.update(server_learning_rate=1.0, server_momentum=0.9)
        elif name == "fedadam":
            params.update(eta=1.0, eta_l=0.1, beta_1=0.9, beta_2=0.99, tau=0.001)
        elif name == "fedtrimmedavg":
            params.update(beta=0.2)
        return getattr(self.server, aliases[name])(**params)

    def prime_optimizer(self, strategy, name: str, weights: np.ndarray):
        """Начальные серверные веса, устанавливаемые configure_train в Flower.

        У FedAvgM current_arrays — ArrayRecord; у FedOpt — dict[str, ndarray].
        """
        if name == "fedavgm":
            strategy.current_arrays = self.ArrayRecord({"weight": torch.as_tensor(weights.copy())})
        elif name == "fedadam":
            strategy.current_arrays = {"weight": weights.copy()}

    def produced_client_updates(self, attack: str) -> np.ndarray:
        """16 честных возвращают delta=(1,1); 4 отравляют тот же delta.

        Вызов *настоящего* apply_model_attack, не выдуманные подготовленные веса.
        """
        updates = np.tile(np.array([1.0, 1.0]), (20, 1))
        for cid in sorted(self.bad):
            model = VectorModel([1.0, 1.0])
            torch.manual_seed(1000 + cid)
            diag = apply_model_attack(
                model,
                {"weight": torch.tensor([0.0, 0.0], dtype=torch.float64)},
                attack,
                ATTACK_CONFIG,
            )
            updates[cid] = model.weight.detach().numpy()
            self.assertTrue(np.all(np.isfinite(updates[cid])))
            self.assertEqual(diag.update_cosine_defined, 1)
            self.assertAlmostEqual(diag.update_l2_before, math.sqrt(2.0), places=5)
            if attack == "sign_flip":
                np.testing.assert_allclose(updates[cid], [-2., -2.], atol=1e-12)
                self.assertAlmostEqual(diag.update_cosine, -1., places=5)
            elif attack == "scaling":
                np.testing.assert_allclose(updates[cid], [5., 5.], atol=1e-12)
                self.assertAlmostEqual(diag.update_cosine, 1., places=5)
            elif attack == "random_update":
                self.assertAlmostEqual(np.linalg.norm(updates[cid]), 2 * math.sqrt(2), places=5)
            elif attack == "gaussian_noise":
                self.assertFalse(np.allclose(updates[cid], [1., 1.]))
        return updates

    def assert_weights(self, actual_record, expected: np.ndarray, *, name: str, stage: str):
        self.assertIsNotNone(actual_record, f"{name}: {stage} не вернул веса")
        got = actual_record.to_torch_state_dict()["weight"].numpy()
        np.testing.assert_allclose(
            got, expected, atol=1e-5, rtol=1e-5,
            err_msg=f"Ошибка стратегии {name} на шаге {stage}: {got} vs {expected}",
        )
        return got

    def test_twenty_clients_four_updates_100_all_five_strategies_two_rounds(self):
        """Один и тот же эксперимент 20 клиентов × все пять агрегаторов.

        16 клиентов delta=1, 4 клиента delta=100, начальные веса ноль.
        Ожидаем в раунде 1: FedAvg=20.8, FedAvgM=20.8,
        FedMedian=1, FedTrimmedAvg(beta=.2)=1; FedAdam — адаптивный шаг.
        Во втором раунде проверяем инерцию FedAvgM и моменты FedAdam.
        """
        deltas = np.array([[100.] if cid in self.bad else [1.] for cid in range(20)])
        samples = np.full(20, 50, dtype=int)
        self.assertAlmostEqual(float(reference_fedavg(deltas, samples)[0]), 20.8)
        self.assertAlmostEqual(float(reference_median(deltas)[0]), 1.0)
        self.assertAlmostEqual(float(reference_trimmed(deltas, 4)[0]), 1.0)

        for name in STRATEGIES:
            with self.subTest(aggregation=name):
                algo = self.strategy(name, "extreme_" + name)
                expected = np.array([0.0])
                momentum = ReferenceMomentum()
                adam = ReferenceAdam()
                for rnd in (1, 2):
                    client_weights = expected[None, :] + deltas
                    self.prime_optimizer(algo, name, expected)
                    aggregated = reference_fedavg(client_weights, samples)
                    if name == "fedavg":
                        next_expected = aggregated
                    elif name == "fedavgm":
                        next_expected = momentum.step(expected, aggregated)
                    elif name == "fedadam":
                        next_expected = adam.step(expected, aggregated, rnd)
                    elif name == "fedmedian":
                        next_expected = reference_median(client_weights)
                    else:
                        next_expected = reference_trimmed(client_weights, 4)
                    observed, metrics = algo.aggregate_train(
                        rnd, self.replies(client_weights, samples, rnd)
                    )
                    self.assert_weights(observed, next_expected, name=name, stage=f"round {rnd}")
                    self.assertIsNotNone(metrics)
                    stats = algo._audit_round_stats[rnd]
                    self.assertEqual(stats["train_clients_completed"], 20)
                    self.assertEqual(stats["malicious_clients_completed"], 4)
                    self.assertAlmostEqual(stats["malicious_sample_share"], .2)
                    expected = next_expected
                if name == "fedavgm":
                    self.assertAlmostEqual(float(expected[0]), 60.32, places=5)
                with (self.root / ("extreme_" + name) / "client_metrics.csv").open(newline="") as stream:
                    saved = list(csv.DictReader(stream))
                self.assertEqual(len(saved), 40)
                self.assertEqual(sum(int(r["malicious"]) for r in saved), 8)

    def test_all_four_real_attacks_crossed_with_all_five_real_aggregators(self):
        """20 вариантов attack×strategy, у всех 20 реальных клиентских ответов.

        Второй раунд проверяет stateful оптимизаторы, а robust-алгоритмы
        должны отвергать отклонения четырёх клиентов от 16 одинаковых честных.
        """
        samples = np.full(20, 50, dtype=int)
        for attack in ATTACKS:
            updates = self.produced_client_updates(attack)
            np.testing.assert_allclose(updates[[i for i in range(20) if i not in self.bad]], 1.)
            for name in STRATEGIES:
                with self.subTest(attack=attack, strategy=name):
                    algo = self.strategy(name, f"{attack}__{name}")
                    expected = np.array([0., 0.])
                    momentum = ReferenceMomentum()
                    adam = ReferenceAdam()
                    for rnd in (1, 2):
                        client_weights = expected[None, :] + updates
                        self.prime_optimizer(algo, name, expected)
                        avg = reference_fedavg(client_weights, samples)
                        if name == "fedavg":
                            oracle = avg
                        elif name == "fedavgm":
                            oracle = momentum.step(expected, avg)
                        elif name == "fedadam":
                            oracle = adam.step(expected, avg, rnd)
                        elif name == "fedmedian":
                            oracle = reference_median(client_weights)
                        else:
                            oracle = reference_trimmed(client_weights, 4)
                        actual, _ = algo.aggregate_train(rnd, self.replies(client_weights, samples, rnd))
                        self.assert_weights(actual, oracle, name=name, stage=f"{attack} round {rnd}")
                        self.assertEqual(algo._audit_round_stats[rnd]["malicious_clients_completed"], 4)
                        self.assertAlmostEqual(algo._audit_round_stats[rnd]["malicious_sample_share"], .2)
                        if name in ("fedmedian", "fedtrimmedavg"):
                            np.testing.assert_allclose(oracle, expected + 1., atol=1e-12)
                        expected = oracle

    def test_audit_does_not_change_any_of_five_flower_strategies(self):
        """Миксин аудита должен быть прозрачным для ВСЕХ стратегий, не только FedAvg."""
        samples = np.array([i + 1 for i in range(20)], dtype=int)
        updates = np.array([[1.0 + (i % 5), 2.0 + (i % 3)] for i in range(20)])
        for name in STRATEGIES:
            with self.subTest(strategy=name):
                audited = self.strategy(name, f"parity_{name}", audited=True)
                original = self.strategy(name, audited=False)
                initial = np.array([0., 0.])
                self.prime_optimizer(audited, name, initial)
                self.prime_optimizer(original, name, initial)
                # Новый экземпляр Message для каждого вызова: FedMedian/FedTrimmedAvg
                # расходуют параметры из сообщений методом pop().
                observed, _ = audited.aggregate_train(1, self.replies(updates, samples))
                expected, _ = original.aggregate_train(1, self.replies(updates, samples))
                self.assertIsNotNone(observed)
                self.assertIsNotNone(expected)
                np.testing.assert_allclose(
                    observed.to_torch_state_dict()["weight"].numpy(),
                    expected.to_torch_state_dict()["weight"].numpy(),
                    atol=1e-6, rtol=1e-6,
                )
                stats = audited._audit_round_stats[1]
                self.assertEqual(stats["train_clients_completed"], 20)
                self.assertEqual(stats["malicious_clients_completed"], 4)
                self.assertAlmostEqual(
                    stats["malicious_sample_share"],
                    sum(samples[i] for i in self.bad) / sum(samples),
                )


if __name__ == "__main__":
    unittest.main()
