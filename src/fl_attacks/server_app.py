from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    MetricRecord,
    Message,
)
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import (
    FedAdam,
    FedAvg,
    FedAvgM,
    FedMedian,
    FedTrimmedAvg,
    Strategy,
)
from torch import nn
from torch.utils.data import DataLoader

from .data import dataset_metadata, load_dataset, make_loader
from .models import create_model
from .train_utils import evaluate_classification, seed_everything

app = ServerApp()

Config = Mapping[str, Any]
NumericMetrics = dict[str, int | float]


@dataclass(frozen=True)
class ServerSettings:
    dataset_name: str
    attack: str
    seed: int
    num_clients: int
    num_rounds: int
    batch_size: int
    output_dir: Path

    @classmethod
    def from_config(cls, config: Config) -> "ServerSettings":
        return cls(
            dataset_name=str(config["dataset"]),
            attack=str(config["attack"]).lower(),
            seed=int(config["seed"]),
            num_clients=int(config["num-clients"]),
            num_rounds=int(config["num-server-rounds"]),
            batch_size=int(config["batch-size"]),
            output_dir=Path(str(config["output-dir"])),
        )


@dataclass
class EvaluationState:
    """Метрики и матрицы ошибок глобальной модели по раундам."""

    metrics: NumericMetrics
    confusion_matrix: np.ndarray | None = None
    classification_details: dict[str, Any] | None = None
    all_confusion_matrices: dict[int, np.ndarray] = field(default_factory=dict)


# Пустые значения означают неприменимость метрики к стадии.
CLIENT_COLUMNS = (
    "round", "stage", "client_id", "num_examples", "malicious",
    "train_loss", "train_accuracy", "eval_loss", "eval_accuracy",
    "eval_precision_macro", "eval_recall_macro", "eval_f1_macro",
    "eval_precision_weighted", "eval_recall_weighted", "eval_f1_weighted",
    "update_l2_before", "update_l2_after", "update_l2_ratio",
    "update_cosine", "update_cosine_defined", "setup_seconds",
    "training_seconds", "attack_seconds", "gpu_index",
)


class _AuditMixin:
    """Сохраняет клиентские метрики без замены исходного агрегатора."""

    def enable_audit(self, output_dir: Path) -> None:
        self._audit_path = output_dir / "client_metrics.csv"
        self._audit_round_started: dict[int, float] = {}
        self._audit_round_stats: dict[int, dict[str, int | float]] = {}
        with self._audit_path.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerow(CLIENT_COLUMNS)

    def configure_train(self, server_round, arrays, config, grid):
        self._audit_round_started[server_round] = perf_counter()
        return super().configure_train(server_round, arrays, config, grid)

    def _capture(self, server_round: int, stage: str,
                 replies: list[Message]) -> list[dict[str, int | float]]:
        rows: list[dict[str, int | float | str]] = []
        for reply in replies:
            if reply.has_error() or not reply.has_content():
                continue
            content = reply.content
            if "metrics" not in content or (stage == "train" and "arrays" not in content):
                continue
            metrics = content["metrics"]
            if not isinstance(metrics, MetricRecord) or "client_id" not in metrics:
                continue
            row: dict[str, int | float | str] = {
                "round": server_round,
                "stage": stage,
                "client_id": int(metrics["client_id"]),
                "num_examples": int(metrics["num-examples"]),
            }
            for key in CLIENT_COLUMNS:
                if key in row or key in ("round", "stage", "num_examples"):
                    continue
                if key in metrics:
                    row[key] = metrics[key]
            rows.append(row)

        if rows:
            rows.sort(key=lambda item: int(item["client_id"]))
            with self._audit_path.open("a", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=CLIENT_COLUMNS)
                writer.writerows(rows)
        return rows

    def aggregate_train(self, server_round: int, replies: Iterable[Message]):
        replies_list = list(replies)
        # Метрики фиксируются после вызова исходной стратегии агрегации.
        result = super().aggregate_train(server_round, replies_list)
        rows = self._capture(server_round, "train", replies_list)
        total = sum(int(r["num_examples"]) for r in rows)
        malicious = [r for r in rows if int(r.get("malicious", 0)) == 1]
        malicious_total = sum(int(r["num_examples"]) for r in malicious)
        self._audit_round_stats[server_round] = {
            "train_clients_completed": len(rows),
            "eval_clients_completed": 0,
            "malicious_clients_completed": len(malicious),
            "malicious_sample_share": malicious_total / total if total else 0.0,
        }
        return result

    def aggregate_evaluate(self, server_round: int, replies: Iterable[Message]):
        replies_list = list(replies)
        result = super().aggregate_evaluate(server_round, replies_list)
        rows = self._capture(server_round, "evaluate", replies_list)
        self._audit_round_stats.setdefault(server_round, {})[
            "eval_clients_completed"
        ] = len(rows)
        return result


class AuditedFedAvg(_AuditMixin, FedAvg):
    pass


class AuditedFedAvgM(_AuditMixin, FedAvgM):
    pass


class AuditedFedAdam(_AuditMixin, FedAdam):
    pass


class AuditedFedMedian(_AuditMixin, FedMedian):
    pass


class AuditedFedTrimmedAvg(_AuditMixin, FedTrimmedAvg):
    pass


def _device() -> torch.device:
    device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)


def _write_metrics_row(path: Path, row: NumericMetrics) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _save_confusion_matrix(
    path: Path,
    matrix: np.ndarray,
    class_names: list[str],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true\\predicted", *class_names])
        for class_name, row in zip(class_names, matrix, strict=True):
            writer.writerow([class_name, *(int(value) for value in row)])


def _per_class_report(
    class_names: list[str],
    details: Mapping[str, Any],
) -> dict[str, dict[str, int | float]]:
    precision_values = details["precision_per_class"]
    recall_values = details["recall_per_class"]
    f1_values = details["f1_per_class"]
    support_values = details["support_per_class"]

    return {
        class_name: {
            "precision": float(precision_values[index]),
            "recall": float(recall_values[index]),
            "f1": float(f1_values[index]),
            "support": int(support_values[index]),
        }
        for index, class_name in enumerate(class_names)
    }


def _save_classification_report(
    path: Path,
    class_names: list[str],
    details: Mapping[str, Any],
    final_metrics: Mapping[str, int | float],
) -> None:
    report = {
        "accuracy": float(final_metrics["clean_accuracy"]),
        "loss": float(final_metrics["clean_loss"]),
        "macro_avg": {
            "precision": float(final_metrics["clean_precision_macro"]),
            "recall": float(final_metrics["clean_recall_macro"]),
            "f1": float(final_metrics["clean_f1_macro"]),
        },
        "weighted_avg": {
            "precision": float(final_metrics["clean_precision_weighted"]),
            "recall": float(final_metrics["clean_recall_weighted"]),
            "f1": float(final_metrics["clean_f1_weighted"]),
        },
        "per_class": _per_class_report(
            class_names=class_names,
            details=details,
        ),
    }

    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _prepare_output_directory(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    if metrics_path.exists():
        metrics_path.unlink()
    return metrics_path


def _load_global_model(
    in_channels: int,
    num_classes: int,
    arrays: ArrayRecord,
    device: torch.device,
) -> nn.Module:
    model = create_model(
        in_channels=in_channels,
        num_classes=num_classes,
    )
    model.load_state_dict(arrays.to_torch_state_dict(), strict=True)
    model.to(device)
    return model


def _build_metrics_row(
    server_round: int,
    classification_metrics: Mapping[str, float],
) -> NumericMetrics:
    return {
        "round": int(server_round),
        "clean_loss": float(classification_metrics["loss"]),
        "clean_accuracy": float(classification_metrics["accuracy"]),
        "clean_precision_macro": float(
            classification_metrics["precision_macro"]
        ),
        "clean_recall_macro": float(classification_metrics["recall_macro"]),
        "clean_f1_macro": float(classification_metrics["f1_macro"]),
        "clean_precision_weighted": float(
            classification_metrics["precision_weighted"]
        ),
        "clean_recall_weighted": float(
            classification_metrics["recall_weighted"]
        ),
        "clean_f1_weighted": float(
            classification_metrics["f1_weighted"]
        ),
    }


def _metric_record(row: Mapping[str, int | float]) -> MetricRecord:
    return MetricRecord(
        {
            "clean_loss": float(row["clean_loss"]),
            "clean_accuracy": float(row["clean_accuracy"]),
            "clean_precision_macro": float(row["clean_precision_macro"]),
            "clean_recall_macro": float(row["clean_recall_macro"]),
            "clean_f1_macro": float(row["clean_f1_macro"]),
            "clean_precision_weighted": float(row["clean_precision_weighted"]),
            "clean_recall_weighted": float(row["clean_recall_weighted"]),
            "clean_f1_weighted": float(row["clean_f1_weighted"]),
        }
    )


@torch.no_grad()
def _global_update_l2(current: Mapping[str, torch.Tensor],
                      previous: Mapping[str, torch.Tensor]) -> float:
    """Вычисляет L2-норму изменения глобальных параметров модели."""
    squared: torch.Tensor | None = None
    for key, now in current.items():
        if not torch.is_floating_point(now):
            continue
        old = previous[key].to(device=now.device, dtype=now.dtype)
        delta = now.detach().to(torch.float64) - old.to(torch.float64)
        part = delta.square().sum()
        squared = part if squared is None else squared + part
    return float(squared.sqrt().item()) if squared is not None else 0.0


def _save_confusion_history(path: Path, matrices: dict[int, np.ndarray]) -> None:
    """Атомарно сохраняет матрицы ошибок всех оценённых раундов."""
    rounds = np.array(sorted(matrices), dtype=np.int64)
    values = np.stack([matrices[int(r)] for r in rounds], axis=0)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as file:
            np.savez_compressed(file, rounds=rounds, matrices=values)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _make_global_evaluator(
    in_channels: int,
    num_classes: int,
    device: torch.device,
    clean_test_loader: DataLoader,
    metrics_path: Path,
    state: EvaluationState,
    strategy: _AuditMixin,
    initial_state: Mapping[str, torch.Tensor],
):
    """Оценивает глобальную модель и записывает метрики каждого раунда."""
    previous_state = {name: tensor.detach().cpu().clone()
                      for name, tensor in initial_state.items()}
    history_path = metrics_path.parent / "confusion_matrices.npz"

    def global_evaluate(
        server_round: int,
        arrays: ArrayRecord,
    ) -> MetricRecord:
        evaluation_started = perf_counter()
        model = _load_global_model(
            in_channels=in_channels,
            num_classes=num_classes,
            arrays=arrays,
            device=device,
        )

        (
            classification_metrics,
            confusion_matrix,
            classification_details,
        ) = evaluate_classification(
            model=model,
            loader=clean_test_loader,
            device=device,
            num_classes=num_classes,
        )

        row = _build_metrics_row(
            server_round=server_round,
            classification_metrics=classification_metrics,
        )

        # Показатели аудита не участвуют в обновлении параметров.
        current_state = model.state_dict()
        row["global_update_l2"] = (
            0.0 if server_round == 0
            else _global_update_l2(current_state, previous_state)
        )
        for name, tensor in current_state.items():
            previous_state[name] = tensor.detach().cpu().clone()

        recall = np.asarray(classification_details["recall_per_class"], dtype=float)
        row["min_class_recall"] = float(recall.min())
        row["class_recall_std"] = float(recall.std(ddof=0))

        stats = strategy._audit_round_stats.get(server_round, {})
        for key in ("train_clients_completed", "eval_clients_completed",
                    "malicious_clients_completed"):
            row[key] = int(stats.get(key, 0))
        row["malicious_sample_share"] = float(stats.get("malicious_sample_share", 0.0))

        state.all_confusion_matrices[server_round] = confusion_matrix.copy()
        _save_confusion_history(history_path, state.all_confusion_matrices)

        row["global_eval_seconds"] = perf_counter() - evaluation_started
        started = strategy._audit_round_started.get(server_round)
        row["round_seconds"] = (perf_counter() - started) if started is not None else 0.0

        state.metrics.clear()
        state.metrics.update(row)
        state.confusion_matrix = confusion_matrix.copy()
        state.classification_details = classification_details

        _write_metrics_row(metrics_path, row)
        print("SERVER_METRICS " + json.dumps(row, ensure_ascii=False))
        print(f"GLOBAL_EVAL_SECONDS round={server_round} "
              f"seconds={row['global_eval_seconds']:.3f}")
        return _metric_record(row)

    return global_evaluate


def _create_strategy(
    config: Config,
    num_clients: int,
    output_dir: Path,
) -> Strategy:
    """Создаёт стратегию агрегации с учётом аудита клиентов."""
    strategy_name = str(config.get("strategy", "fedavg")).lower()
    minimum_nodes = min(2, num_clients)

    common_kwargs = {
        "fraction_train": float(config["fraction-train"]),
        "fraction_evaluate": float(config["fraction-evaluate"]),
        "min_train_nodes": minimum_nodes,
        "min_evaluate_nodes": minimum_nodes,
        "min_available_nodes": num_clients,
        "weighted_by_key": "num-examples",
    }

    if strategy_name == "fedavg":
        strategy = AuditedFedAvg(**common_kwargs)

    elif strategy_name == "fedavgm":
        strategy = AuditedFedAvgM(
            **common_kwargs,
            server_learning_rate=float(config["server-learning-rate"]),
            server_momentum=float(config["server-momentum"]),
        )

    elif strategy_name == "fedadam":
        strategy = AuditedFedAdam(
            **common_kwargs,
            eta=float(config["server-learning-rate"]),
            eta_l=float(config["fedopt-client-learning-rate"]),
            beta_1=float(config["fedopt-beta-1"]),
            beta_2=float(config["fedopt-beta-2"]),
            tau=float(config["fedopt-tau"]),
        )

    elif strategy_name == "fedmedian":
        strategy = AuditedFedMedian(**common_kwargs)

    elif strategy_name == "fedtrimmedavg":
        trimmed_beta = float(config["trimmed-beta"])
        if not 0.0 <= trimmed_beta < 0.5:
            raise ValueError("trimmed-beta must be in range [0.0, 0.5)")
        strategy = AuditedFedTrimmedAvg(**common_kwargs, beta=trimmed_beta)
    else:
        supported = "fedavg, fedavgm, fedadam, fedmedian, fedtrimmedavg"
        raise ValueError(
            f"Unsupported strategy: {strategy_name}. Supported strategies: {supported}"
        )

    strategy.enable_audit(output_dir)
    return strategy


def _save_final_model(
    arrays: ArrayRecord | None,
    output_dir: Path,
) -> None:
    if arrays is None:
        return
    torch.save(
        arrays.to_torch_state_dict(),
        output_dir / "final_model.pt",
    )


def _save_final_reports(
    output_dir: Path,
    class_names: list[str],
    state: EvaluationState,
) -> None:
    if state.confusion_matrix is not None:
        _save_confusion_matrix(
            path=output_dir / "confusion_matrix.csv",
            matrix=state.confusion_matrix,
            class_names=class_names,
        )

    if state.classification_details is not None and state.metrics:
        _save_classification_report(
            path=output_dir / "classification_report.json",
            class_names=class_names,
            details=state.classification_details,
            final_metrics=state.metrics,
        )


def _save_summary(
    path: Path,
    config: Config,
    settings: ServerSettings,
    final_metrics: Mapping[str, int | float],
) -> None:
    summary = {
        "dataset": settings.dataset_name,
        "attack": settings.attack,
        "strategy": str(config.get("strategy", "fedavg")).lower(),
        "num_clients": settings.num_clients,
        "num_rounds": settings.num_rounds,
        "malicious_fraction": float(config["malicious-fraction"]),
        "attack_start_round": int(config["attack-start-round"]),
        "attack_end_round": int(config["attack-end-round"]),
        "partition": str(config["partition"]),
        "dirichlet_alpha": float(config["dirichlet-alpha"]),
        "final_metrics": dict(final_metrics),
    }

    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@app.main()
def main(
    grid: Grid,
    context: Context,
) -> None:
    """Выполняет серверную часть федеративного эксперимента."""
    config = context.run_config
    settings = ServerSettings.from_config(config)

    seed_everything(settings.seed)
    device = _device()
    metrics_path = _prepare_output_directory(settings.output_dir)

    test_dataset = load_dataset(
        dataset_name=settings.dataset_name,
        root=str(config["data-root"]),
        train=False,
    )
    metadata = dataset_metadata(test_dataset)

    clean_test_loader = make_loader(
        dataset=test_dataset,
        batch_size=settings.batch_size,
        shuffle=False,
        seed=settings.seed,
        device=device,
    )

    initial_model = create_model(
        in_channels=metadata.in_channels,
        num_classes=metadata.num_classes,
    )
    initial_arrays = ArrayRecord(initial_model.state_dict())

    strategy = _create_strategy(
        config=config,
        num_clients=settings.num_clients,
        output_dir=settings.output_dir,
    )

    evaluation_state = EvaluationState(metrics={})
    global_evaluate = _make_global_evaluator(
        in_channels=metadata.in_channels,
        num_classes=metadata.num_classes,
        device=device,
        clean_test_loader=clean_test_loader,
        metrics_path=metrics_path,
        state=evaluation_state,
        strategy=strategy,
        initial_state=initial_model.state_dict(),
    )

    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        num_rounds=settings.num_rounds,
        train_config=ConfigRecord({}),
        evaluate_fn=global_evaluate,
    )

    _save_final_model(
        arrays=result.arrays,
        output_dir=settings.output_dir,
    )
    _save_final_reports(
        output_dir=settings.output_dir,
        class_names=list(metadata.class_names),
        state=evaluation_state,
    )
    _save_summary(
        path=settings.output_dir / "summary.json",
        config=config,
        settings=settings,
        final_metrics=evaluation_state.metrics,
    )
