"""Сравнение результатов атак и чистых запусков без повторного обучения.

Запуск: python -m fl_attacks.compare_results --outputs outputs
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import yaml

FIELDS = (
    "experiment", "reference_clean", "strategy", "attack", "seed",
    "rounds_completed", "attack_start_round", "final_round",
    "pre_attack_accuracy", "final_accuracy", "final_macro_f1",
    "mean_accuracy_post_attack", "worst_accuracy_post_attack",
    "accuracy_change_since_pre_attack_pp", "final_accuracy_drop_pp",
    "final_f1_drop_pp", "mean_accuracy_drop_pp", "max_accuracy_drop_pp",
    "total_runtime_seconds",
)


def _effective_config(config: dict[str, Any]) -> tuple:
    """Определяет сопоставимость запусков по активным параметрам."""
    mode = str(config.get("partition", "dirichlet")).lower()
    strategy = str(config.get("strategy", "fedavg")).lower()
    keys = (
        "dataset", "num-clients", "fraction-train", "fraction-evaluate",
        "learning-rate", "momentum", "weight-decay", "local-epochs",
        "batch-size", "partition", "val-fraction", "seed", "num-server-rounds",
    )
    values = [(key, config.get(key)) for key in keys]
    if mode == "dirichlet":
        values.append(("dirichlet-alpha", config.get("dirichlet-alpha")))
    values.append(("strategy", strategy))
    if strategy in {"fedavgm", "fedadam"}:
        values.append(("server-learning-rate", config.get("server-learning-rate")))
    if strategy == "fedavgm":
        values.append(("server-momentum", config.get("server-momentum")))
    if strategy == "fedadam":
        for key in ("fedopt-client-learning-rate", "fedopt-beta-1",
                    "fedopt-beta-2", "fedopt-tau"):
            values.append((key, config.get(key)))
    if strategy == "fedtrimmedavg":
        values.append(("trimmed-beta", config.get("trimmed-beta")))
    return tuple(values)


def _load_run(folder: Path) -> dict[str, Any] | None:
    config_path, metrics_path = folder / "config.yaml", folder / "metrics.csv"
    if not config_path.is_file() or not metrics_path.is_file():
        return None
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        with metrics_path.open(encoding="utf-8", newline="") as file:
            rows = {int(item["round"]): item for item in csv.DictReader(file)}
        if not isinstance(config, dict) or not rows:
            return None
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        return None
    return {"folder": folder, "config": config, "rows": rows,
            "signature": _effective_config(config)}


def _num(rows: dict[int, dict[str, str]], round_id: int, key: str) -> float | None:
    try:
        value = float(rows[round_id][key])
        return value if math.isfinite(value) else None
    except (KeyError, TypeError, ValueError):
        return None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def create_comparison(outputs: Path) -> Path:
    """Формирует сводку, сравнивая запуски с подходящим контролем."""
    runs = [run for folder in sorted(outputs.iterdir()) if folder.is_dir()
            if (run := _load_run(folder)) is not None]
    clean: dict[tuple, list[dict[str, Any]]] = {}
    for run in runs:
        if str(run["config"].get("attack", "none")) == "none":
            clean.setdefault(run["signature"], []).append(run)

    records: list[dict[str, Any]] = []
    for run in runs:
        config, values = run["config"], run["rows"]
        rounds = sorted(values)
        last = max(rounds)
        start = int(config.get("attack-start-round", 21))
        pre = start - 1
        attacked_rounds = [r for r in rounds if r >= start]
        post_acc = [a for r in attacked_rounds
                    if (a := _num(values, r, "clean_accuracy")) is not None]
        run_clean = str(config.get("attack", "none")) == "none"
        compatible = [candidate for candidate in clean.get(run["signature"], [])
                      if candidate is not run and last in candidate["rows"]]
        reference = compatible[-1] if compatible and not run_clean else None
        diffs: list[float] = []
        if reference:
            for r in attacked_rounds:
                base = _num(reference["rows"], r, "clean_accuracy")
                attacked = _num(values, r, "clean_accuracy")
                if base is not None and attacked is not None:
                    diffs.append(100 * (base - attacked))
        final_acc = _num(values, last, "clean_accuracy")
        final_f1 = _num(values, last, "clean_f1_macro")
        baseline_acc = (_num(reference["rows"], last, "clean_accuracy")
                        if reference else None)
        baseline_f1 = (_num(reference["rows"], last, "clean_f1_macro")
                       if reference else None)
        pre_acc = _num(values, pre, "clean_accuracy")
        runtime = None
        runtime_file = run["folder"] / "runtime_profile.json"
        if runtime_file.is_file():
            try:
                import json
                runtime = json.loads(runtime_file.read_text(encoding="utf-8")).get(
                    "flower_run_seconds")
            except (OSError, ValueError):
                pass
        records.append({
            "experiment": config.get("name", run["folder"].name),
            "reference_clean": reference["config"].get("name", reference["folder"].name)
                               if reference else "",
            "strategy": config.get("strategy", "fedavg"),
            "attack": config.get("attack", "none"),
            "seed": config.get("seed", ""),
            "rounds_completed": sum(r > 0 for r in rounds),
            "attack_start_round": start,
            "final_round": last,
            "pre_attack_accuracy": pre_acc,
            "final_accuracy": final_acc,
            "final_macro_f1": final_f1,
            "mean_accuracy_post_attack": _mean(post_acc),
            "worst_accuracy_post_attack": min(post_acc) if post_acc else None,
            "accuracy_change_since_pre_attack_pp": (
                100 * (final_acc - pre_acc)
                if final_acc is not None and pre_acc is not None else None),
            "final_accuracy_drop_pp": (
                100 * (baseline_acc - final_acc)
                if baseline_acc is not None and final_acc is not None else None),
            "final_f1_drop_pp": (
                100 * (baseline_f1 - final_f1)
                if baseline_f1 is not None and final_f1 is not None else None),
            "mean_accuracy_drop_pp": _mean(diffs),
            "max_accuracy_drop_pp": max(diffs) if diffs else None,
            "total_runtime_seconds": runtime,
        })

    result = outputs / "comparison_metrics.csv"
    with result.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({key: "" if value is None else value
                             for key, value in record.items()})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнить готовые эксперименты")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if not args.outputs.is_dir():
        parser.error(f"Каталог не существует: {args.outputs}")
    result = create_comparison(args.outputs)
    print(f"Сравнительная таблица готова: {result}")


if __name__ == "__main__":
    main()
