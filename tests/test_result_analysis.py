"""Сводные показатели должны вычисляться из реальных CSV без подмены контроля."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import yaml
from fl_attacks.compare_results import create_comparison


class ComparisonLogicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.outputs = Path(self.tmp.name)

    def add_run(self, name, attack, scores, *, seed=42, strategy="fedavg",
                alpha=1., beta=.2, attack_start=2):
        folder = self.outputs / name
        folder.mkdir()
        config = {
            "name": name, "dataset": "cifar10", "attack": attack,
            "strategy": strategy, "partition": "dirichlet", "dirichlet-alpha": alpha,
            "trimmed-beta": beta, "seed": seed, "num-server-rounds": 3,
            "attack-start-round": attack_start, "learning-rate": .02,
        }
        (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=("round", "clean_accuracy", "clean_f1_macro"))
            writer.writeheader()
            writer.writerows({"round": i, "clean_accuracy": a,
                              "clean_f1_macro": a - .02}
                             for i, a in enumerate(scores))
        return folder

    def analysis(self):
        with create_comparison(self.outputs).open(newline="") as file:
            return {row["experiment"]: row for row in csv.DictReader(file)}

    def test_accuracy_degradation_is_computed_per_round_not_only_from_final_point(self):
        self.add_run("clean", "none", [.50, .70, .80, .90])
        self.add_run("poisoned", "sign_flip", [.50, .70, .65, .40])
        report = self.analysis()["poisoned"]
        self.assertEqual(report["reference_clean"], "clean")
        self.assertAlmostEqual(float(report["final_accuracy_drop_pp"]), 50.)
        self.assertAlmostEqual(float(report["final_f1_drop_pp"]), 50.)
        self.assertAlmostEqual(float(report["mean_accuracy_drop_pp"]), 32.5)
        self.assertAlmostEqual(float(report["max_accuracy_drop_pp"]), 50.)
        self.assertAlmostEqual(float(report["worst_accuracy_post_attack"]), .4)
        self.assertAlmostEqual(float(report["pre_attack_accuracy"]), .7)

    def test_wrong_strategy_seed_or_partition_must_not_be_used_as_clean_baseline(self):
        self.add_run("clean", "none", [.5, .7, .8, .9])
        for name, options in (("other_seed", {"seed": 43}),
                              ("other_alpha", {"alpha": .3}),
                              ("other_strategy", {"strategy": "fedmedian"})):
            self.add_run(name, "sign_flip", [.5, .7, .6, .6], **options)
        results = self.analysis()
        for name in ("other_seed", "other_alpha", "other_strategy"):
            self.assertEqual(results[name]["reference_clean"], "")
            self.assertEqual(results[name]["final_accuracy_drop_pp"], "")

    def test_incomplete_control_cannot_supply_final_round_degradation(self):
        self.add_run("clean", "none", [.5, .7, .8])
        self.add_run("poison", "sign_flip", [.5, .7, .6, .6])
        report = self.analysis()["poison"]
        self.assertEqual(report["reference_clean"], "")
        self.assertEqual(report["final_accuracy_drop_pp"], "")
        self.assertAlmostEqual(float(report["final_accuracy"]), .6)

    def test_source_metrics_are_read_only(self):
        folder = self.add_run("clean", "none", [.5, .7, .8, .9])
        source = folder / "metrics.csv"
        original = source.read_bytes()
        self.analysis()
        self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
