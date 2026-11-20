"""Инварианты реального пути подготовки клиентских выборок; без сети."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from fl_attacks import data as mod


class TinyDataset(Dataset):
    def __init__(self):
        self.targets = np.tile(np.arange(5), 100)
        self.classes = [f"class-{n}" for n in range(5)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return torch.full((3, 32, 32), float(idx) / 500), int(self.targets[idx])


class PartitionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_every_sample_appears_once_with_no_train_validation_leakage(self):
        dataset = TinyDataset()
        for partition, alpha in (("iid", 1.), ("dirichlet", .3)):
            with self.subTest(partition=partition):
                with patch.object(mod, "load_dataset", return_value=dataset):
                    mod.prepare_client_partitions("cifar10", self.root, 10, partition, alpha, .1, 42)
                    train_ids, val_ids = [], []
                    for cid in range(10):
                        train, validation = mod.load_client_datasets(
                            "cifar10", self.root, cid, 10, partition, alpha, .1, 42
                        )
                        self.assertGreater(len(train), 0)
                        self.assertGreater(len(validation), 0)
                        self.assertFalse(set(train.indices) & set(validation.indices))
                        train_ids.extend(train.indices.tolist())
                        val_ids.extend(validation.indices.tolist())
                    all_ids = np.array(train_ids + val_ids)
                    self.assertEqual(len(all_ids), len(dataset))
                    np.testing.assert_array_equal(np.sort(all_ids), np.arange(len(dataset)))

    def test_partition_reuse_does_not_recompute_and_preserves_indices(self):
        with patch.object(mod, "load_dataset", return_value=TinyDataset()) as load:
            path = mod.prepare_client_partitions("cifar10", self.root, 10, "dirichlet", 1., .1, 42)
            bytes_before = path.read_bytes()
            again = mod.prepare_client_partitions("cifar10", self.root, 10, "dirichlet", 1., .1, 42)
            self.assertEqual(path, again)
            self.assertEqual(bytes_before, again.read_bytes())
            self.assertEqual(load.call_count, 1)
            changed = mod.prepare_client_partitions("cifar10", self.root, 10, "dirichlet", .1, .1, 42)
            self.assertNotEqual(changed, path)
            self.assertEqual(load.call_count, 2)

    def test_mmap_cache_returns_exact_normalized_pixels_and_targets(self):
        rng = np.random.default_rng(91)
        pixels = rng.integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
        targets = np.array([1, 2, 3, 4], dtype=np.int64)
        images_file, labels_file, meta = mod._cifar_cache_paths("cifar10", self.root, True)
        images_file.parent.mkdir(parents=True)
        np.save(images_file, pixels)
        np.save(labels_file, targets)
        meta.write_text(json.dumps({"classes": [str(n) for n in range(10)]}))
        dataset = mod.load_dataset("cifar10", self.root, train=True)
        self.assertIsInstance(dataset.data, np.memmap)
        transform = mod.dataset_transform("cifar10")
        for idx in range(4):
            observed, y = dataset[idx]
            expected = transform(Image.fromarray(pixels[idx]))
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            self.assertEqual(y, int(targets[idx]))

    def test_non_iid_alpha_controls_distributions_not_total_number_of_samples(self):
        labels = np.tile(np.arange(5), 100)
        iid = mod.make_partitions(labels, 10, "iid", 1., 42)
        hetero = mod.make_partitions(labels, 10, "dirichlet", .1, 42)
        for parts in (iid, hetero):
            np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(labels)))
        self.assertEqual([len(part) for part in iid], [50] * 10)
        self.assertGreater(np.std([len(part) for part in hetero]), 0)


if __name__ == "__main__":
    unittest.main()
