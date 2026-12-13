from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Sized
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image

from fl_attacks.constants import Datasets


def _dataset_length(dataset: Dataset) -> int:
    if not isinstance(dataset, Sized):
        raise TypeError("Dataset must implement __len__")
    return len(dataset)


@dataclass(frozen=True)
class ClientLoaders:
    train: DataLoader
    val: DataLoader


@dataclass(frozen=True)
class DatasetSpec:
    factory: Callable[..., Dataset]
    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True)
class DatasetMetadata:
    in_channels: int
    num_classes: int
    class_names: tuple[str, ...]


DATASET_SPECS: Final[dict[str, DatasetSpec]] = {
    Datasets.MNIST: DatasetSpec(
        factory=datasets.MNIST,
        mean=(0.1307,),
        std=(0.3081,),
    ),
    Datasets.FASHION_MNIST: DatasetSpec(
        factory=datasets.FashionMNIST,
        mean=(0.2860,),
        std=(0.3530,),
    ),
    Datasets.CIFAR10: DatasetSpec(
        factory=datasets.CIFAR10,
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616),
    ),
    Datasets.CIFAR100: DatasetSpec(
        factory=datasets.CIFAR100,
        mean=(0.5071, 0.4865, 0.4409),
        std=(0.2673, 0.2564, 0.2762),
    ),
}


class IndexedSubset(Dataset):
    """Подмножество изображений с сохранением исходных меток."""

    def __init__(
        self,
        dataset: Dataset,
        indices: Sequence[int],
    ) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)

        all_targets = extract_targets(dataset)
        self.targets = all_targets[self.indices]

        classes = getattr(dataset, "classes", None)
        if classes is not None:
            self.classes = classes

        class_to_idx = getattr(dataset, "class_to_idx", None)
        if class_to_idx is not None:
            self.class_to_idx = class_to_idx

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int) -> Any:
        original_index = int(self.indices[index])
        return self.dataset[original_index]


def _dataset_spec(dataset_name: str) -> DatasetSpec:
    normalized_name = dataset_name.lower()

    try:
        return DATASET_SPECS[normalized_name]
    except KeyError as error:
        supported = ", ".join(DATASET_SPECS)
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            f"Supported datasets: {supported}"
        ) from error


def _validate_partition_count(num_clients: int) -> None:
    if num_clients <= 0:
        raise ValueError("num_clients must be greater than zero")


def _validate_partition_id(
    partition_id: int,
    num_partitions: int,
) -> None:
    _validate_partition_count(num_partitions)

    if not 0 <= partition_id < num_partitions:
        raise ValueError(
            "partition_id must be in range "
            f"[0, {num_partitions - 1}], got {partition_id}"
        )


def dataset_transform(dataset_name: str) -> transforms.Compose:
    spec = _dataset_spec(dataset_name)

    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(spec.mean, spec.std),
        ]
    )


# mmap-кэш исключает отдельные копии CIFAR в клиентских процессах.
_CACHE_VERSION = "v1"


class MemoryMappedCIFAR(Dataset):
    """CIFAR с отображением изображений в память между процессами."""

    def __init__(self, images: Path, targets: Path, metadata: Path,
                 transform: Callable[..., Any]) -> None:
        self.data = np.load(images, mmap_mode="r", allow_pickle=False)
        self.targets = np.load(targets, mmap_mode="r", allow_pickle=False)
        info = json.loads(metadata.read_text(encoding="utf-8"))
        self.classes = info["classes"]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.fromarray(self.data[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.targets[index])


def _cache_dir(root: str | Path) -> Path:
    return Path(root) / ".fl_attacks_cache_v1"


def _cifar_cache_paths(dataset_name: str, root: str | Path,
                       train: bool) -> tuple[Path, Path, Path]:
    prefix = f"{dataset_name.lower()}_{'train' if train else 'test'}"
    folder = _cache_dir(root)
    return (folder / f"{prefix}_images.npy",
            folder / f"{prefix}_targets.npy",
            folder / f"{prefix}_metadata.json")


def _cifar_cache_ready(dataset_name: str, root: str | Path,
                       train: bool) -> bool:
    images, targets, metadata = _cifar_cache_paths(dataset_name, root, train)
    return images.is_file() and targets.is_file() and metadata.is_file()


def _atomic_npy(path: Path, value: np.ndarray) -> None:
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as file:
            np.save(file, value, allow_pickle=False)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _prepare_cifar_cache(dataset_name: str, root: str | Path,
                         train: bool) -> None:
    if _cifar_cache_ready(dataset_name, root, train):
        return
    spec = _dataset_spec(dataset_name)
    dataset = spec.factory(root=str(root), train=train, download=True,
                           transform=dataset_transform(dataset_name))
    images, targets, metadata = _cifar_cache_paths(dataset_name, root, train)
    images.parent.mkdir(parents=True, exist_ok=True)
    _atomic_npy(images, np.asarray(dataset.data, dtype=np.uint8))
    _atomic_npy(targets, np.asarray(extract_targets(dataset), dtype=np.int64))
    temp = metadata.with_name(f"{metadata.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps({"classes": list(dataset.classes)},
                                   ensure_ascii=False), encoding="utf-8")
        os.replace(temp, metadata)
    finally:
        temp.unlink(missing_ok=True)


def load_dataset(dataset_name: str, root: str | Path, train: bool) -> Dataset:
    normalized = dataset_name.lower()
    if normalized in (Datasets.CIFAR10, Datasets.CIFAR100) and \
            _cifar_cache_ready(normalized, root, train):
        images, targets, metadata = _cifar_cache_paths(normalized, root, train)
        return MemoryMappedCIFAR(images, targets, metadata,
                                 transform=dataset_transform(normalized))
    spec = _dataset_spec(normalized)
    return spec.factory(root=str(Path(root)), train=train, download=True,
                        transform=dataset_transform(normalized))


def download_dataset(dataset_name: str, root: str | Path) -> None:
    """Загружает данные при отсутствии кэша и подготавливает mmap-файлы."""
    normalized = dataset_name.lower()
    if normalized in (Datasets.CIFAR10, Datasets.CIFAR100):
        for train in (True, False):
            _prepare_cifar_cache(normalized, root, train)
    else:
        for train in (True, False):
            load_dataset(dataset_name=normalized, root=root, train=train)


def extract_targets(dataset: Dataset) -> np.ndarray:
    """Извлекает метки из исходного или обёрнутого набора данных."""
    current: Dataset | None = dataset
    visited: set[int] = set()

    while current is not None and id(current) not in visited:
        visited.add(id(current))

        targets = getattr(current, "targets", None)
        if targets is None:
            targets = getattr(current, "labels", None)

        if targets is not None:
            if isinstance(targets, torch.Tensor):
                targets = targets.detach().cpu().numpy()

            result = np.asarray(targets, dtype=np.int64)
            return result.reshape(-1)

        current = getattr(current, "dataset", None)

    raise TypeError("Dataset must expose a 'targets' or 'labels' attribute")


def extract_class_names(dataset: Dataset) -> tuple[str, ...]:
    current: Dataset | None = dataset
    visited: set[int] = set()

    while current is not None and id(current) not in visited:
        visited.add(id(current))

        classes = getattr(current, "classes", None)
        if classes is not None:
            names = tuple(str(value) for value in classes)
            if names:
                return names

        class_to_idx = getattr(current, "class_to_idx", None)
        if class_to_idx:
            ordered = sorted(
                class_to_idx.items(),
                key=lambda item: int(item[1]),
            )
            return tuple(name for name, _ in ordered)

        current = getattr(current, "dataset", None)

    labels = np.unique(extract_targets(dataset))
    if labels.size == 0:
        raise ValueError("Dataset does not contain class labels")

    return tuple(str(int(label)) for label in labels)


def _extract_image_tensor(sample: Any) -> torch.Tensor:
    image = sample

    if isinstance(sample, (tuple, list)):
        if not sample:
            raise TypeError("Dataset sample is empty")
        image = sample[0]

    elif isinstance(sample, Mapping):
        for key in ("image", "images", "pixel_values", "input"):
            if key in sample:
                image = sample[key]
                break
        else:
            raise TypeError("Dictionary sample does not contain an image")

    if not isinstance(image, torch.Tensor):
        image = transforms.ToTensor()(image)

    return image


def extract_in_channels(dataset: Dataset) -> int:
    if _dataset_length(dataset) == 0:
        raise ValueError("Cannot inspect an empty dataset")

    image = _extract_image_tensor(dataset[0])

    if image.ndim == 2:
        return 1
    if image.ndim == 3:
        return int(image.shape[0])

    raise ValueError(
        "Expected image shape [H, W] or [C, H, W], "
        f"received {tuple(image.shape)}"
    )


def dataset_metadata(dataset: Dataset) -> DatasetMetadata:
    class_names = extract_class_names(dataset)

    if len(class_names) <= 1:
        raise ValueError(
            "Classification dataset must contain at least two classes"
        )

    return DatasetMetadata(
        in_channels=extract_in_channels(dataset),
        num_classes=len(class_names),
        class_names=class_names,
    )


def iid_partitions(
    num_items: int,
    num_clients: int,
    seed: int,
) -> list[np.ndarray]:
    _validate_partition_count(num_clients)

    if num_items < 0:
        raise ValueError("num_items must be non-negative")

    rng = np.random.default_rng(seed)
    shuffled_indices = rng.permutation(num_items)

    return [
        partition.astype(np.int64)
        for partition in np.array_split(
            shuffled_indices,
            num_clients,
        )
    ]


def _sample_dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    rng: np.random.Generator,
) -> list[list[int]]:
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for class_id in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_id)
        rng.shuffle(class_indices)

        proportions = rng.dirichlet(np.full(num_clients, alpha))

        split_points = (np.cumsum(proportions) * len(class_indices)).astype(
            int
        )[:-1]

        class_splits = np.split(class_indices, split_points)

        for client_id, split in enumerate(class_splits):
            client_indices[client_id].extend(split.tolist())

    return client_indices


def _shuffle_client_partitions(
    partitions: list[list[int]],
    seed: int,
) -> list[np.ndarray]:
    result: list[np.ndarray] = []

    for client_id, indices in enumerate(partitions):
        rng = np.random.default_rng(seed + 10_000 + client_id)
        partition = np.asarray(indices, dtype=np.int64)

        rng.shuffle(partition)
        result.append(partition)

    return result


def dirichlet_partitions(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    max_attempts: int = 100,
) -> list[np.ndarray]:
    """Формирует воспроизводимые неоднородные клиентские разбиения."""
    _validate_partition_count(num_clients)

    if alpha <= 0:
        raise ValueError("dirichlet-alpha must be greater than zero")

    if max_attempts <= 0:
        raise ValueError("max_attempts must be greater than zero")

    labels = np.asarray(labels, dtype=np.int64)

    min_required = max(
        2,
        int(0.05 * len(labels) / num_clients),
    )

    best_partitions: list[list[int]] | None = None
    best_min_size = -1

    for attempt in range(max_attempts):
        rng = np.random.default_rng(seed + attempt)

        candidate = _sample_dirichlet_partition(
            labels=labels,
            num_clients=num_clients,
            alpha=alpha,
            rng=rng,
        )

        current_min_size = min(len(indices) for indices in candidate)

        if current_min_size > best_min_size:
            best_partitions = candidate
            best_min_size = current_min_size

        if current_min_size >= min_required:
            break

    if best_partitions is None:
        raise RuntimeError("Failed to create Dirichlet partitions")

    return _shuffle_client_partitions(
        partitions=best_partitions,
        seed=seed,
    )


def make_partitions(
    labels: np.ndarray,
    num_clients: int,
    partition: str,
    alpha: float,
    seed: int,
) -> list[np.ndarray]:
    mode = partition.lower()

    if mode == "iid":
        return iid_partitions(
            num_items=len(labels),
            num_clients=num_clients,
            seed=seed,
        )

    if mode == "dirichlet":
        return dirichlet_partitions(
            labels=labels,
            num_clients=num_clients,
            alpha=alpha,
            seed=seed,
        )

    raise ValueError("partition must be 'iid' or 'dirichlet'")


def _split_train_validation_indices(
    indices: np.ndarray,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 <= val_fraction <= 1.0:
        raise ValueError("val_fraction must be between 0 and 1")

    shuffled_indices = indices.copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(shuffled_indices)

    if len(shuffled_indices) < 2:
        raise RuntimeError(
            "A client must receive at least two samples "
            "to create train and validation datasets"
        )

    val_size = max(
        1,
        int(round(len(shuffled_indices) * val_fraction)),
    )
    val_size = min(val_size, len(shuffled_indices) - 1)

    val_indices = shuffled_indices[:val_size]
    train_indices = shuffled_indices[val_size:]

    return train_indices, val_indices


def _partition_cache_path(dataset_name: str, data_root: str | Path,
                          num_partitions: int, partition: str,
                          dirichlet_alpha: float, val_fraction: float,
                          seed: int) -> Path:
    options = (dataset_name.lower(), num_partitions, partition.lower(),
               float(dirichlet_alpha), float(val_fraction), int(seed))
    fingerprint = hashlib.sha256(repr(options).encode("utf-8")).hexdigest()[:16]
    return _cache_dir(data_root) / f"partitions_{fingerprint}.npz"


def prepare_client_partitions(dataset_name: str, data_root: str | Path,
                              num_partitions: int, partition: str,
                              dirichlet_alpha: float, val_fraction: float,
                              seed: int) -> Path:
    """Кэширует обучающие и валидационные индексы клиентов."""
    path = _partition_cache_path(dataset_name, data_root, num_partitions,
                                 partition, dirichlet_alpha, val_fraction, seed)
    if path.is_file():
        return path
    dataset = load_dataset(dataset_name, data_root, train=True)
    partition_indices = make_partitions(extract_targets(dataset), num_partitions,
                                        partition, dirichlet_alpha, seed)
    output: dict[str, np.ndarray] = {}
    for client_id, indexes in enumerate(partition_indices):
        train_indexes, val_indexes = _split_train_validation_indices(
            indexes, val_fraction, seed + 20_000 + client_id)
        output[f"train_{client_id}"] = train_indexes
        output[f"val_{client_id}"] = val_indexes
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as file:
            np.savez(file, **output)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def load_client_datasets(
    dataset_name: str,
    data_root: str | Path,
    partition_id: int,
    num_partitions: int,
    partition: str,
    dirichlet_alpha: float,
    val_fraction: float,
    seed: int,
) -> tuple[IndexedSubset, IndexedSubset]:
    """Возвращает клиентские выборки с учётом кэша разбиений."""
    _validate_partition_id(
        partition_id=partition_id,
        num_partitions=num_partitions,
    )

    dataset = load_dataset(
        dataset_name=dataset_name,
        root=data_root,
        train=True,
    )

    cache_path = _partition_cache_path(dataset_name, data_root, num_partitions,
                                       partition, dirichlet_alpha, val_fraction,
                                       seed)
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            train_indices = cached[f"train_{partition_id}"]
            val_indices = cached[f"val_{partition_id}"]
    else:
        # При прямом запуске клиента кэш разбиений может отсутствовать.
        partitions = make_partitions(
            labels=extract_targets(dataset), num_clients=num_partitions,
            partition=partition, alpha=dirichlet_alpha, seed=seed)
        client_indices = partitions[partition_id]
        try:
            train_indices, val_indices = _split_train_validation_indices(
                indices=client_indices, val_fraction=val_fraction,
                seed=seed + 20_000 + partition_id)
        except RuntimeError as error:
            raise RuntimeError(
                f"Client {partition_id} received only {len(client_indices)} "
                "samples; increase dirichlet-alpha or reduce num-clients"
            ) from error

    return (
        IndexedSubset(dataset, train_indices),
        IndexedSubset(dataset, val_indices),
    )


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> DataLoader:
    """Создаёт воспроизводимый DataLoader для CPU или CUDA."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def load_client_loaders(
    dataset_name: str,
    data_root: str | Path,
    partition_id: int,
    num_partitions: int,
    partition: str,
    dirichlet_alpha: float,
    val_fraction: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> ClientLoaders:
    train_dataset, val_dataset = load_client_datasets(
        dataset_name=dataset_name,
        data_root=data_root,
        partition_id=partition_id,
        num_partitions=num_partitions,
        partition=partition,
        dirichlet_alpha=dirichlet_alpha,
        val_fraction=val_fraction,
        seed=seed,
    )

    return ClientLoaders(
        train=make_loader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=True,
            seed=seed + partition_id,
            device=device,
        ),
        val=make_loader(
            dataset=val_dataset,
            batch_size=batch_size,
            shuffle=False,
            seed=seed,
            device=device,
        ),
    )


def load_test_loader(
    dataset_name: str,
    data_root: str | Path,
    batch_size: int,
    device: torch.device,
) -> DataLoader:
    dataset = load_dataset(
        dataset_name=dataset_name,
        root=data_root,
        train=False,
    )

    return make_loader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        seed=0,
        device=device,
    )
