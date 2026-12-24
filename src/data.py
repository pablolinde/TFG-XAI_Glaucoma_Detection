from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

from utils import ensure_dir


_PIN_MEMORY_WARNING_EMITTED = False


@dataclass
class SplitPaths:
    train_csv: str
    val_csv: str
    test_csv: str


class JustRAIGSDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        cache_dir: str,
        cache_format: str,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.csv_path = csv_path
        self.cache_dir = Path(cache_dir)
        ensure_dir(str(self.cache_dir))
        self.cache_format = cache_format
        self.transform = transform

        df = pd.read_csv(csv_path)
        df = df.copy()
        if "target_main" in df.columns:
            df["label"] = df["target_main"].astype(float)
        else:
            df["label"] = (df["Final Label"].astype(str).str.upper() == "RG").astype(float)

        df = df.dropna(subset=["label"]).reset_index(drop=True)
        self.df = df
        self.eye_ids: List[str] = df["Eye ID"].astype(str).tolist()
        self.labels: List[int] = df["label"].astype(int).tolist()

        if "image_path" in df.columns:
            self.image_paths = df["image_path"].astype(str).tolist()
        else:
            self.image_paths = [""] * len(self.df)

    def __len__(self) -> int:
        return len(self.df)

    def _cached_path(self, eye_id: str) -> Path:
        return self.cache_dir / f"{eye_id}.{self.cache_format}"

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        eye_id = self.eye_ids[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        cached_path = self._cached_path(eye_id)
        if not cached_path.exists():
            raise FileNotFoundError(
                f"Missing cached image for {eye_id}. Run preprocess.py first: {cached_path}"
            )

        image = Image.open(cached_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label, eye_id


class JustRAIGSMultiLabelDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        cache_dir: str,
        cache_format: str,
        label_columns: List[str],
        transform: transforms.Compose | None = None,
        filter_rg_only: bool = True,
        invalid_values: Iterable[float] | None = None,
    ) -> None:
        self.csv_path = csv_path
        self.cache_dir = Path(cache_dir)
        ensure_dir(str(self.cache_dir))
        self.cache_format = cache_format
        self.transform = transform
        self.label_columns = label_columns
        self.invalid_values = set(invalid_values or [])

        df = pd.read_csv(csv_path)
        df = df.copy()
        if filter_rg_only:
            if "target_main" in df.columns:
                df = df[df["target_main"] == 1]
            elif "Final Label" in df.columns:
                df = df[df["Final Label"].astype(str).str.upper() == "RG"]

        missing_cols = [c for c in self.label_columns if c not in df.columns]
        if missing_cols:
            raise KeyError(f"Missing label columns: {missing_cols}")

        df = df.reset_index(drop=True)
        self.df = df
        self.eye_ids = df["Eye ID"].astype(str).tolist()

        labels = []
        masks = []
        for col in self.label_columns:
            raw = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(raw)
            if self.invalid_values:
                for value in self.invalid_values:
                    valid &= raw != value
            valid &= raw >= 0.0
            label = (raw >= 0.5).astype(np.float32)
            label[~valid] = 0.0
            labels.append(label)
            masks.append(valid.astype(np.float32))

        self.labels = np.stack(labels, axis=1)
        self.masks = np.stack(masks, axis=1)

    def __len__(self) -> int:
        return len(self.eye_ids)

    def _cached_path(self, eye_id: str) -> Path:
        return self.cache_dir / f"{eye_id}.{self.cache_format}"

    def __getitem__(self, idx: int):
        eye_id = self.eye_ids[idx]
        cached_path = self._cached_path(eye_id)
        if not cached_path.exists():
            raise FileNotFoundError(
                f"Missing cached image for {eye_id}. Run preprocess.py first: {cached_path}"
            )

        image = Image.open(cached_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        mask = torch.tensor(self.masks[idx], dtype=torch.float32)
        return image, label, mask, eye_id


def compute_multilabel_pos_weights(dataset: JustRAIGSMultiLabelDataset) -> torch.Tensor:
    valid = dataset.masks > 0.5
    positives = (dataset.labels >= 0.5) & valid
    negatives = valid & (~positives)

    pos_counts = positives.sum(axis=0).astype(np.float32)
    neg_counts = negatives.sum(axis=0).astype(np.float32)

    pos_weights = np.ones_like(pos_counts, dtype=np.float32)
    nonzero = pos_counts > 0.0
    pos_weights[nonzero] = neg_counts[nonzero] / pos_counts[nonzero]
    return torch.tensor(pos_weights, dtype=torch.float32)


class BalancedEpochSampler(Sampler[int]):
    def __init__(self, labels: Iterable[int], seed: int = 42) -> None:
        self.labels = np.array(list(labels))
        self.pos_indices = np.where(self.labels == 1)[0]
        self.neg_indices = np.where(self.labels == 0)[0]
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterable[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        pos = self.pos_indices
        neg = self.neg_indices
        if len(pos) == 0 or len(neg) == 0:
            indices = np.arange(len(self.labels))
            rng.shuffle(indices)
            return iter(indices.tolist())

        replace = len(neg) < len(pos)
        neg_sample = rng.choice(neg, size=len(pos), replace=replace)
        indices = np.concatenate([pos, neg_sample])
        rng.shuffle(indices)
        return iter(indices.tolist())

    def __len__(self) -> int:
        return len(self.pos_indices) * 2


def build_transforms(
    mean: List[float],
    std: List[float],
    train: bool,
    hflip_p: float,
    vflip_p: float,
    resize_size: int | None,
    augment_cfg: dict,
):
    transform_list = []
    if resize_size is not None and resize_size > 0:
        transform_list.append(transforms.Resize((resize_size, resize_size)))
    if train:
        transform_list.append(transforms.RandomHorizontalFlip(p=hflip_p))
        transform_list.append(transforms.RandomVerticalFlip(p=vflip_p))
        affine = transforms.RandomAffine(
            degrees=augment_cfg.get("affine_degrees", 45),
            translate=tuple(augment_cfg.get("affine_translate", [0.05, 0.05])),
            scale=tuple(augment_cfg.get("affine_scale", [0.95, 1.05])),
        )
        transform_list.append(
            transforms.RandomApply([affine], p=augment_cfg.get("affine_p", 0.5))
        )
        jitter = transforms.ColorJitter(
            brightness=augment_cfg.get("jitter_brightness", 0.15),
            contrast=augment_cfg.get("jitter_contrast", 0.15),
            saturation=augment_cfg.get("jitter_saturation", 0.15),
            hue=augment_cfg.get("jitter_hue", 0.02),
        )
        transform_list.append(
            transforms.RandomApply([jitter], p=augment_cfg.get("jitter_p", 0.5))
        )
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(transform_list)


def build_dataloaders(cfg: dict, model_type: str) -> tuple:
    splits = cfg["splits"]
    paths = cfg["paths"]
    dataset_cfg = cfg["dataset"]
    augment_cfg = cfg.get("augment", {})
    train_cfg = cfg["train"][model_type]

    resize_size = train_cfg.get("image_size", dataset_cfg["image_size"])

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = build_transforms(
        mean,
        std,
        train=True,
        hflip_p=augment_cfg.get("hflip_p", 0.5),
        vflip_p=augment_cfg.get("vflip_p", 0.5),
        resize_size=resize_size,
        augment_cfg=augment_cfg,
    )
    eval_transform = build_transforms(
        mean,
        std,
        train=False,
        hflip_p=0.0,
        vflip_p=0.0,
        resize_size=resize_size,
        augment_cfg=augment_cfg,
    )

    train_dataset = JustRAIGSDataset(
        splits["train_csv"],
        paths["cache_dir"],
        dataset_cfg.get("cache_format", "jpg"),
        transform=train_transform,
    )
    val_dataset = JustRAIGSDataset(
        splits["val_csv"],
        paths["cache_dir"],
        dataset_cfg.get("cache_format", "jpg"),
        transform=eval_transform,
    )
    test_dataset = JustRAIGSDataset(
        splits["test_csv"],
        paths["cache_dir"],
        dataset_cfg.get("cache_format", "jpg"),
        transform=eval_transform,
    )

    global _PIN_MEMORY_WARNING_EMITTED
    num_workers = train_cfg.get("num_workers", 4)
    requested_pin_memory = bool(train_cfg.get("pin_memory", torch.cuda.is_available()))
    pin_memory = requested_pin_memory and torch.cuda.is_available()
    if requested_pin_memory and not torch.cuda.is_available() and not _PIN_MEMORY_WARNING_EMITTED:
        print("pin_memory requested but CUDA is not available. Disabling pin_memory.")
        _PIN_MEMORY_WARNING_EMITTED = True
    prefetch_factor = train_cfg.get("prefetch_factor", 2)
    worker_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers and int(num_workers) > 0:
        worker_kwargs["prefetch_factor"] = int(prefetch_factor)

    use_balanced_sampler = bool(train_cfg.get("use_balanced_sampler", True))
    balance_mode = str(train_cfg.get("balance_mode", "epoch")).lower()
    batch_size = train_cfg["batch_size"]

    if use_balanced_sampler and balance_mode == "batch":
        batch_sampler = BalancedBatchSampler(
            train_dataset,
            batch_size=batch_size,
            seed=train_cfg.get("seed", 42),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            **worker_kwargs,
        )
    elif use_balanced_sampler:
        sampler = BalancedEpochSampler(train_dataset.labels, seed=train_cfg.get("seed", 42))
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            **worker_kwargs,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            **worker_kwargs,
        )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        **worker_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        **worker_kwargs,
    )

    return train_loader, val_loader, test_loader


def build_multilabel_dataloaders(cfg: dict) -> tuple:
    splits = cfg.get("splits_multilabel", {})
    if not splits:
        raise KeyError("splits_multilabel is missing from config.")

    paths = cfg["paths"]
    dataset_cfg = cfg["dataset"]
    augment_cfg = cfg.get("augment", {})
    train_cfg = cfg["train"]["vit_multilabel"]
    multilabel_cfg = cfg.get("multilabel", {})

    resize_size = train_cfg.get("image_size", dataset_cfg["image_size"])
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = build_transforms(
        mean,
        std,
        train=True,
        hflip_p=augment_cfg.get("hflip_p", 0.5),
        vflip_p=augment_cfg.get("vflip_p", 0.5),
        resize_size=resize_size,
        augment_cfg=augment_cfg,
    )
    eval_transform = build_transforms(
        mean,
        std,
        train=False,
        hflip_p=0.0,
        vflip_p=0.0,
        resize_size=resize_size,
        augment_cfg=augment_cfg,
    )

    label_columns = multilabel_cfg.get("label_columns")
    if not label_columns:
        raise KeyError("multilabel.label_columns is missing from config.")

    invalid_values = multilabel_cfg.get("invalid_values", [])
    filter_rg_only = bool(multilabel_cfg.get("filter_rg_only", True))

    train_dataset = JustRAIGSMultiLabelDataset(
        splits["train_csv"],
        paths["cache_dir"],
        dataset_cfg.get("cache_format", "jpg"),
        label_columns=label_columns,
        transform=train_transform,
        filter_rg_only=filter_rg_only,
        invalid_values=invalid_values,
    )
    val_dataset = JustRAIGSMultiLabelDataset(
        splits["val_csv"],
        paths["cache_dir"],
        dataset_cfg.get("cache_format", "jpg"),
        label_columns=label_columns,
        transform=eval_transform,
        filter_rg_only=filter_rg_only,
        invalid_values=invalid_values,
    )
    test_dataset = JustRAIGSMultiLabelDataset(
        splits["test_csv"],
        paths["cache_dir"],
        dataset_cfg.get("cache_format", "jpg"),
        label_columns=label_columns,
        transform=eval_transform,
        filter_rg_only=filter_rg_only,
        invalid_values=invalid_values,
    )

    pos_weight_enabled = bool(train_cfg.get("pos_weight", {}).get("enabled", False))
    pos_weights = compute_multilabel_pos_weights(train_dataset) if pos_weight_enabled else None

    global _PIN_MEMORY_WARNING_EMITTED
    num_workers = train_cfg.get("num_workers", 4)
    requested_pin_memory = bool(train_cfg.get("pin_memory", torch.cuda.is_available()))
    pin_memory = requested_pin_memory and torch.cuda.is_available()
    if requested_pin_memory and not torch.cuda.is_available() and not _PIN_MEMORY_WARNING_EMITTED:
        print("pin_memory requested but CUDA is not available. Disabling pin_memory.")
        _PIN_MEMORY_WARNING_EMITTED = True
    prefetch_factor = train_cfg.get("prefetch_factor", 2)
    worker_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers and int(num_workers) > 0:
        worker_kwargs["prefetch_factor"] = int(prefetch_factor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        **worker_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        **worker_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        **worker_kwargs,
    )

    return train_loader, val_loader, test_loader, pos_weights


class SymptomBinaryDataset(Dataset):
    """Binary dataset for a single symptom (target_SYMPTOM column)."""
    def __init__(
        self,
        csv_path: str,
        cache_dir: str,
        cache_format: str,
        symptom: str,
        transform: transforms.Compose | None = None,
        filter_rg_only: bool = True,
        invalid_values: Iterable[float] | None = None,
    ) -> None:
        self.csv_path = csv_path
        self.cache_dir = Path(cache_dir)
        ensure_dir(str(self.cache_dir))
        self.cache_format = cache_format
        self.transform = transform
        self.symptom = symptom
        self.invalid_values = set(invalid_values or [])

        df = pd.read_csv(csv_path)
        df = df.copy()
        if filter_rg_only:
            if "target_main" in df.columns:
                df = df[df["target_main"] == 1]
            elif "Final Label" in df.columns:
                df = df[df["Final Label"].astype(str).str.upper() == "RG"]

        label_col = f"target_{symptom}"
        if label_col not in df.columns:
            raise KeyError(f"Missing label column: {label_col}")

        raw = pd.to_numeric(df[label_col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(raw)
        if self.invalid_values:
            for value in self.invalid_values:
                valid &= raw != value
        valid &= raw >= 0.0

        # Keep only eyes with a known symptom label (matches preprocess_symptom).
        df = df.loc[valid].reset_index(drop=True)
        raw = raw[valid]
        label = (raw >= 0.5).astype(np.float32)

        self.df = df
        self.eye_ids = df["Eye ID"].astype(str).tolist()
        self.labels = label
        self.masks = np.ones(len(label), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.eye_ids)

    def _cached_path(self, eye_id: str) -> Path:
        return self.cache_dir / f"{eye_id}.{self.cache_format}"

    def __getitem__(self, idx: int):
        eye_id = self.eye_ids[idx]
        cached_path = self._cached_path(eye_id)
        if not cached_path.exists():
            raise FileNotFoundError(
                f"Missing cached image for {eye_id}. Run preprocess.py first: {cached_path}"
            )

        image = Image.open(cached_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label, eye_id


class BalancedBatchSampler(Sampler):
    """Sampler that yields batches with balanced positive/negative samples (50/50)."""
    def __init__(self, dataset, batch_size: int, seed: int = 42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

        # Identify positive and negative indices
        # np.asarray handles both list and numpy array labels
        labels = np.asarray(dataset.labels, dtype=np.float32)
        self.pos_indices = np.where(labels > 0.5)[0]
        self.neg_indices = np.where(labels <= 0.5)[0]

        # Ensure we have enough samples for balanced batches
        if len(self.pos_indices) == 0 or len(self.neg_indices) == 0:
            raise ValueError(
                f"Cannot create balanced batches: {len(self.pos_indices)} positives, "
                f"{len(self.neg_indices)} negatives"
            )

    def set_epoch(self, epoch: int) -> None:
        """Set epoch for reproducible shuffling across workers."""
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)

        # Shuffle indices
        pos_shuffled = rng.permutation(self.pos_indices)
        neg_shuffled = rng.permutation(self.neg_indices)

        # Number of samples per class per batch
        samples_per_class = self.batch_size // 2

        # Generate batches
        num_batches = min(
            (len(pos_shuffled) + samples_per_class - 1) // samples_per_class,
            (len(neg_shuffled) + samples_per_class - 1) // samples_per_class,
        )

        for batch_idx in range(num_batches):
            start_pos = batch_idx * samples_per_class
            end_pos = min(start_pos + samples_per_class, len(pos_shuffled))
            start_neg = batch_idx * samples_per_class
            end_neg = min(start_neg + samples_per_class, len(neg_shuffled))

            batch_pos = pos_shuffled[start_pos:end_pos].tolist()
            batch_neg = neg_shuffled[start_neg:end_neg].tolist()

            # Combine and shuffle
            batch = batch_pos + batch_neg
            rng.shuffle(batch)
            yield batch

    def __len__(self):
        samples_per_class = self.batch_size // 2
        return min(
            (len(self.pos_indices) + samples_per_class - 1) // samples_per_class,
            (len(self.neg_indices) + samples_per_class - 1) // samples_per_class,
        )


def _merge_dicts(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_dicts(result[key], value)
        else:
            result[key] = value
    return result


def build_symptom_dataloaders(cfg: dict, symptom: str) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build dataloaders for a single symptom (binary classification)."""
    from vit_multilabel_utils import resolve_symptom_cfg, resolve_symptom_cache_dir

    splits = cfg.get("splits_multilabel", {})
    if not splits:
        raise KeyError("splits_multilabel is missing from config.")

    paths = cfg["paths"]
    dataset_cfg = cfg["dataset"]
    augment_cfg = cfg.get("augment", {})
    train_cfg = cfg["train"]["vit_multilabel"]
    multilabel_cfg = cfg.get("multilabel", {})

    symptom_key = symptom.strip().upper()
    symptom_full_cfg = resolve_symptom_cfg(cfg, symptom_key)
    symptom_augment_overrides = symptom_full_cfg.get("augment", {})
    augment_cfg_merged = _merge_dicts(augment_cfg, symptom_augment_overrides)

    cache_dir = resolve_symptom_cache_dir(cfg, symptom_full_cfg, symptom_key)
    resize_size = int(
        symptom_full_cfg.get("image_size", train_cfg.get("image_size", dataset_cfg["image_size"]))
    )
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = build_transforms(
        mean,
        std,
        train=True,
        hflip_p=augment_cfg_merged.get("hflip_p", 0.5),
        vflip_p=augment_cfg_merged.get("vflip_p", 0.5),
        resize_size=resize_size,
        augment_cfg=augment_cfg_merged,
    )
    eval_transform = build_transforms(
        mean,
        std,
        train=False,
        hflip_p=0.0,
        vflip_p=0.0,
        resize_size=resize_size,
        augment_cfg=augment_cfg_merged,
    )

    invalid_values = multilabel_cfg.get("invalid_values", [])
    filter_rg_only = bool(multilabel_cfg.get("filter_rg_only", True))

    train_dataset = SymptomBinaryDataset(
        splits["train_csv"],
        cache_dir,
        dataset_cfg.get("cache_format", "jpg"),
        symptom=symptom_key,
        transform=train_transform,
        filter_rg_only=filter_rg_only,
        invalid_values=invalid_values,
    )
    val_dataset = SymptomBinaryDataset(
        splits["val_csv"],
        cache_dir,
        dataset_cfg.get("cache_format", "jpg"),
        symptom=symptom_key,
        transform=eval_transform,
        filter_rg_only=filter_rg_only,
        invalid_values=invalid_values,
    )
    test_dataset = SymptomBinaryDataset(
        splits["test_csv"],
        cache_dir,
        dataset_cfg.get("cache_format", "jpg"),
        symptom=symptom_key,
        transform=eval_transform,
        filter_rg_only=filter_rg_only,
        invalid_values=invalid_values,
    )

    global _PIN_MEMORY_WARNING_EMITTED
    num_workers = int(symptom_full_cfg.get("num_workers", train_cfg.get("num_workers", 4)))
    requested_pin_memory = bool(train_cfg.get("pin_memory", torch.cuda.is_available()))
    pin_memory = requested_pin_memory and torch.cuda.is_available()
    if requested_pin_memory and not torch.cuda.is_available() and not _PIN_MEMORY_WARNING_EMITTED:
        print("pin_memory requested but CUDA is not available. Disabling pin_memory.")
        _PIN_MEMORY_WARNING_EMITTED = True
    prefetch_factor = train_cfg.get("prefetch_factor", 2)
    worker_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers and int(num_workers) > 0:
        worker_kwargs["prefetch_factor"] = int(prefetch_factor)

    use_balanced_sampler = bool(symptom_full_cfg.get("use_balanced_sampler", True))
    balance_mode = str(symptom_full_cfg.get("balance_mode", "batch")).lower()
    batch_size = int(symptom_full_cfg.get("batch_size", train_cfg["batch_size"]))

    if use_balanced_sampler and balance_mode == "epoch":
        epoch_labels = (train_dataset.labels >= 0.5).astype(int).tolist()
        sampler = BalancedEpochSampler(
            epoch_labels,
            seed=int(symptom_full_cfg.get("seed", 42)),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            **worker_kwargs,
        )
    elif use_balanced_sampler:
        batch_sampler = BalancedBatchSampler(
            train_dataset,
            batch_size=batch_size,
            seed=int(symptom_full_cfg.get("seed", 42)),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            **worker_kwargs,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            **worker_kwargs,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        **worker_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        **worker_kwargs,
    )

    return train_loader, val_loader, test_loader
