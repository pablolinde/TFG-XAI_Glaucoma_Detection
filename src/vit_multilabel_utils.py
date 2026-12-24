from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, List

import numpy as np
import torch
import timm

from utils import load_config


SYMPTOM_NAMES = [
    "ANRS",
    "ANRI",
    "RNFLDS",
    "RNFLDI",
    "BCLVS",
    "BCLVI",
    "NVT",
    "DH",
    "LD",
    "LC",
]

LABEL_COLUMNS_DEFAULT = [f"target_{name}" for name in SYMPTOM_NAMES]


@dataclass
class FinetuneModules:
    trainable: List[torch.nn.Module]


def load_checkpoint_state_dict(checkpoint_path: Path, device: torch.device) -> dict:
    try:
        state_dict = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
        if isinstance(state_dict, dict) and "model_state" in state_dict:
            state_dict = state_dict["model_state"]
    except Exception:
        legacy = torch.load(str(checkpoint_path), map_location=device)
        state_dict = legacy.get("model_state", legacy)
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint at {checkpoint_path} did not contain a state_dict.")
    return state_dict


def get_multilabel_mode_cfg(cfg: dict) -> tuple[str, dict, dict]:
    train_cfg = cfg["train"]["vit_multilabel"]
    init_mode = str(train_cfg.get("init_mode", "binary")).lower()
    mode_cfg = train_cfg.get(init_mode, {})
    return init_mode, mode_cfg, train_cfg


def build_multilabel_model(cfg: dict, device: torch.device) -> torch.nn.Module:
    model_name = cfg["model"]["vit_name"]
    init_mode, mode_cfg, train_cfg = get_multilabel_mode_cfg(cfg)
    reg_cfg = mode_cfg.get("regularization", train_cfg.get("regularization", {}))

    num_classes = len(cfg.get("multilabel", {}).get("label_columns", LABEL_COLUMNS_DEFAULT))
    model = timm.create_model(
        model_name,
        pretrained=init_mode == "imagenet",
        num_classes=num_classes,
        drop_rate=float(reg_cfg.get("drop_rate", 0.3)),
        drop_path_rate=float(reg_cfg.get("drop_path_rate", 0.3)),
    )

    if init_mode == "binary":
        runs_cfg = cfg.get("runs", {})
        run_id = runs_cfg.get("vit") or runs_cfg.get("default")
        if not run_id:
            raise ValueError("runs.vit is required to load the binary ViT checkpoint.")

        weights_path = Path(cfg["paths"]["results_dir"]) / "vit" / run_id / "best_model.pt"
        state_dict = load_checkpoint_state_dict(weights_path, device)
        model_state = model.state_dict()
        filtered = {}
        for key, value in state_dict.items():
            if key not in model_state:
                continue
            if model_state[key].shape != value.shape:
                continue
            filtered[key] = value
        model.load_state_dict(filtered, strict=False)
    elif init_mode != "imagenet":
        raise ValueError(f"Unknown init_mode: {init_mode}")
    return model


def _find_classifier_module(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "get_classifier"):
        classifier = model.get_classifier()
        if isinstance(classifier, torch.nn.Module):
            return classifier

    for attr in ("head", "classifier", "fc"):
        if hasattr(model, attr):
            candidate = getattr(model, attr)
            if isinstance(candidate, torch.nn.Module):
                return candidate

    raise ValueError("Could not locate classifier module for ViT model.")


def _find_stage_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    if hasattr(model, "layers"):
        return list(model.layers)

    if hasattr(model, "stages"):
        return list(model.stages)

    stages = []
    for attr in ("stage1", "stage2", "stage3", "stage4", "layer1", "layer2", "layer3", "layer4"):
        if hasattr(model, attr):
            candidate = getattr(model, attr)
            if isinstance(candidate, torch.nn.Module):
                stages.append(candidate)
    if stages:
        return stages

    if hasattr(model, "blocks"):
        return list(model.blocks)

    raise ValueError("Could not locate stage modules for ViT model.")


def get_stage_module(model: torch.nn.Module, stage_index: int) -> torch.nn.Module:
    stages = _find_stage_modules(model)
    if stage_index == 0:
        raise ValueError("stage_index must be non-zero")
    idx = stage_index - 1 if stage_index > 0 else stage_index
    if idx < 0:
        idx = len(stages) + idx
    if idx < 0 or idx >= len(stages):
        raise ValueError(f"stage_index {stage_index} is out of range (1..{len(stages)})")
    return stages[idx]


def _find_last_stage_module(model: torch.nn.Module) -> torch.nn.Module:
    stages = _find_stage_modules(model)
    return stages[-1]


def configure_finetune_modules(model: torch.nn.Module) -> FinetuneModules:
    last_stage = _find_last_stage_module(model)
    classifier = _find_classifier_module(model)

    for param in model.parameters():
        param.requires_grad = False

    for module in (last_stage, classifier):
        for param in module.parameters():
            param.requires_grad = True

    return FinetuneModules(trainable=[last_stage, classifier])


def set_finetune_train_mode(model: torch.nn.Module, modules: FinetuneModules) -> None:
    model.eval()
    for module in modules.trainable:
        module.train()


def apply_task_arithmetic(
    output_dir: str | Path,
    lambda_weight: float = 0.4,
    label_names: Iterable[str] | None = None,
) -> Path:
    output_dir = Path(output_dir)
    avg_path = output_dir / "theta_best_avg.pt"
    if not avg_path.exists():
        raise FileNotFoundError(f"Missing macro checkpoint: {avg_path}")

    if label_names is None:
        meta_path = output_dir / "best_meta.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            label_names = meta.get("label_names", SYMPTOM_NAMES)
        else:
            label_names = SYMPTOM_NAMES

    state_avg = torch.load(str(avg_path), map_location="cpu")
    if not isinstance(state_avg, dict):
        raise ValueError("theta_best_avg.pt does not contain a state_dict.")

    aggregated = {k: torch.zeros_like(v) for k, v in state_avg.items()}
    for name in label_names:
        class_path = output_dir / f"theta_best_class_{name}.pt"
        if not class_path.exists():
            raise FileNotFoundError(f"Missing class checkpoint: {class_path}")
        state_cls = torch.load(str(class_path), map_location="cpu")
        if not isinstance(state_cls, dict):
            raise ValueError(f"theta_best_class_{name}.pt does not contain a state_dict.")
        for key, base_tensor in state_avg.items():
            if key not in state_cls:
                continue
            aggregated[key] += (state_cls[key] - base_tensor)

    state_final = {
        key: base_tensor + lambda_weight * aggregated[key]
        for key, base_tensor in state_avg.items()
    }

    out_name = f"theta_task_arithmetic_lambda{lambda_weight:g}.pt"
    out_path = output_dir / out_name
    torch.save(state_final, str(out_path))
    return out_path


class InferencePipeline:
    def __init__(self, glaucoma_threshold: float = 0.5, symptom_threshold: float = 0.5) -> None:
        self.glaucoma_threshold = glaucoma_threshold
        self.symptom_threshold = symptom_threshold

    def apply(self, glaucoma_prob: float, symptom_probs: Iterable[float]) -> np.ndarray:
        probs = np.asarray(list(symptom_probs), dtype=np.float32)
        preds = (probs >= self.symptom_threshold).astype(np.int32)
        if glaucoma_prob > self.glaucoma_threshold and preds.sum() == 0:
            preds[int(np.argmax(probs))] = 1
        return preds


def load_config_for_multilabel(config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    if not cfg.get("splits_multilabel"):
        raise KeyError("splits_multilabel is missing from config.")
    return cfg


def _deep_merge_dict(base: dict, override: dict) -> dict:
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def resolve_symptom_cfg(cfg: dict, symptom: str) -> dict:
    """Merge vit_multilabel.symptom_defaults with per-symptom overrides."""
    train_cfg = cfg["train"]["vit_multilabel"]
    symptom_key = symptom.strip().upper()
    symptom_defaults = train_cfg.get("symptom_defaults", {})
    symptom_overrides = train_cfg.get("symptoms", {}).get(symptom_key, {})
    result = _deep_merge_dict(symptom_defaults, symptom_overrides)
    result["symptom"] = symptom_key
    return result


def default_symptom_image_size(cfg: dict) -> int:
    train_cfg = cfg["train"]["vit_multilabel"]
    return int(train_cfg.get("image_size", cfg["dataset"]["image_size"]))


def resolve_symptom_cache_dir(cfg: dict, symptom_cfg: dict, symptom: str) -> str:
    """Return cache directory for a symptom run (shared 224 cache or symptom-specific)."""
    image_size = int(symptom_cfg.get("image_size", default_symptom_image_size(cfg)))
    if image_size == default_symptom_image_size(cfg):
        explicit = symptom_cfg.get("cache_dir")
        if explicit:
            return str(Path(explicit))
        return cfg["paths"]["cache_dir"]

    cache_root = Path(cfg["paths"].get("cache_root_dir", cfg["paths"]["cache_dir"]))
    cache_run = symptom_cfg.get("cache_run")
    if cache_run:
        candidate = cache_root / str(cache_run)
        if candidate.exists():
            return str(candidate)
        raise FileNotFoundError(
            f"Configured cache_run '{cache_run}' for symptom {symptom} does not exist under {cache_root}"
        )

    symptom_key = symptom.strip().upper()
    candidate = cache_root / f"symptom_{symptom_key}_{image_size}"
    return str(candidate)


def _load_binary_vit_weights(cfg: dict, device: torch.device) -> dict | None:
    runs_cfg = cfg.get("runs", {})
    run_id = runs_cfg.get("vit") or runs_cfg.get("default")
    if not run_id:
        vit_dir = Path(cfg["paths"]["results_dir"]) / "vit"
        latest_file = vit_dir / "latest.txt"
        if latest_file.exists():
            run_id = latest_file.read_text(encoding="utf-8").strip()
    if not run_id:
        return None

    checkpoint_path = Path(cfg["paths"]["results_dir"]) / "vit" / run_id / "best_model.pt"
    if not checkpoint_path.exists():
        member_0_path = Path(cfg["paths"]["results_dir"]) / "vit" / run_id / "member_0" / "best_model.pt"
        if member_0_path.exists():
            checkpoint_path = member_0_path
        else:
            return None
    print(f"Loading binary ViT checkpoint from {checkpoint_path}")
    return load_checkpoint_state_dict(checkpoint_path, device)


def build_symptom_model(cfg: dict, symptom_cfg: dict, device: torch.device) -> torch.nn.Module:
    """Build a single-symptom binary Swin-V2 classifier."""
    train_cfg = cfg["train"]["vit_multilabel"]
    model_cfg = cfg["model"]
    image_size = int(symptom_cfg.get("image_size", default_symptom_image_size(cfg)))
    default_size = default_symptom_image_size(cfg)

    init_mode = str(symptom_cfg.get("init_mode", train_cfg.get("init_mode", "binary"))).lower()
    if image_size != default_size:
        if init_mode == "binary":
            print(
                f"init_mode=binary is only supported at image_size={default_size}; "
                f"using imagenet weights for image_size={image_size}."
            )
        init_mode = "imagenet"

    reg_cfg = symptom_cfg.get("regularization", {})
    model_name = str(symptom_cfg.get("model_name", model_cfg.get("vit_name", "swinv2_cr_tiny_ns_224.sw_in1k")))
    create_kwargs = {
        "pretrained": init_mode == "imagenet" and bool(model_cfg.get("pretrained", True)),
        "num_classes": 1,
        "drop_rate": float(reg_cfg.get("drop_rate", 0.3)),
        "drop_path_rate": float(reg_cfg.get("drop_path_rate", 0.3)),
    }
    if image_size != default_size:
        create_kwargs["img_size"] = image_size

    model = timm.create_model(model_name, **create_kwargs)

    if init_mode == "binary":
        state_dict = _load_binary_vit_weights(cfg, device)
        if state_dict is not None:
            model_state = model.state_dict()
            filtered = {
                key: value
                for key, value in state_dict.items()
                if key in model_state and model_state[key].shape == value.shape
            }
            model.load_state_dict(filtered, strict=False)
    elif init_mode != "imagenet":
        raise ValueError(f"Unknown init_mode for symptom model: {init_mode}")

    return model


def get_symptom_finetune_policy(symptom_cfg: dict) -> tuple[str, int]:
    finetune_cfg = symptom_cfg.get("finetune", {})
    strategy = str(
        finetune_cfg.get("strategy", symptom_cfg.get("finetune_strategy", "full"))
    ).lower()
    freeze_epochs = int(
        finetune_cfg.get(
            "freeze_backbone_epochs",
            symptom_cfg.get("freeze_backbone_epochs", 2),
        )
    )
    return strategy, freeze_epochs


def prepare_symptom_model_for_epoch(
    model: torch.nn.Module,
    finetune_modules: FinetuneModules | None,
    symptom_cfg: dict,
    epoch: int,
) -> FinetuneModules | None:
    """Apply freeze / partial-unfreeze policy before each training epoch."""
    from models import set_backbone_trainable

    strategy, freeze_epochs = get_symptom_finetune_policy(symptom_cfg)
    if strategy in {"last_stage_head", "last_stage", "partial"}:
        if finetune_modules is None:
            finetune_modules = configure_finetune_modules(model)
        set_finetune_train_mode(model, finetune_modules)
        return finetune_modules

    set_backbone_trainable(model, epoch >= freeze_epochs)
    model.train()
    return finetune_modules


def init_symptom_model_training(model: torch.nn.Module, symptom_cfg: dict) -> FinetuneModules | None:
    """Set initial requires_grad state according to finetune strategy."""
    from models import set_backbone_trainable

    strategy, freeze_epochs = get_symptom_finetune_policy(symptom_cfg)
    if strategy in {"last_stage_head", "last_stage", "partial"}:
        return configure_finetune_modules(model)

    set_backbone_trainable(model, freeze_epochs <= 0)
    return None
