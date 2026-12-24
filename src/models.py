from __future__ import annotations

from pathlib import Path

import timm
import torch




def load_backbone_from_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
) -> None:
    """Load backbone weights from a pretrained binary glaucoma checkpoint.

    The classification head keys (``head.*``) present in the binary model are
    excluded so they do not overwrite the freshly reset classifier.  All other
    keys are loaded with ``strict=False``, which means the GP bottleneck layers
    (absent in the binary checkpoint) are silently skipped.

    Parameters
    ----------
    model:
        A timm model *before* ``reset_classifier(0)`` is called, so that its
        current key names match those stored in the checkpoint.
    checkpoint_path:
        Path to ``best_model.pt`` from the binary glaucoma training run.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Binary glaucoma checkpoint not found: {checkpoint_path}\n"
            "Set backbone_init: pretrained in configs.yaml to use ImageNet weights instead."
        )

    raw = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    # Support both bare state_dicts and wrapped dicts ({"model_state": ...})
    state_dict: dict[str, torch.Tensor] = (
        raw["model_state"] if isinstance(raw, dict) and "model_state" in raw else raw
    )

    # Filter out classification head keys — they will be replaced by the GP head
    HEAD_PREFIXES = ("head.", "classifier.", "fc.")
    backbone_state = {
        k: v for k, v in state_dict.items()
        if not any(k.startswith(p) for p in HEAD_PREFIXES)
    }

    missing, unexpected = model.load_state_dict(backbone_state, strict=False)

    # Keys in backbone_state that the model didn't recognise are unexpected
    n_loaded = len(backbone_state) - len(unexpected)
    print(
        f"  Backbone loaded from checkpoint: {n_loaded}/{len(backbone_state)} keys matched "
        f"({len(missing)} missing in ckpt, {len(unexpected)} unexpected)."
    )


def build_model(model_type: str, cfg: dict) -> torch.nn.Module:
    model_cfg = cfg["model"]
    if model_type == "cnn":
        model_name = model_cfg["cnn_name"]
    elif model_type == "vit":
        model_name = model_cfg["vit_name"]
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = timm.create_model(
        model_name,
        pretrained=model_cfg.get("pretrained", True),
        num_classes=1,
    )
    return model


def get_backbone_feature_dim(model: torch.nn.Module) -> int:
    """Return the backbone feature dimension before the classification head."""
    if hasattr(model, "num_features"):
        return int(model.num_features)
    if hasattr(model, "head") and hasattr(model.head, "in_features"):
        return int(model.head.in_features)
    if hasattr(model, "classifier") and hasattr(model.classifier, "in_features"):
        return int(model.classifier.in_features)
    if hasattr(model, "fc") and hasattr(model.fc, "in_features"):
        return int(model.fc.in_features)
    raise AttributeError(
        "Cannot determine backbone feature dimension. "
        "Model does not expose num_features, head.in_features, classifier.in_features or fc.in_features."
    )


def _classifier_params(model: torch.nn.Module) -> set[torch.nn.Parameter]:
    params: set[torch.nn.Parameter] = set()
    if hasattr(model, "get_classifier"):
        clf = model.get_classifier()
        if isinstance(clf, torch.nn.Module):
            params.update(clf.parameters(recurse=True))

    for attr in ("head", "classifier", "fc"):
        if hasattr(model, attr):
            mod = getattr(model, attr)
            if isinstance(mod, torch.nn.Module):
                params.update(mod.parameters(recurse=True))
    return params


def set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> None:
    if trainable:
        for param in model.parameters():
            param.requires_grad = True
        return

    for param in model.parameters():
        param.requires_grad = False

    head_params = _classifier_params(model)
    if head_params:
        for param in head_params:
            param.requires_grad = True
    else:
        for param in model.parameters():
            param.requires_grad = True
