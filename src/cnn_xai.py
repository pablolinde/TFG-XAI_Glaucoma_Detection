from __future__ import annotations

from pathlib import Path

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import cv2
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

from models import build_model
from utils import ensure_dir, get_device, load_config, resolve_run_dir


def _prepare_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    tensor = transform(Image.fromarray(img_rgb)).unsqueeze(0)
    return tensor


def _extract_binary_logit(model_output: torch.Tensor) -> torch.Tensor:
    if model_output.ndim == 2 and model_output.shape[1] == 1:
        return model_output[:, 0]
    if model_output.ndim == 1:
        return model_output
    raise RuntimeError(f"Unsupported model output shape for binary target: {tuple(model_output.shape)}")


class _BinaryLogitTarget:
    def __init__(self, target_label: int) -> None:
        self.target_label = int(target_label)

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        logit = _extract_binary_logit(model_output)
        return logit if self.target_label == 1 else -logit


def _predict_binary_label(model: torch.nn.Module, tensor: torch.Tensor, threshold: float) -> int:
    with torch.no_grad():
        output = model(tensor)
        logit = _extract_binary_logit(output)
        prob = torch.sigmoid(logit)
    return int((prob[0] >= float(threshold)).item())


def _normalize_stage_choice(raw: str | None) -> str:
    if raw is None:
        return "last"
    value = str(raw).strip().lower()
    aliases = {
        "last": "last",
        "ultimo": "last",
        "último": "last",
        "penultimate": "penultimate",
        "penultimo": "penultimate",
        "penúltimo": "penultimate",
    }
    return aliases.get(value, "last")


def _get_cnn_stage_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    if hasattr(model, "blocks") and hasattr(model.blocks, "__len__") and len(model.blocks) > 0:
        return list(model.blocks)
    if hasattr(model, "features"):
        features = getattr(model, "features")
        if hasattr(features, "__len__") and len(features) > 0:
            return list(features)
    return []


def _get_cnn_target_layers(model: torch.nn.Module, stage_choice: str = "last"):
    stages = _get_cnn_stage_modules(model)
    choice = _normalize_stage_choice(stage_choice)
    if stages:
        if choice == "penultimate" and len(stages) >= 2:
            return [stages[-2]]
        return [stages[-1]]

    if hasattr(model, "conv_head"):
        return [model.conv_head]
    for module in reversed(list(model.modules())):
        if isinstance(module, torch.nn.Conv2d):
            return [module]
    return [model]


def _cnn_gradcam(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    target_label: int,
    stage_choice: str = "last",
) -> np.ndarray:
    target_layers = _get_cnn_target_layers(model, stage_choice=stage_choice)
    cam = GradCAM(
        model=model,
        target_layers=target_layers,
    )
    targets = [_BinaryLogitTarget(target_label)]
    grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]
    grayscale_cam = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min() + 1e-8)
    return grayscale_cam


def _load_cached_image(cfg: dict, eye_id: str) -> np.ndarray:
    cache_dir = Path(cfg["paths"]["cache_dir"])
    cache_format = cfg["dataset"].get("cache_format", "jpg")
    cache_path = cache_dir / f"{eye_id}.{cache_format}"
    if not cache_path.exists():
        raise FileNotFoundError(f"Cached image not found: {cache_path}")
    image = Image.open(cache_path).convert("RGB")
    return np.array(image)


def _select_examples(df: pd.DataFrame, rng: np.random.Generator, pred_col: str = "y_pred") -> dict:
    categories = {
        "tp": (df["y_true"] == 1) & (df[pred_col] == 1),
        "tn": (df["y_true"] == 0) & (df[pred_col] == 0),
        "fp": (df["y_true"] == 0) & (df[pred_col] == 1),
        "fn": (df["y_true"] == 1) & (df[pred_col] == 0),
    }
    selected = {}
    for key, mask in categories.items():
        subset = df[mask]
        if subset.empty:
            selected[key] = None
            continue

        row = subset.sample(n=1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]
        selected[key] = row
    return selected


def run_xai(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    image_path = cfg["xai"].get("image_path", "")
    xai_cfg = cfg.get("xai", {})
    stage_cfg = xai_cfg.get("gradcam_stage", {})
    cnn_stage_choice = _normalize_stage_choice(stage_cfg.get("cnn", "last"))

    device = get_device()
    current_type = "cnn"
    train_cfg = cfg["train"][current_type]
    model_size = int(train_cfg.get("image_size", cfg["dataset"]["image_size"]))

    model = build_model(current_type, cfg).to(device)
    runs_cfg = cfg.get("runs", {})
    run_id = runs_cfg.get(current_type) or runs_cfg.get("default")
    run_dir = resolve_run_dir(cfg["paths"]["results_dir"], current_type, run_id)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found for {current_type}: {run_dir}")

    checkpoint_path = run_dir / "best_model.pt"
    meta_path = run_dir / "best_meta.json"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for {current_type}: {checkpoint_path}")

    best_threshold = 0.5
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        best_threshold = meta.get("best_threshold", best_threshold)

    try:
        state_dict = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
        if isinstance(state_dict, dict) and "model_state" in state_dict:
            state_dict = state_dict["model_state"]
    except Exception:
        print("Legacy checkpoint format detected. Consider retraining to regenerate weights-only checkpoint.")
        legacy = torch.load(str(checkpoint_path), map_location=device)
        state_dict = legacy.get("model_state", legacy)
        best_threshold = legacy.get("best_threshold", best_threshold)

    model.load_state_dict(state_dict)
    model.eval()

    pred_path = run_dir / "test_predictions.csv"
    if not pred_path.exists() and not image_path:
        raise FileNotFoundError(f"Missing test predictions: {pred_path}")

    model_out_dir = run_dir / "plots" / "xai"
    ensure_dir(str(model_out_dir))

    rng = np.random.default_rng()
    if image_path:
        eye_id = Path(image_path).stem
        img_rgb = _load_cached_image(cfg, eye_id)
        selected = {"custom": pd.Series({"eye_id": eye_id})}
    else:
        pred_df = pd.read_csv(pred_path)
        if "y_pred" not in pred_df.columns:
            pred_df["y_pred"] = (pred_df["y_prob"] >= best_threshold).astype(int)
        # Prefer SE@95SP predictions as reference when available
        ref_pred_col = "y_pred_se_at_95sp" if "y_pred_se_at_95sp" in pred_df.columns else "y_pred"
        selected = _select_examples(pred_df, rng, pred_col=ref_pred_col)

    for label, row in selected.items():
        if row is None:
            print(f"No samples for {current_type} - {label} in test set.")
            continue

        if label == "custom":
            eye_id = row["eye_id"]
        else:
            eye_id = str(row["eye_id"])

        img_rgb = _load_cached_image(cfg, eye_id)
        if img_rgb.shape[0] != model_size or img_rgb.shape[1] != model_size:
            model_img = cv2.resize(img_rgb, (model_size, model_size), interpolation=cv2.INTER_CUBIC)
        else:
            model_img = img_rgb

        tensor = _prepare_tensor(model_img).to(device)
        # Use SE@95SP reference prediction when available; otherwise fall back to y_pred or model
        if label != "custom":
            if "y_pred_se_at_95sp" in row.index and pd.notna(row["y_pred_se_at_95sp"]):
                pred_label = int(row["y_pred_se_at_95sp"])
            elif "y_pred" in row and pd.notna(row["y_pred"]):
                pred_label = int(row["y_pred"])
            else:
                pred_label = _predict_binary_label(model, tensor, threshold=best_threshold)
        else:
            pred_label = _predict_binary_label(model, tensor, threshold=best_threshold)

        cam_map = _cnn_gradcam(model, tensor, target_label=pred_label, stage_choice=cnn_stage_choice)

        image_float = model_img.astype(np.float32) / 255.0
        cam_image = show_cam_on_image(image_float, cam_map, use_rgb=True)

        fig, axes = plt.subplots(1, 2, figsize=(7, 4))
        fig.suptitle(label.upper())
        axes[0].imshow(model_img)
        axes[0].set_title("Original")
        axes[0].axis("off")
        axes[1].imshow(cam_image)
        axes[1].set_title("Grad-CAM")
        axes[1].axis("off")
        fig.tight_layout()
        out_name = f"cnn_{label}_{eye_id}.png"
        fig.savefig(model_out_dir / out_name, dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    run_xai()
