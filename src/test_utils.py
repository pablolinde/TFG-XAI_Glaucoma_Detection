from __future__ import annotations

from pathlib import Path
from typing import Dict

import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import build_dataloaders
from metrics import (
    compute_metrics,
    find_best_f1_threshold,
    find_best_f2_threshold,
    sensitivity_at_95_specificity,
)
from models import build_model
from utils import ensure_dir, get_device, load_config, resolve_run_dir, save_json


def _collect_probs_and_labels(model: torch.nn.Module, loader, device: torch.device):
    probs = []
    labels = []
    eye_ids = []
    with torch.no_grad():
        for images, batch_labels, batch_eye_ids in tqdm(loader, desc="infer", leave=False):
            images = images.to(device)
            logits = model(images).squeeze(1)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(batch_labels.numpy())
            eye_ids.extend(batch_eye_ids)

    return np.concatenate(probs), np.concatenate(labels), eye_ids


def test_model(model_type: str, config_path: str | None = None) -> Dict[str, float]:
    cfg = load_config(config_path)
    device = get_device()

    # --- Uncertainty dispatcher (vit only) ---
    if model_type == "vit":
        unc_mode = cfg["train"]["vit"].get("uncertainty", {}).get("mode", "none").lower()
        if unc_mode == "ensemble":
            from uncertainty import test_ensemble
            return test_ensemble(config_path)
        elif unc_mode == "svgp":
            from uncertainty import test_svgp
            return test_svgp(config_path)

    _train_loader, val_loader, test_loader = build_dataloaders(cfg, model_type)
    model = build_model(model_type, cfg).to(device)

    runs_cfg = cfg.get("runs", {})
    run_id = runs_cfg.get(model_type) or runs_cfg.get("default")
    output_dir = resolve_run_dir(cfg["paths"]["results_dir"], model_type, run_id)
    if not output_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {output_dir}")
    ensure_dir(str(output_dir))

    checkpoint_path = output_dir / "best_model.pt"
    meta_path = output_dir / "best_meta.json"
    meta_exists = meta_path.exists()
    standard_threshold = 0.5
    best_threshold_f1 = None
    best_threshold_f2 = None
    best_threshold_se_at_95sp = None

    if meta_exists:
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        best_threshold_f1 = meta.get("best_threshold_f1")
        best_threshold_f2 = meta.get("best_threshold_f2")
        best_threshold_se_at_95sp = meta.get("best_threshold_se_at_95sp")
    else:
        meta = {}

    # Backward compatibility with old metadata key.
    legacy_best_threshold = meta.get("best_threshold")
    if best_threshold_f1 is None and legacy_best_threshold is not None:
        best_threshold_f1 = legacy_best_threshold

    try:
        state_dict = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
        if isinstance(state_dict, dict) and "model_state" in state_dict:
            state_dict = state_dict["model_state"]
    except Exception:
        print("Legacy checkpoint format detected. Consider retraining to regenerate weights-only checkpoint.")
        legacy = torch.load(str(checkpoint_path), map_location=device)
        state_dict = legacy.get("model_state", legacy)
        legacy_best_threshold = legacy.get("best_threshold", legacy_best_threshold)
        best_threshold_f1 = legacy.get("best_threshold_f1", legacy_best_threshold)
        best_threshold_f2 = legacy.get("best_threshold_f2")
        best_threshold_se_at_95sp = legacy.get("best_threshold_se_at_95sp")

    model.load_state_dict(state_dict)

    model.eval()

    val_y_prob = None
    val_y_true = None
    val_eye_ids = None
    if best_threshold_f1 is None or best_threshold_f2 is None or best_threshold_se_at_95sp is None:
        val_y_prob, val_y_true, val_eye_ids = _collect_probs_and_labels(model, val_loader, device)

    if best_threshold_f1 is None:
        best_threshold_f1, _ = find_best_f1_threshold(val_y_true, val_y_prob)

    if best_threshold_f2 is None:
        best_threshold_f2, _ = find_best_f2_threshold(val_y_true, val_y_prob)

    if best_threshold_se_at_95sp is None:
        best_threshold_se_at_95sp = float(
            sensitivity_at_95_specificity(
                val_y_true,
                val_y_prob,
                min_specificity=cfg["eval"]["min_specificity"],
            )["threshold"]
        )

    # Validation metrics and predictions use exactly the same four thresholds as test.
    if val_y_prob is None or val_y_true is None or val_eye_ids is None:
        val_y_prob, val_y_true, val_eye_ids = _collect_probs_and_labels(model, val_loader, device)

    val_metrics_standard = compute_metrics(val_y_true, val_y_prob, standard_threshold)
    val_metrics_f1 = compute_metrics(val_y_true, val_y_prob, best_threshold_f1)
    val_metrics_f2 = compute_metrics(val_y_true, val_y_prob, best_threshold_f2)
    val_metrics_se_at_95sp = compute_metrics(val_y_true, val_y_prob, best_threshold_se_at_95sp)
    val_se_recall = float(val_metrics_se_at_95sp["recall"])
    val_se_specificity = float(
        val_metrics_se_at_95sp["tn"]
        / max(1, val_metrics_se_at_95sp["tn"] + val_metrics_se_at_95sp["fp"])
    )

    val_metrics = {
        "standard_threshold": {
            "threshold": float(standard_threshold),
            "metrics": val_metrics_standard,
        },
        "f1_optimization": {
            "threshold": float(best_threshold_f1),
            "metrics": val_metrics_f1,
        },
        "f2_optimization": {
            "threshold": float(best_threshold_f2),
            "metrics": val_metrics_f2,
        },
        "clinical_95sp": {
            "threshold": float(best_threshold_se_at_95sp),
            "se_at_95sp": val_se_recall,
            "specificity": val_se_specificity,
            "metrics": val_metrics_se_at_95sp,
        },
    }

    y_prob, y_true, eye_ids = _collect_probs_and_labels(model, test_loader, device)

    # Compute metrics for F1 and F2 using saved/selected thresholds
    metrics_f1 = compute_metrics(y_true, y_prob, best_threshold_f1)
    metrics_f2 = compute_metrics(y_true, y_prob, best_threshold_f2)

    # Compute SE@95SP threshold based on probabilities (this is the clinical threshold)
    se_threshold = float(best_threshold_se_at_95sp)
    metrics_se_at_95sp = compute_metrics(y_true, y_prob, se_threshold)
    se_recall = float(metrics_se_at_95sp["recall"])
    se_specificity = float(
        metrics_se_at_95sp["tn"] / max(1, metrics_se_at_95sp["tn"] + metrics_se_at_95sp["fp"])
    )

    # Build hierarchical metrics JSON to avoid redundancy
    metrics = {
        "standard_threshold": {
            "threshold": float(standard_threshold),
            "metrics": compute_metrics(y_true, y_prob, standard_threshold),
        },
        "f1_optimization": {
            "threshold": float(best_threshold_f1),
            "metrics": metrics_f1,
        },
        "f2_optimization": {
            "threshold": float(best_threshold_f2),
            "metrics": metrics_f2,
        },
        "clinical_95sp": {
            "threshold": float(se_threshold),
            "se_at_95sp": se_recall,
            "specificity": se_specificity,
            "metrics": metrics_se_at_95sp,
        },
    }

    pred_df = pd.DataFrame({
        "eye_id": eye_ids,
        "y_true": y_true.astype(int),
        "y_prob": y_prob,
        "y_pred_standard": (y_prob >= standard_threshold).astype(int),
        "y_pred_f1": (y_prob >= best_threshold_f1).astype(int),
        "y_pred_f2": (y_prob >= best_threshold_f2).astype(int),
        "y_pred_se_at_95sp": (y_prob >= best_threshold_se_at_95sp).astype(int),
        "y_pred": (y_prob >= best_threshold_f1).astype(int),  # backward compatibility
    })
    pred_path = output_dir / "test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    val_pred_df = pd.DataFrame({
        "eye_id": val_eye_ids,
        "y_true": val_y_true.astype(int),
        "y_prob": val_y_prob,
        "y_pred_standard": (val_y_prob >= standard_threshold).astype(int),
        "y_pred_f1": (val_y_prob >= best_threshold_f1).astype(int),
        "y_pred_f2": (val_y_prob >= best_threshold_f2).astype(int),
        "y_pred_se_at_95sp": (val_y_prob >= best_threshold_se_at_95sp).astype(int),
        "y_pred": (val_y_prob >= best_threshold_f1).astype(int),  # backward compatibility
    })
    val_pred_path = output_dir / "val_predictions.csv"
    val_pred_df.to_csv(val_pred_path, index=False)

    metrics_path = output_dir / "test_metrics.json"
    # Save hierarchical metrics JSON
    save_json(metrics, str(metrics_path))

    # Update best_meta.json with computed thresholds and validation metrics.
    best_meta_to_save = {
        "standard_threshold": float(standard_threshold),
        "best_threshold_f1": float(best_threshold_f1),
        "best_threshold_f2": float(best_threshold_f2),
        "best_threshold_se_at_95sp": float(best_threshold_se_at_95sp),
    }

    # If metadata did not exist, store validation metrics so later we can inspect val quality.
    if not meta_exists:
        best_meta_to_save["validation_metrics"] = val_metrics

    # Preserve any existing fields from best_meta.json
    if meta_exists:
        with open(meta_path, "r", encoding="utf-8") as handle:
            existing_meta = json.load(handle)
        best_meta_to_save.update(existing_meta)
        best_meta_to_save.update({
            "standard_threshold": float(standard_threshold),
            "best_threshold_f1": float(best_threshold_f1),
            "best_threshold_f2": float(best_threshold_f2),
            "best_threshold_se_at_95sp": float(best_threshold_se_at_95sp),
        })
    save_json(best_meta_to_save, str(meta_path))

    return metrics
