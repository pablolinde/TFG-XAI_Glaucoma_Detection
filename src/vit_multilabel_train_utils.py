from __future__ import annotations

from datetime import datetime
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from sklearn.metrics import roc_curve

from data import build_multilabel_dataloaders, build_symptom_dataloaders
from metrics import (
    compute_multilabel_pr_auc,
    compute_metrics,
    find_best_f1_threshold,
    find_best_f2_threshold,
    find_best_se_at_95sp_threshold,
)
from utils import build_run_id, ensure_dir, get_device, load_config, save_json, set_seed, write_latest_run
from vit_multilabel_utils import (
    LABEL_COLUMNS_DEFAULT,
    configure_finetune_modules,
    build_multilabel_model,
    build_symptom_model,
    get_multilabel_mode_cfg,
    get_stage_module,
    init_symptom_model_training,
    prepare_symptom_model_for_epoch,
    resolve_symptom_cfg,
    set_finetune_train_mode,
)


def _label_names(cfg: dict) -> Tuple[List[str], List[str]]:
    columns = cfg.get("multilabel", {}).get("label_columns", LABEL_COLUMNS_DEFAULT)
    display = [c.replace("target_", "") for c in columns]
    return columns, display


def _compute_se_at_95sp_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    min_specificity: float = 0.95,
) -> list[dict]:
    results: list[dict] = []
    for idx in range(y_true.shape[1]):
        valid = mask[:, idx] > 0.5
        if not np.any(valid):
            results.append({
                "threshold": 0.5,
                "se_at_95sp": float("nan"),
                "specificity": float("nan"),
            })
            continue

        y_true_k = y_true[valid, idx]
        y_prob_k = y_prob[valid, idx]
        if np.unique(y_true_k).size < 2:
            results.append({
                "threshold": 0.5,
                "se_at_95sp": float("nan"),
                "specificity": float("nan"),
            })
            continue

        fpr, tpr, thresholds = roc_curve(y_true_k, y_prob_k)
        specificity = 1.0 - fpr
        valid_idx = np.where(specificity >= min_specificity)[0]
        if len(valid_idx) == 0:
            best_idx = int(np.argmax(specificity))
        else:
            best_idx = int(valid_idx[np.argmax(tpr[valid_idx])])
        results.append({
            "threshold": float(thresholds[best_idx]),
            "se_at_95sp": float(tpr[best_idx]),
            "specificity": float(specificity[best_idx]),
        })

    return results


def _apply_thresholds(y_prob: np.ndarray, thresholds: list[float]) -> np.ndarray:
    y_pred = np.zeros_like(y_prob, dtype=int)
    for idx, th in enumerate(thresholds):
        y_pred[:, idx] = (y_prob[:, idx] >= th).astype(int)
    return y_pred


def _hamming_loss(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> float:
    valid_counts = mask.sum(axis=1)
    disagree = ((y_true != y_pred).astype(float) * mask).sum(axis=1)
    per_sample = np.where(valid_counts > 0, disagree / valid_counts, np.nan)
    return float(np.nanmean(per_sample))


def train_vit_multilabel(config_path: str | None = None) -> Dict[str, float]:
    cfg = load_config(config_path)
    init_mode, mode_cfg, train_cfg = get_multilabel_mode_cfg(cfg)
    set_seed(train_cfg.get("seed", 42))

    device = get_device()
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Using CUDA device: {gpu_name}")
    else:
        print("CUDA not available. Training will run on CPU.")

    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    if train_cfg.get("use_amp", True) and device.type != "cuda":
        print("AMP requested but CUDA is not available. Disabling AMP.")

    train_loader, val_loader, _, pos_weights = build_multilabel_dataloaders(cfg)

    model = build_multilabel_model(cfg, device).to(device)
    finetune_modules = configure_finetune_modules(model)

    pos_weight_tensor = None
    if pos_weights is not None:
        pos_weight_tensor = pos_weights.to(device)
        print(f"Using multilabel pos_weight: {pos_weight_tensor.detach().cpu().tolist()}")

    lr = float(mode_cfg.get("lr", train_cfg.get("lr", 5.0e-5)))
    weight_decay = float(mode_cfg.get("weight_decay", train_cfg.get("weight_decay", 0.05)))

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight_tensor)
    scheduler_cfg = train_cfg.get("scheduler", {})
    min_lr = float(scheduler_cfg.get("min_lr", 1.0e-6))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(train_cfg["epochs"]),
        eta_min=min_lr,
    )
    scaler = GradScaler(enabled=use_amp)

    early_cfg = train_cfg.get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 5))
    early_min_delta = float(early_cfg.get("min_delta", 0.0))
    early_counter = 0

    model_dir = Path(cfg["paths"]["results_dir"]) / "vit_multilabel"
    run_id = build_run_id(train_cfg.get("run_tag", ""))
    output_dir = model_dir / run_id
    ensure_dir(str(output_dir))
    log_dir = Path(cfg["paths"]["logs_dir"])
    ensure_dir(str(log_dir))

    label_columns, label_names = _label_names(cfg)
    num_labels = len(label_columns)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_pr_auc_macro": [],
        "val_pr_auc_per_class": [],
        "val_hamming_loss_avg": [],
        "lr": [],
    }

    best_macro = -1.0
    best_hamming = float("inf")
    checkpoint_metric = str(train_cfg.get("checkpoint_metric", "pr_auc")).lower()
    if checkpoint_metric in ("hamming", "hamming_loss", "hamming_loss_avg"):
        checkpoint_metric = "hamming_loss_avg"
        best_checkpoint = float("inf")
    else:
        checkpoint_metric = "pr_auc"
        best_checkpoint = -1.0
    best_per_class = [float("-inf")] * num_labels
    best_meta_path = output_dir / "best_meta.json"

    log_run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"vit_multilabel_train_{log_run_id}.json"

    epochs = int(train_cfg["epochs"])
    accumulation_steps = int(train_cfg.get("accumulation_steps", 1))
    accumulation_steps = max(1, accumulation_steps)

    progressive_cfg = mode_cfg.get("progressive_unfreeze", {}) if init_mode == "imagenet" else {}
    progressive_enabled = bool(progressive_cfg.get("enabled", False))
    patience_epochs = int(progressive_cfg.get("patience_epochs", 0))
    min_delta = float(progressive_cfg.get("min_delta", 0.0))
    unfreeze_stage = int(progressive_cfg.get("unfreeze_stage", 3))
    lr_after_unfreeze = float(progressive_cfg.get("lr_after_unfreeze", lr))
    unfreeze_done = False
    best_val_loss = float("inf")
    epochs_no_improve = 0

    train_start = time.perf_counter()
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        set_finetune_train_mode(model, finetune_modules)
        running_loss = 0.0
        seen_samples = 0
        train_bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{epochs}", unit="batch")
        optimizer.zero_grad(set_to_none=True)

        for step, (images, labels, masks, _) in enumerate(train_bar):
            images = images.to(device)
            labels = labels.to(device)
            masks = masks.to(device)

            with autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss_elements = criterion(logits, labels)
                masked_loss = loss_elements * masks
                valid = masks.sum().clamp(min=1.0)
                loss = masked_loss.sum() / valid
                loss = loss / accumulation_steps

            if not use_amp:
                loss.backward()
            else:
                scaler.scale(loss).backward()

            do_step = ((step + 1) % accumulation_steps == 0) or (step + 1 == len(train_loader))
            if do_step:
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    1.0,
                )
                if not use_amp:
                    optimizer.step()
                else:
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_value = loss.item() * accumulation_steps
            running_loss += loss_value * images.size(0)
            seen_samples += images.size(0)
            if (step + 1) % 10 == 0:
                current_loss = running_loss / max(1, seen_samples)
                train_bar.set_postfix(loss=f"{current_loss:.4f}")

        train_loss = running_loss / max(1, seen_samples)

        model.eval()
        val_loss = 0.0
        val_probs = []
        val_labels = []
        val_masks = []
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc="val", leave=False, unit="batch")
            for images, labels, masks, _ in val_bar:
                images = images.to(device)
                labels = labels.to(device)
                masks = masks.to(device)
                logits = model(images)
                loss_elements = criterion(logits, labels)
                masked_loss = loss_elements * masks
                valid = masks.sum().clamp(min=1.0)
                loss = masked_loss.sum() / valid
                val_loss += loss.item() * images.size(0)
                val_probs.append(torch.sigmoid(logits).cpu().numpy())
                val_labels.append(labels.cpu().numpy())
                val_masks.append(masks.cpu().numpy())

        val_loss = val_loss / max(1, len(val_loader.dataset))
        val_probs = np.concatenate(val_probs, axis=0)
        val_labels = np.concatenate(val_labels, axis=0)
        val_masks = np.concatenate(val_masks, axis=0)

        per_class, macro = compute_multilabel_pr_auc(val_labels, val_probs, val_masks)

        se95_results = _compute_se_at_95sp_thresholds(
            val_labels,
            val_probs,
            val_masks,
            min_specificity=cfg.get("eval", {}).get("min_specificity", 0.95),
        )
        se95_thresholds = [item["threshold"] for item in se95_results]
        val_pred_se95 = _apply_thresholds(val_probs, se95_thresholds)
        val_hamming = _hamming_loss(val_labels, val_pred_se95, val_masks)

        if not np.isnan(macro) and macro > best_macro:
            best_macro = macro

        if val_hamming < best_hamming:
            best_hamming = val_hamming

        if checkpoint_metric == "hamming_loss_avg":
            improved_checkpoint = val_hamming < best_checkpoint - early_min_delta
            if improved_checkpoint:
                best_checkpoint = val_hamming
        else:
            improved_checkpoint = not np.isnan(macro) and macro > best_checkpoint + early_min_delta
            if improved_checkpoint:
                best_checkpoint = macro

        if val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_pr_auc_macro"].append(macro)
        history["val_pr_auc_per_class"].append(per_class)
        history["val_hamming_loss_avg"].append(val_hamming)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))
        save_json(history, str(output_dir / "history.json"))

        updated = False
        if improved_checkpoint:
            torch.save(model.state_dict(), str(output_dir / "theta_best_avg.pt"))
            updated = True

        for idx, score in enumerate(per_class):
            if np.isnan(score):
                continue
            if score > best_per_class[idx]:
                best_per_class[idx] = score
                name = label_names[idx]
                torch.save(model.state_dict(), str(output_dir / f"theta_best_class_{name}.pt"))
                updated = True

        if updated:
            best_meta = {
                "checkpoint_metric": checkpoint_metric,
                "best_checkpoint_value": best_checkpoint,
                "best_macro_pr_auc": best_macro,
                "best_hamming_loss_avg": best_hamming,
                "best_per_class_pr_auc": {
                    label_names[i]: best_per_class[i] for i in range(num_labels)
                },
                "label_columns": label_columns,
                "label_names": label_names,
                "pos_weight": pos_weight_tensor.detach().cpu().tolist() if pos_weight_tensor is not None else None,
                "epoch": epoch + 1,
            }
            save_json(best_meta, str(best_meta_path))
            tqdm.write(
                "Checkpoint saved "
                f"(metric={checkpoint_metric}, value={best_checkpoint:.4f})"
            )

        if improved_checkpoint:
            early_counter = 0
        elif early_enabled:
            early_counter += 1

        if (
            progressive_enabled
            and not unfreeze_done
            and patience_epochs > 0
            and epochs_no_improve >= patience_epochs
        ):
            stage_module = get_stage_module(model, unfreeze_stage)
            for param in stage_module.parameters():
                param.requires_grad = True
            if stage_module not in finetune_modules.trainable:
                finetune_modules.trainable.append(stage_module)

            optimizer = torch.optim.AdamW(
                [param for param in model.parameters() if param.requires_grad],
                lr=lr_after_unfreeze,
                weight_decay=weight_decay,
            )
            remaining_epochs = max(1, epochs - epoch - 1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=remaining_epochs,
                eta_min=min_lr,
            )
            scaler = GradScaler(enabled=use_amp)
            unfreeze_done = True
            tqdm.write(
                "Progressive unfreeze: stage "
                f"{unfreeze_stage} activated after {epochs_no_improve} epochs without val_loss improvement. "
                f"LR set to {lr_after_unfreeze:.2e}."
            )

        scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        avg_epoch_time = (time.perf_counter() - train_start) / (epoch + 1)
        remaining = avg_epoch_time * (epochs - epoch - 1)
        tqdm.write(
            f"Epoch {epoch + 1}/{epochs} done | train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_pr_auc_macro={macro:.4f} "
            f"val_hamming_loss_avg={val_hamming:.4f} "
            f"checkpoint_metric={checkpoint_metric} "
            f"checkpoint_value={best_checkpoint:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} epoch_time={epoch_time:.1f}s ETA={remaining/60:.1f}m"
        )

        if early_enabled and early_counter >= early_patience:
            tqdm.write(
                f"Early stopping at epoch {epoch + 1}: no improvement in {early_patience} epochs."
            )
            break

    run_log = {
        "model_type": "vit_multilabel",
        "config": cfg,
        "checkpoint_metric": checkpoint_metric,
        "best_checkpoint_value": best_checkpoint,
        "best_macro_pr_auc": best_macro,
        "best_hamming_loss_avg": best_hamming,
        "best_per_class_pr_auc": {
            label_names[i]: best_per_class[i] for i in range(num_labels)
        },
        "history_path": str(output_dir / "history.json"),
        "best_meta_path": str(best_meta_path),
        "run_id": run_id,
        "run_dir": str(output_dir),
    }
    save_json(run_log, str(log_path))
    write_latest_run(model_dir, run_id)

    return {
        "macro_pr_auc": best_macro,
        **{label_names[i]: best_per_class[i] for i in range(num_labels)},
    }


def _symptom_train_value(symptom_cfg: dict, train_cfg: dict, key: str, default):
    if key in symptom_cfg:
        return symptom_cfg[key]
    return train_cfg.get(key, default)


def train_vit_multilabel_symptom(symptom: str, config_path: str | None = None) -> Dict[str, float]:
    cfg = load_config(config_path)
    symptom_key = symptom.strip().upper()
    train_cfg = cfg["train"]["vit_multilabel"]
    symptom_cfg = resolve_symptom_cfg(cfg, symptom_key)

    # --- Uncertainty dispatcher ---
    unc_mode = symptom_cfg.get("uncertainty", {}).get("mode", "none").lower()
    if unc_mode == "svgp":
        from uncertainty import train_svgp_symptom
        return train_svgp_symptom(symptom_key, config_path)

    set_seed(int(_symptom_train_value(symptom_cfg, train_cfg, "seed", 42)))

    device = get_device()
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Using CUDA device: {gpu_name}")
    else:
        print("CUDA not available. Training will run on CPU.")

    use_amp = bool(_symptom_train_value(symptom_cfg, train_cfg, "use_amp", True)) and device.type == "cuda"
    if _symptom_train_value(symptom_cfg, train_cfg, "use_amp", True) and device.type != "cuda":
        print("AMP requested but CUDA is not available. Disabling AMP.")

    train_loader, val_loader, _ = build_symptom_dataloaders(cfg, symptom_key)

    model = build_symptom_model(cfg, symptom_cfg, device).to(device)
    finetune_modules = init_symptom_model_training(model, symptom_cfg)

    lr = float(_symptom_train_value(symptom_cfg, train_cfg, "lr", 5.0e-5))
    weight_decay = float(_symptom_train_value(symptom_cfg, train_cfg, "weight_decay", 0.05))
    optimizer_name = str(_symptom_train_value(symptom_cfg, train_cfg, "optimizer", "adamw")).lower()
    # Keep all parameters in the optimizer (as in train_utils) so epochs that
    # unfreeze the backbone pick up the newly trainable weights automatically.
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            momentum=float(symptom_cfg.get("momentum", 0.9)),
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    criterion = nn.BCEWithLogitsLoss()
    scheduler_cfg = _symptom_train_value(symptom_cfg, train_cfg, "scheduler", {})
    scheduler_type = str(scheduler_cfg.get("type", "cosine")).lower()
    epochs = int(_symptom_train_value(symptom_cfg, train_cfg, "epochs", 50))
    scheduler = None
    if scheduler_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(scheduler_cfg.get("step_size", 5)),
            gamma=float(scheduler_cfg.get("gamma", 0.5)),
        )
    elif scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=float(scheduler_cfg.get("min_lr", 1.0e-6)),
        )
    elif scheduler_type == "plateau":
        checkpoint_metric = str(
            _symptom_train_value(symptom_cfg, train_cfg, "checkpoint_metric", "val_loss")
        ).lower()
        plateau_mode = "min" if checkpoint_metric in ("val_loss", "loss") else "max"
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=plateau_mode,
            patience=int(scheduler_cfg.get("plateau_patience", 2)),
            factor=float(scheduler_cfg.get("plateau_factor", 0.5)),
            min_lr=float(scheduler_cfg.get("min_lr", 1.0e-6)),
        )

    scaler = GradScaler(enabled=use_amp)

    early_cfg = _symptom_train_value(symptom_cfg, train_cfg, "early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 5))
    early_min_delta = float(early_cfg.get("min_delta", 0.0))
    early_counter = 0

    model_dir = Path(cfg["paths"]["results_dir"]) / "vit_multilabel" / symptom_key
    run_id = build_run_id(symptom_cfg.get("run_tag", f"swinv2_{symptom_key.lower()}"))
    output_dir = model_dir / run_id
    ensure_dir(str(output_dir))
    log_dir = Path(cfg["paths"]["logs_dir"])
    ensure_dir(str(log_dir))

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_auc_pr": [],
        "val_auc_roc": [],
        "val_f1": [],
        "val_threshold": [],
        "lr": [],
    }

    checkpoint_metric = str(
        _symptom_train_value(symptom_cfg, train_cfg, "checkpoint_metric", "val_loss")
    ).lower()
    best_val_loss = float("inf")
    best_auc_pr = -1.0
    best_threshold_f1 = 0.5
    best_threshold_f2 = 0.5
    best_threshold_se_at_95sp = 0.5
    best_meta_path = output_dir / "best_meta.json"

    log_run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"vit_multilabel_{symptom_key.lower()}_train_{log_run_id}.json"

    accumulation_steps = int(_symptom_train_value(symptom_cfg, train_cfg, "accumulation_steps", 1))
    accumulation_steps = max(1, accumulation_steps)

    train_start = time.perf_counter()
    for epoch in range(epochs):
        if device.type == "cuda":
            torch.cuda.empty_cache()
        epoch_start = time.perf_counter()
        if hasattr(train_loader, "batch_sampler") and hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        finetune_modules = prepare_symptom_model_for_epoch(
            model, finetune_modules, symptom_cfg, epoch
        )
        running_loss = 0.0
        seen_samples = 0
        train_bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{epochs}", unit="batch")
        optimizer.zero_grad(set_to_none=True)

        for step, (images, labels, _) in enumerate(train_bar):
            images = images.to(device)
            labels = labels.to(device)

            with autocast(device_type=device.type, enabled=use_amp):
                logits = model(images).squeeze(1)
                loss = criterion(logits, labels)
                loss = loss / accumulation_steps

            if not use_amp:
                loss.backward()
            else:
                scaler.scale(loss).backward()

            do_step = ((step + 1) % accumulation_steps == 0) or (step + 1 == len(train_loader))
            if do_step:
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    1.0,
                )
                if not use_amp:
                    optimizer.step()
                else:
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_value = loss.item() * accumulation_steps
            running_loss += loss_value * images.size(0)
            seen_samples += images.size(0)
            if (step + 1) % 10 == 0:
                current_loss = running_loss / max(1, seen_samples)
                train_bar.set_postfix(loss=f"{current_loss:.4f}")

        train_loss = running_loss / max(1, seen_samples)

        model.eval()
        val_loss = 0.0
        val_probs = []
        val_labels = []
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc="val", leave=False, unit="batch")
            for images, labels, _ in val_bar:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images).squeeze(1)
                loss = criterion(logits, labels)
                val_loss += loss.item() * images.size(0)
                val_probs.append(torch.sigmoid(logits).cpu().numpy())
                val_labels.append(labels.cpu().numpy())

        val_loss = val_loss / max(1, len(val_loader.dataset))
        val_probs = np.concatenate(val_probs)
        val_labels = np.concatenate(val_labels)

        threshold_f1, val_f1 = find_best_f1_threshold(val_labels, val_probs)
        threshold_f2, val_f2 = find_best_f2_threshold(val_labels, val_probs)
        threshold_se95, _ = find_best_se_at_95sp_threshold(
            val_labels,
            val_probs,
            min_specificity=cfg.get("eval", {}).get("min_specificity", 0.95),
        )

        val_metrics_f1 = compute_metrics(val_labels, val_probs, threshold_f1)
        val_auc_pr = val_metrics_f1["auc_pr"]
        val_auc_roc = val_metrics_f1["auc_roc"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc_pr"].append(val_auc_pr)
        history["val_auc_roc"].append(val_auc_roc)
        history["val_f1"].append(val_f1)
        history["val_threshold"].append(threshold_f1)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))
        save_json(history, str(output_dir / "history.json"))

        if checkpoint_metric in ("val_loss", "loss"):
            improved = val_loss < best_val_loss - early_min_delta
        else:
            improved = val_auc_pr > best_auc_pr + early_min_delta

        if improved:
            best_val_loss = val_loss
            best_auc_pr = val_auc_pr
            best_threshold_f1 = float(threshold_f1)
            best_threshold_f2 = float(threshold_f2)
            best_threshold_se_at_95sp = float(threshold_se95)
            torch.save(model.state_dict(), str(output_dir / "best_model.pt"))
            save_json(
                {
                    "symptom": symptom_key,
                    "checkpoint_metric": checkpoint_metric,
                    "best_threshold_f1": best_threshold_f1,
                    "best_threshold_f2": best_threshold_f2,
                    "best_threshold_se_at_95sp": best_threshold_se_at_95sp,
                    "best_val_loss": best_val_loss,
                    "best_val_auc_pr": best_auc_pr,
                    "epoch": epoch + 1,
                },
                str(best_meta_path),
            )
            tqdm.write(
                f"Checkpoint saved (metric={checkpoint_metric}, "
                f"val_loss={best_val_loss:.4f}, val_auc_pr={best_auc_pr:.4f})"
            )
            early_counter = 0
        elif early_enabled:
            early_counter += 1

        if scheduler is not None:
            if scheduler_type == "plateau":
                scheduler.step(val_loss if checkpoint_metric in ("val_loss", "loss") else val_auc_pr)
            else:
                scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        avg_epoch_time = (time.perf_counter() - train_start) / (epoch + 1)
        remaining = avg_epoch_time * (epochs - epoch - 1)
        tqdm.write(
            f"Epoch {epoch + 1}/{epochs} done | train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_auc_pr={val_auc_pr:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} epoch_time={epoch_time:.1f}s ETA={remaining/60:.1f}m"
        )

        if early_enabled and early_counter >= early_patience:
            tqdm.write(
                f"Early stopping at epoch {epoch + 1}: no improvement in {early_patience} epochs."
            )
            break

    run_log = {
        "model_type": "vit_multilabel_symptom",
        "symptom": symptom_key,
        "config": cfg,
        "checkpoint_metric": checkpoint_metric,
        "best_val_loss": best_val_loss,
        "best_val_auc_pr": best_auc_pr,
        "best_threshold_f1": best_threshold_f1,
        "best_threshold_f2": best_threshold_f2,
        "best_threshold_se_at_95sp": best_threshold_se_at_95sp,
        "history_path": str(output_dir / "history.json"),
        "checkpoint_path": str(output_dir / "best_model.pt"),
        "best_meta_path": str(best_meta_path),
        "run_id": run_id,
        "run_dir": str(output_dir),
    }
    save_json(run_log, str(log_path))
    write_latest_run(model_dir, run_id)

    return {
        "val_loss": best_val_loss,
        "val_auc_pr": best_auc_pr,
        "best_threshold_f1": best_threshold_f1,
        "best_threshold_f2": best_threshold_f2,
        "best_threshold_se_at_95sp": best_threshold_se_at_95sp,
    }
