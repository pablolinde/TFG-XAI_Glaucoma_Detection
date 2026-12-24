from __future__ import annotations

from datetime import datetime
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from data import build_dataloaders
from metrics import (
    compute_metrics,
    find_best_f1_threshold,
    find_best_f2_threshold,
    find_best_se_at_95sp_threshold,
)
from models import build_model, set_backbone_trainable
from utils import build_run_id, ensure_dir, get_device, load_config, save_json, set_seed, write_latest_run

def train_model(model_type: str, config_path: str | None = None) -> Dict[str, float]:
    cfg = load_config(config_path)
    train_cfg = cfg["train"][model_type]

    # --- Uncertainty dispatcher (vit only) ---
    if model_type == "vit":
        unc_mode = train_cfg.get("uncertainty", {}).get("mode", "none").lower()
        if unc_mode == "ensemble":
            from uncertainty import train_ensemble
            return train_ensemble(config_path)
        elif unc_mode == "svgp":
            from uncertainty import train_svgp
            return train_svgp(config_path)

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

    train_loader, val_loader, _ = build_dataloaders(cfg, model_type)

    model = build_model(model_type, cfg).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer_name = train_cfg.get("optimizer", "adamw").lower()
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=train_cfg["lr"],
            weight_decay=train_cfg["weight_decay"],
        )
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=train_cfg["lr"],
            weight_decay=train_cfg["weight_decay"],
            momentum=train_cfg.get("momentum", 0.9),
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg["lr"],
            weight_decay=train_cfg["weight_decay"],
        )
    scaler = GradScaler(enabled=use_amp)

    scheduler_cfg = train_cfg.get("scheduler", {})
    scheduler_type = str(scheduler_cfg.get("type", "none")).lower()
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
            T_max=int(train_cfg["epochs"]),
            eta_min=float(scheduler_cfg.get("min_lr", 1.0e-6)),
        )
    elif scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=int(scheduler_cfg.get("plateau_patience", 2)),
            factor=float(scheduler_cfg.get("plateau_factor", 0.5)),
            min_lr=float(scheduler_cfg.get("min_lr", 1.0e-6)),
        )

    early_cfg = train_cfg.get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 5))
    early_min_delta = float(early_cfg.get("min_delta", 0.0))
    early_counter = 0

    model_dir = Path(cfg["paths"]["results_dir"]) / model_type
    run_id = build_run_id(train_cfg.get("run_tag", ""))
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

    best_auc_pr = -1.0
    best_threshold = 0.5
    best_metrics = {}
    best_meta_path = output_dir / "best_meta.json"

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{model_type}_train_{run_id}.json"

    epochs = train_cfg["epochs"]
    train_start = time.perf_counter()
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        freeze_epochs = train_cfg.get("freeze_backbone_epochs", 0)
        set_backbone_trainable(model, epoch >= freeze_epochs)

        model.train()
        running_loss = 0.0
        train_probs = []
        train_labels = []

        accumulation_steps = int(train_cfg.get("accumulation_steps", 1))
        accumulation_steps = max(1, accumulation_steps)
        train_bar = tqdm(train_loader, desc=f"epoch {epoch+1}/{epochs}", unit="batch")
        optimizer.zero_grad(set_to_none=True)
        seen_samples = 0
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not use_amp:
                    optimizer.step()
                else:
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_value = loss.item() * accumulation_steps
            running_loss += loss_value * images.size(0)
            seen_samples += images.size(0)
            train_probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            train_labels.append(labels.detach().cpu().numpy())
            if (step + 1) % 10 == 0:
                current_loss = running_loss / max(1, seen_samples)
                train_bar.set_postfix(loss=f"{current_loss:.4f}")

        train_denominator = len(train_loader.sampler) if train_loader.sampler is not None else len(train_loader.dataset)
        train_loss = running_loss / train_denominator
        train_probs = np.concatenate(train_probs)
        train_labels = np.concatenate(train_labels)

        model.eval()
        val_loss = 0.0
        val_probs = []
        val_labels = []
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc="val", leave=False, unit="batch")
            for step, (images, labels, _) in enumerate(val_bar):
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images).squeeze(1)
                loss = criterion(logits, labels)
                val_loss += loss.item() * images.size(0)
                val_probs.append(torch.sigmoid(logits).cpu().numpy())
                val_labels.append(labels.cpu().numpy())
                if (step + 1) % 10 == 0:
                    current_val_loss = val_loss / max(1, (step + 1) * images.size(0))
                    val_bar.set_postfix(val_loss=f"{current_val_loss:.4f}")

        val_loss = val_loss / len(val_loader.dataset)
        val_probs = np.concatenate(val_probs)
        val_labels = np.concatenate(val_labels)

        # Calculate thresholds for F1, F2, and SE@95SP
        threshold_f1, val_f1 = find_best_f1_threshold(val_labels, val_probs)
        threshold_f2, val_f2 = find_best_f2_threshold(val_labels, val_probs)
        threshold_se_at_95sp, val_se_at_95sp = find_best_se_at_95sp_threshold(val_labels, val_probs)
        
        val_metrics_f1 = compute_metrics(val_labels, val_probs, threshold_f1)
        val_metrics_f2 = compute_metrics(val_labels, val_probs, threshold_f2)
        val_metrics_se_at_95sp = compute_metrics(val_labels, val_probs, threshold_se_at_95sp)
        
        val_auc_pr = val_metrics_f1["auc_pr"]
        val_auc_roc = val_metrics_f1["auc_roc"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc_pr"].append(val_auc_pr)
        history["val_auc_roc"].append(val_auc_roc)
        history["val_f1"].append(val_f1)
        history["val_threshold"].append(threshold_f1)

        save_json(history, str(output_dir / "history.json"))

        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        if val_auc_pr > best_auc_pr + early_min_delta:
            best_auc_pr = val_auc_pr
            best_threshold = threshold_f1
            best_metrics = val_metrics_f1
            early_counter = 0
            torch.save(model.state_dict(), str(output_dir / "best_model.pt"))
            save_json(
                {
                    "best_threshold": best_threshold,
                    "best_threshold_f1": float(threshold_f1),
                    "best_threshold_f2": float(threshold_f2),
                    "best_threshold_se_at_95sp": float(threshold_se_at_95sp),
                    "best_val_metrics": best_metrics,
                    "best_val_metrics_f1": val_metrics_f1,
                    "best_val_metrics_f2": val_metrics_f2,
                    "best_val_metrics_se_at_95sp": val_metrics_se_at_95sp,
                    "best_val_auc_pr": best_auc_pr,
                    "epoch": epoch + 1,
                },
                str(best_meta_path),
            )
            tqdm.write(
                f"Checkpoint saved at epoch {epoch + 1}: val_auc_pr={val_auc_pr:.4f}, threshold_f1={threshold_f1:.4f}, threshold_f2={threshold_f2:.4f}, threshold_se_at_95sp={threshold_se_at_95sp:.4f}"
            )
        elif early_enabled:
            early_counter += 1

        if scheduler is not None:
            if scheduler_type == "plateau":
                scheduler.step(val_auc_pr)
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
        "model_type": model_type,
        "config": cfg,
        "best_val_auc_pr": best_auc_pr,
        "best_threshold": best_threshold,
        "best_val_metrics": best_metrics,
        "history_path": str(output_dir / "history.json"),
        "checkpoint_path": str(output_dir / "best_model.pt"),
        "checkpoint_meta_path": str(best_meta_path),
        "run_id": run_id,
        "run_dir": str(output_dir),
    }
    save_json(run_log, str(log_path))
    write_latest_run(model_dir, run_id)

    return best_metrics
