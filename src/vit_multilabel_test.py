from __future__ import annotations

from pathlib import Path
from typing import Dict

import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_curve
from tqdm import tqdm

from data import build_multilabel_dataloaders, build_symptom_dataloaders
from metrics import (
	compute_multilabel_pr_auc,
	compute_metrics,
	find_best_f1_threshold,
	find_best_f2_threshold,
	find_best_se_at_95sp_threshold,
)
from utils import get_device, load_config, resolve_run_dir, save_json
from vit_multilabel_utils import (
	LABEL_COLUMNS_DEFAULT,
	build_multilabel_model,
	build_symptom_model,
	apply_task_arithmetic,
	load_checkpoint_state_dict,
	resolve_symptom_cfg,
)


def _label_names(cfg: dict) -> tuple[list[str], list[str]]:
	columns = cfg.get("multilabel", {}).get("label_columns", LABEL_COLUMNS_DEFAULT)
	display = [c.replace("target_", "") for c in columns]
	return columns, display


def _collect_probs_and_labels(model: torch.nn.Module, loader, device: torch.device):
	probs = []
	labels = []
	masks = []
	eye_ids = []
	with torch.no_grad():
		for images, batch_labels, batch_masks, batch_eye_ids in tqdm(
			loader, desc="infer", leave=False
		):
			images = images.to(device)
			logits = model(images)
			probs.append(torch.sigmoid(logits).cpu().numpy())
			labels.append(batch_labels.numpy())
			masks.append(batch_masks.numpy())
			eye_ids.extend(batch_eye_ids)
	return (
		np.concatenate(probs, axis=0),
		np.concatenate(labels, axis=0),
		np.concatenate(masks, axis=0),
		eye_ids,
	)


def _collect_binary_probs_and_labels(model: torch.nn.Module, loader, device: torch.device):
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


def _compute_fbeta_thresholds(
	y_true: np.ndarray,
	y_prob: np.ndarray,
	mask: np.ndarray,
	mode: str,
) -> list[dict]:
	results: list[dict] = []
	for idx in range(y_true.shape[1]):
		valid = mask[:, idx] > 0.5
		if not np.any(valid):
			results.append({"threshold": 0.5, "score": float("nan")})
			continue

		y_true_k = y_true[valid, idx]
		y_prob_k = y_prob[valid, idx]
		if np.unique(y_true_k).size < 2:
			results.append({"threshold": 0.5, "score": float("nan")})
			continue

		if mode == "f2":
			threshold, score = find_best_f2_threshold(y_true_k, y_prob_k)
		else:
			threshold, score = find_best_f1_threshold(y_true_k, y_prob_k)
		results.append({"threshold": float(threshold), "score": float(score)})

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


def _confusion_matrices(
	y_true: np.ndarray,
	y_pred: np.ndarray,
	mask: np.ndarray,
	label_names: list[str],
) -> dict:
	matrices: dict = {}
	for idx, name in enumerate(label_names):
		valid = mask[:, idx] > 0.5
		if not np.any(valid):
			matrices[name] = None
			continue

		y_true_k = y_true[valid, idx].astype(int)
		y_pred_k = y_pred[valid, idx].astype(int)
		if np.unique(y_true_k).size < 2:
			pos = int(y_true_k.sum())
			neg = int(len(y_true_k) - pos)
			pred_pos = int(y_pred_k.sum())
			pred_neg = int(len(y_pred_k) - pred_pos)
			if pos == 0:
				tn, fp, fn, tp = pred_neg, pred_pos, 0, 0
			else:
				tn, fp, fn, tp = 0, 0, pred_neg, pred_pos
		else:
			tn, fp, fn, tp = confusion_matrix(y_true_k, y_pred_k, labels=[0, 1]).ravel()
		matrices[name] = {
			"tn": int(tn),
			"fp": int(fp),
			"fn": int(fn),
			"tp": int(tp),
		}
	return matrices


def evaluate_vit_multilabel(
	config_path: str | None = None,
	run_id: str | None = None,
	checkpoint_name: str | None = None,
) -> Dict[str, float]:
	cfg = load_config(config_path)
	device = get_device()

	_train_loader, val_loader, test_loader, _pos_weights = build_multilabel_dataloaders(cfg)
	model = build_multilabel_model(cfg, device).to(device)

	output_dir = resolve_run_dir(cfg["paths"]["results_dir"], "vit_multilabel", run_id)
	if not output_dir.exists():
		raise FileNotFoundError(f"Run directory not found: {output_dir}")

	train_cfg = cfg.get("train", {}).get("vit_multilabel", {})
	task_cfg = train_cfg.get("task_arithmetic", {})
	task_enabled = bool(task_cfg.get("enabled", False))
	task_lambda = float(task_cfg.get("lambda_weight", 0.4))
	task_checkpoint_name = f"theta_task_arithmetic_lambda{task_lambda:g}.pt"

	if checkpoint_name is None:
		checkpoint_name = task_checkpoint_name if task_enabled else "theta_best_avg.pt"

	checkpoint_path = output_dir / checkpoint_name
	if task_enabled and checkpoint_name == task_checkpoint_name and not checkpoint_path.exists():
		checkpoint_path = apply_task_arithmetic(output_dir, lambda_weight=task_lambda)

	state_dict = load_checkpoint_state_dict(checkpoint_path, device)
	model.load_state_dict(state_dict, strict=True)
	model.eval()

	label_columns, label_names = _label_names(cfg)

	val_prob, val_true, val_mask, val_eye_ids = _collect_probs_and_labels(
		model, val_loader, device
	)
	test_prob, test_true, test_mask, test_eye_ids = _collect_probs_and_labels(
		model, test_loader, device
	)

	val_per_class, val_macro = compute_multilabel_pr_auc(val_true, val_prob, val_mask)
	test_per_class, test_macro = compute_multilabel_pr_auc(test_true, test_prob, test_mask)

	min_specificity = cfg.get("eval", {}).get("min_specificity", 0.95)
	se95_results = _compute_se_at_95sp_thresholds(
		val_true, val_prob, val_mask, min_specificity=min_specificity
	)
	f1_results = _compute_fbeta_thresholds(val_true, val_prob, val_mask, mode="f1")
	f2_results = _compute_fbeta_thresholds(val_true, val_prob, val_mask, mode="f2")
	se95_thresholds = [item["threshold"] for item in se95_results]
	f1_thresholds = [item["threshold"] for item in f1_results]
	f2_thresholds = [item["threshold"] for item in f2_results]
	fixed_thresholds = [0.5 for _ in range(len(label_names))]

	val_pred_05 = _apply_thresholds(val_prob, fixed_thresholds)
	val_pred_f1 = _apply_thresholds(val_prob, f1_thresholds)
	val_pred_f2 = _apply_thresholds(val_prob, f2_thresholds)
	val_pred_se95 = _apply_thresholds(val_prob, se95_thresholds)

	test_pred_05 = _apply_thresholds(test_prob, fixed_thresholds)
	test_pred_f1 = _apply_thresholds(test_prob, f1_thresholds)
	test_pred_f2 = _apply_thresholds(test_prob, f2_thresholds)
	test_pred_se95 = _apply_thresholds(test_prob, se95_thresholds)

	val_hamming = _hamming_loss(val_true, val_pred_se95, val_mask)
	test_hamming = _hamming_loss(test_true, test_pred_se95, test_mask)

	val_conf = _confusion_matrices(val_true, val_pred_se95, val_mask, label_names)
	test_conf = _confusion_matrices(test_true, test_pred_se95, test_mask, label_names)
	val_conf_by_threshold = {
		"fixed_0.5": _confusion_matrices(val_true, val_pred_05, val_mask, label_names),
		"f1": _confusion_matrices(val_true, val_pred_f1, val_mask, label_names),
		"f2": _confusion_matrices(val_true, val_pred_f2, val_mask, label_names),
		"se_at_95sp": val_conf,
	}
	test_conf_by_threshold = {
		"fixed_0.5": _confusion_matrices(test_true, test_pred_05, test_mask, label_names),
		"f1": _confusion_matrices(test_true, test_pred_f1, test_mask, label_names),
		"f2": _confusion_matrices(test_true, test_pred_f2, test_mask, label_names),
		"se_at_95sp": test_conf,
	}

	se95_thresholds_map = {
		label_names[i]: float(se95_thresholds[i]) for i in range(len(label_names))
	}
	f1_thresholds_map = {
		label_names[i]: float(f1_thresholds[i]) for i in range(len(label_names))
	}
	f2_thresholds_map = {
		label_names[i]: float(f2_thresholds[i]) for i in range(len(label_names))
	}
	fixed_thresholds_map = {name: 0.5 for name in label_names}
	val_se95_metrics = {}
	test_se95_metrics = {}
	for name in label_names:
		conf = val_conf.get(name)
		if conf is None:
			val_se95_metrics[name] = {"se_at_95sp": float("nan"), "specificity": float("nan")}
		else:
			tp = conf["tp"]
			fn = conf["fn"]
			tn = conf["tn"]
			fp = conf["fp"]
			val_se95_metrics[name] = {
				"se_at_95sp": float(tp / max(1, tp + fn)),
				"specificity": float(tn / max(1, tn + fp)),
			}

		conf = test_conf.get(name)
		if conf is None:
			test_se95_metrics[name] = {"se_at_95sp": float("nan"), "specificity": float("nan")}
		else:
			tp = conf["tp"]
			fn = conf["fn"]
			tn = conf["tn"]
			fp = conf["fp"]
			test_se95_metrics[name] = {
				"se_at_95sp": float(tp / max(1, tp + fn)),
				"specificity": float(tn / max(1, tn + fp)),
			}

	val_metrics = {
		"macro_pr_auc": val_macro,
		"per_class_pr_auc": {label_names[i]: val_per_class[i] for i in range(len(label_names))},
		"checkpoint": checkpoint_name,
		"hamming_loss_avg": val_hamming,
		"decision_thresholds": {
			"fixed_0.5": fixed_thresholds_map,
			"f1": f1_thresholds_map,
			"f2": f2_thresholds_map,
			"se_at_95sp": se95_thresholds_map,
		},
		"se_at_95sp": {
			"thresholds": se95_thresholds_map,
			"metrics": val_se95_metrics,
			"min_specificity": float(min_specificity),
		},
		"confusion_matrices_se_at_95sp": val_conf,
		"confusion_matrices_by_threshold": val_conf_by_threshold,
	}
	test_metrics = {
		"macro_pr_auc": test_macro,
		"per_class_pr_auc": {label_names[i]: test_per_class[i] for i in range(len(label_names))},
		"checkpoint": checkpoint_name,
		"hamming_loss_avg": test_hamming,
		"decision_thresholds": {
			"fixed_0.5": fixed_thresholds_map,
			"f1": f1_thresholds_map,
			"f2": f2_thresholds_map,
			"se_at_95sp": se95_thresholds_map,
		},
		"se_at_95sp": {
			"thresholds": se95_thresholds_map,
			"metrics": test_se95_metrics,
			"min_specificity": float(min_specificity),
		},
		"confusion_matrices_se_at_95sp": test_conf,
		"confusion_matrices_by_threshold": test_conf_by_threshold,
	}

	save_json(val_metrics, str(output_dir / "val_metrics.json"))
	save_json(test_metrics, str(output_dir / "test_metrics.json"))

	def _pred_df(probs, labels, masks, eye_ids, pred_se95):
		data = {"eye_id": eye_ids}
		for i, name in enumerate(label_names):
			data[f"y_true_{name}"] = labels[:, i].astype(int)
			data[f"y_prob_{name}"] = probs[:, i]
			data[f"mask_{name}"] = masks[:, i].astype(int)
			data[f"y_pred_se95_{name}"] = pred_se95[:, i].astype(int)
		return pd.DataFrame(data)

	_pred_df(val_prob, val_true, val_mask, val_eye_ids, val_pred_se95).to_csv(
		output_dir / "val_predictions.csv", index=False
	)
	_pred_df(test_prob, test_true, test_mask, test_eye_ids, test_pred_se95).to_csv(
		output_dir / "test_predictions.csv", index=False
	)

	return {
		"val_macro_pr_auc": val_macro,
		"test_macro_pr_auc": test_macro,
		**{f"val_{label_names[i]}": val_per_class[i] for i in range(len(label_names))},
		**{f"test_{label_names[i]}": test_per_class[i] for i in range(len(label_names))},
	}


def evaluate_symptom(
	symptom: str,
	config_path: str | None = None,
	run_id: str | None = None,
) -> Dict[str, float]:
	cfg = load_config(config_path)
	device = get_device()
	symptom_key = symptom.strip().upper()
	symptom_cfg = resolve_symptom_cfg(cfg, symptom_key)

	# --- Uncertainty dispatcher ---
	unc_mode = symptom_cfg.get("uncertainty", {}).get("mode", "none").lower()
	if unc_mode == "svgp":
		from uncertainty import test_svgp_symptom
		return test_svgp_symptom(symptom_key, config_path)

	_train_loader, val_loader, test_loader = build_symptom_dataloaders(cfg, symptom_key)
	model = build_symptom_model(cfg, symptom_cfg, device).to(device)

	output_dir = resolve_run_dir(
		cfg["paths"]["results_dir"],
		f"vit_multilabel/{symptom_key}",
		run_id,
	)
	if not output_dir.exists():
		raise FileNotFoundError(f"Run directory not found: {output_dir}")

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

	legacy_best_threshold = meta.get("best_threshold")
	if best_threshold_f1 is None and legacy_best_threshold is not None:
		best_threshold_f1 = legacy_best_threshold

	state_dict = load_checkpoint_state_dict(checkpoint_path, device)
	model.load_state_dict(state_dict)
	model.eval()

	val_prob = None
	val_true = None
	val_eye_ids = None
	if best_threshold_f1 is None or best_threshold_f2 is None or best_threshold_se_at_95sp is None:
		val_prob, val_true, val_eye_ids = _collect_binary_probs_and_labels(model, val_loader, device)

	if best_threshold_f1 is None:
		best_threshold_f1, _ = find_best_f1_threshold(val_true, val_prob)
	if best_threshold_f2 is None:
		best_threshold_f2, _ = find_best_f2_threshold(val_true, val_prob)
	if best_threshold_se_at_95sp is None:
		best_threshold_se_at_95sp, _ = find_best_se_at_95sp_threshold(
			val_true,
			val_prob,
			min_specificity=cfg.get("eval", {}).get("min_specificity", 0.95),
		)

	if val_prob is None or val_true is None or val_eye_ids is None:
		val_prob, val_true, val_eye_ids = _collect_binary_probs_and_labels(model, val_loader, device)

	val_metrics_standard = compute_metrics(val_true, val_prob, standard_threshold)
	val_metrics_f1 = compute_metrics(val_true, val_prob, best_threshold_f1)
	val_metrics_f2 = compute_metrics(val_true, val_prob, best_threshold_f2)
	val_metrics_se95 = compute_metrics(val_true, val_prob, best_threshold_se_at_95sp)
	val_se_recall = float(val_metrics_se95["recall"])
	val_se_specificity = float(
		val_metrics_se95["tn"] / max(1, val_metrics_se95["tn"] + val_metrics_se95["fp"])
	)

	val_metrics = {
		"standard_threshold": {"threshold": float(standard_threshold), "metrics": val_metrics_standard},
		"f1_optimization": {"threshold": float(best_threshold_f1), "metrics": val_metrics_f1},
		"f2_optimization": {"threshold": float(best_threshold_f2), "metrics": val_metrics_f2},
		"clinical_95sp": {
			"threshold": float(best_threshold_se_at_95sp),
			"se_at_95sp": val_se_recall,
			"specificity": val_se_specificity,
			"metrics": val_metrics_se95,
		},
	}

	test_prob, test_true, test_eye_ids = _collect_binary_probs_and_labels(model, test_loader, device)

	metrics_se_at_95sp = compute_metrics(test_true, test_prob, best_threshold_se_at_95sp)
	metrics = {
		"standard_threshold": {
			"threshold": float(standard_threshold),
			"metrics": compute_metrics(test_true, test_prob, standard_threshold),
		},
		"f1_optimization": {
			"threshold": float(best_threshold_f1),
			"metrics": compute_metrics(test_true, test_prob, best_threshold_f1),
		},
		"f2_optimization": {
			"threshold": float(best_threshold_f2),
			"metrics": compute_metrics(test_true, test_prob, best_threshold_f2),
		},
		"clinical_95sp": {
			"threshold": float(best_threshold_se_at_95sp),
			"se_at_95sp": float(metrics_se_at_95sp["recall"]),
			"specificity": float(
				metrics_se_at_95sp["tn"] / max(1, metrics_se_at_95sp["tn"] + metrics_se_at_95sp["fp"])
			),
			"metrics": metrics_se_at_95sp,
		},
	}

	pred_df = pd.DataFrame({
		"eye_id": test_eye_ids,
		"y_true": test_true.astype(int),
		"y_prob": test_prob,
		"y_pred_standard": (test_prob >= standard_threshold).astype(int),
		"y_pred_f1": (test_prob >= best_threshold_f1).astype(int),
		"y_pred_f2": (test_prob >= best_threshold_f2).astype(int),
		"y_pred_se_at_95sp": (test_prob >= best_threshold_se_at_95sp).astype(int),
		"y_pred": (test_prob >= best_threshold_f1).astype(int),
	})
	pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

	val_pred_df = pd.DataFrame({
		"eye_id": val_eye_ids,
		"y_true": val_true.astype(int),
		"y_prob": val_prob,
		"y_pred_standard": (val_prob >= standard_threshold).astype(int),
		"y_pred_f1": (val_prob >= best_threshold_f1).astype(int),
		"y_pred_f2": (val_prob >= best_threshold_f2).astype(int),
		"y_pred_se_at_95sp": (val_prob >= best_threshold_se_at_95sp).astype(int),
		"y_pred": (val_prob >= best_threshold_f1).astype(int),
	})
	val_pred_df.to_csv(output_dir / "val_predictions.csv", index=False)

	save_json(metrics, str(output_dir / "vit_test_metrics.json"))
	save_json(metrics, str(output_dir / "test_metrics.json"))
	save_json(val_metrics, str(output_dir / "val_metrics.json"))

	best_meta_to_save = {
		"symptom": symptom_key,
		"standard_threshold": float(standard_threshold),
		"best_threshold_f1": float(best_threshold_f1),
		"best_threshold_f2": float(best_threshold_f2),
		"best_threshold_se_at_95sp": float(best_threshold_se_at_95sp),
	}
	if meta_exists:
		best_meta_to_save.update(meta)
		best_meta_to_save.update({
			"standard_threshold": float(standard_threshold),
			"best_threshold_f1": float(best_threshold_f1),
			"best_threshold_f2": float(best_threshold_f2),
			"best_threshold_se_at_95sp": float(best_threshold_se_at_95sp),
		})
		save_json(best_meta_to_save, str(meta_path))
	else:
		best_meta_to_save["validation_metrics"] = val_metrics
		save_json(best_meta_to_save, str(meta_path))

	return metrics


def main() -> None:
	import argparse

	parser = argparse.ArgumentParser(description="Evaluate vit multilabel models")
	parser.add_argument("--symptom", "--sintoma", dest="symptom", help="Symptom code (e.g., DH)")
	parser.add_argument("--config", dest="config_path", help="Path to configs.yaml")
	parser.add_argument("--run-id", dest="run_id", help="Run id to evaluate")
	parser.add_argument("--checkpoint", dest="checkpoint_name", help="Checkpoint filename")
	args = parser.parse_args()

	if args.symptom:
		evaluate_symptom(args.symptom, config_path=args.config_path, run_id=args.run_id)
		return

	evaluate_vit_multilabel(
		config_path=args.config_path,
		run_id=args.run_id,
		checkpoint_name=args.checkpoint_name or "theta_best_avg.pt",
	)


if __name__ == "__main__":
	main()
