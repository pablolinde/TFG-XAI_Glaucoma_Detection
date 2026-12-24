from __future__ import annotations

from pathlib import Path

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from utils import ensure_dir, load_config, resolve_run_dir


def _load_predictions(run_dir: Path) -> pd.DataFrame:
	pred_path = run_dir / "test_predictions.csv"
	if not pred_path.exists():
		raise FileNotFoundError(f"Missing predictions: {pred_path}")
	return pd.read_csv(pred_path)


def _load_val_predictions(run_dir: Path) -> pd.DataFrame:
	pred_path = run_dir / "val_predictions.csv"
	if not pred_path.exists():
		raise FileNotFoundError(f"Missing validation predictions: {pred_path}")
	return pd.read_csv(pred_path)


def _load_test_metrics(run_dir: Path) -> dict:
	metrics_path = run_dir / "test_metrics.json"
	if not metrics_path.exists():
		return {}
	with open(metrics_path, "r", encoding="utf-8") as f:
		return json.load(f)


def _plot_roc_pr(ax_roc, ax_pr, y_true, y_prob, label: str):
	fpr, tpr, _ = roc_curve(y_true, y_prob)
	roc_auc = auc(fpr, tpr)
	ax_roc.plot(fpr, tpr, label=f"{label} (AUC {roc_auc:.3f})")

	precision, recall, _ = precision_recall_curve(y_true, y_prob)
	pr_auc = auc(recall, precision)
	ax_pr.plot(recall, precision, label=f"{label} (AUC {pr_auc:.3f})")


def _compute_confusion(y_true, y_pred):
	cm = confusion_matrix(y_true, y_pred)
	row_sums = cm.sum(axis=1, keepdims=True).astype(float)
	row_sums[row_sums == 0.0] = 1.0
	cm_norm = cm / row_sums
	return cm, cm_norm


def _plot_confusion(ax, cm, cm_norm, title: str, annot, fmt: str):
	sns.heatmap(
		cm_norm,
		annot=annot,
		fmt=fmt,
		cmap="Blues",
		vmin=0.0,
		vmax=1.0,
		ax=ax,
		cbar_kws={"label": "Row-normalized"},
	)
	ax.set_xlabel("Pred")
	ax.set_ylabel("True")
	ax.set_title(title)


def _plot_all_confusion_matrices(plots_dir: Path, pred_df: pd.DataFrame, split_name: str) -> None:
	"""Plot confusion matrices for standard (0.5), F1, F2, and SE@95SP thresholds."""
	y_true = pred_df["y_true"]
	
	threshold_types = [
		("standard", "Standard (0.5)", "y_pred_standard"),
		("f1", "F1", "y_pred_f1"),
		("f2", "F2", "y_pred_f2"),
		("se_at_95sp", "SE@95SP", "y_pred_se_at_95sp"),
	]
	
	for metric_key, metric_label, pred_col in threshold_types:
		if pred_col not in pred_df.columns:
			continue
		
		y_pred = pred_df[pred_col]
		cm, cm_norm = _compute_confusion(y_true, y_pred)
		
		# Counts plot
		fig_cm_counts, ax_cm_counts = plt.subplots(figsize=(5, 4))
		_plot_confusion(ax_cm_counts, cm, cm_norm, f"CNN {split_name} {metric_label} (counts)", cm, "d")
		fig_cm_counts.tight_layout()
		fig_cm_counts.savefig(plots_dir / f"confusion_matrix_{metric_key}_counts.png", dpi=200)
		plt.close(fig_cm_counts)
		
		# Percent plot
		percent_labels = np.vectorize(_format_percent)(cm_norm)
		fig_cm_pct, ax_cm_pct = plt.subplots(figsize=(5, 4))
		_plot_confusion(ax_cm_pct, cm, cm_norm, f"CNN {split_name} {metric_label} (percent)", percent_labels, "")
		fig_cm_pct.tight_layout()
		fig_cm_pct.savefig(plots_dir / f"confusion_matrix_{metric_key}_percent.png", dpi=200)
		plt.close(fig_cm_pct)


def _plot_history(ax, history: dict, label: str):
	ax.plot(history["train_loss"], label=f"{label} train")
	ax.plot(history["val_loss"], label=f"{label} val")
	ax.set_xlabel("Epoch")
	ax.set_ylabel("Loss")
	ax.legend()


def _format_percent(value: float) -> str:
	percent = value * 100.0
	return f"{percent:.1f}%"


def run_results(config_path: str | None = None) -> None:
	cfg = load_config(config_path)
	runs_cfg = cfg.get("runs", {})
	run_id = runs_cfg.get("cnn") or runs_cfg.get("default")

	run_dir = resolve_run_dir(cfg["paths"]["results_dir"], "cnn", run_id)
	if not run_dir.exists():
		raise FileNotFoundError(f"Run directory not found: {run_dir}")

	plots_dir = run_dir / "plots"
	ensure_dir(str(plots_dir))
	test_cmatrix_dir = plots_dir / "test_cmatrix"
	val_cmatrix_dir = plots_dir / "val_cmatrix"
	ensure_dir(str(test_cmatrix_dir))
	ensure_dir(str(val_cmatrix_dir))

	cnn_df = _load_predictions(run_dir)
	val_df = _load_val_predictions(run_dir)
	metrics = _load_test_metrics(run_dir)

	fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
	fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
	_plot_roc_pr(ax_roc, ax_pr, cnn_df["y_true"], cnn_df["y_prob"], "CNN")
	ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
	ax_roc.set_xlabel("FPR")
	ax_roc.set_ylabel("TPR")
	ax_roc.legend()
	ax_pr.set_xlabel("Recall")
	ax_pr.set_ylabel("Precision")
	ax_pr.legend()
	fig_roc.tight_layout()
	fig_pr.tight_layout()
	fig_roc.savefig(plots_dir / "roc_curve.png", dpi=200)
	fig_pr.savefig(plots_dir / "pr_curve.png", dpi=200)
	plt.close(fig_roc)
	plt.close(fig_pr)

	# Plot confusion matrices for all four thresholds in test and validation splits.
	_plot_all_confusion_matrices(test_cmatrix_dir, cnn_df, "test")
	_plot_all_confusion_matrices(val_cmatrix_dir, val_df, "val")

	history_path = run_dir / "history.json"
	if history_path.exists():
		with open(history_path, "r", encoding="utf-8") as handle:
			history = json.load(handle)
		fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
		_plot_history(ax_hist, history, "CNN")
		fig_hist.tight_layout()
		fig_hist.savefig(plots_dir / "train_val_loss.png", dpi=200)
		plt.close(fig_hist)


if __name__ == "__main__":
	run_results()
