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
		_plot_confusion(ax_cm_counts, cm, cm_norm, f"ViT {split_name} {metric_label} (counts)", cm, "d")
		fig_cm_counts.tight_layout()
		fig_cm_counts.savefig(plots_dir / f"confusion_matrix_{metric_key}_counts.png", dpi=200)
		plt.close(fig_cm_counts)
		
		# Percent plot
		percent_labels = np.vectorize(_format_percent)(cm_norm)
		fig_cm_pct, ax_cm_pct = plt.subplots(figsize=(5, 4))
		_plot_confusion(ax_cm_pct, cm, cm_norm, f"ViT {split_name} {metric_label} (percent)", percent_labels, "")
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
	run_id = runs_cfg.get("vit") or runs_cfg.get("default")

	run_dir = resolve_run_dir(cfg["paths"]["results_dir"], "vit", run_id)
	if not run_dir.exists():
		raise FileNotFoundError(f"Run directory not found: {run_dir}")

	plots_dir = run_dir / "plots"
	ensure_dir(str(plots_dir))
	test_cmatrix_dir = plots_dir / "test_cmatrix"
	val_cmatrix_dir = plots_dir / "val_cmatrix"
	ensure_dir(str(test_cmatrix_dir))
	ensure_dir(str(val_cmatrix_dir))

	vit_df = _load_predictions(run_dir)
	val_df = _load_val_predictions(run_dir)
	metrics = _load_test_metrics(run_dir)

	fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
	fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
	_plot_roc_pr(ax_roc, ax_pr, vit_df["y_true"], vit_df["y_prob"], "ViT")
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
	_plot_all_confusion_matrices(test_cmatrix_dir, vit_df, "test")
	_plot_all_confusion_matrices(val_cmatrix_dir, val_df, "val")

	history_path = run_dir / "history.json"
	if history_path.exists():
		with open(history_path, "r", encoding="utf-8") as handle:
			history = json.load(handle)
		fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
		_plot_history(ax_hist, history, "ViT")
		fig_hist.tight_layout()
		fig_hist.savefig(plots_dir / "train_val_loss.png", dpi=200)
		plt.close(fig_hist)

	# ---- Uncertainty plots (only when uncertainty columns exist) ----
	has_uncertainty = "predictive_entropy" in vit_df.columns
	if has_uncertainty:
		unc_dir = plots_dir / "uncertainty"
		ensure_dir(str(unc_dir))
		pred_col = "y_pred_se_at_95sp" if "y_pred_se_at_95sp" in vit_df.columns else "y_pred"

		_plot_reliability_diagram(unc_dir, vit_df)
		_plot_uncertainty_distribution(unc_dir, vit_df, "predictive_entropy", pred_col)
		_plot_uncertainty_distribution(unc_dir, vit_df, "epistemic_uncertainty", pred_col)
		if "aleatoric_uncertainty" in vit_df.columns:
			_plot_uncertainty_distribution(unc_dir, vit_df, "aleatoric_uncertainty", pred_col)
		_plot_rejection_curve(unc_dir, vit_df, "predictive_entropy", pred_col)
		_plot_rejection_curve(unc_dir, vit_df, "epistemic_uncertainty", pred_col)
		print(f"Uncertainty plots saved to: {unc_dir}")


# =========================================================================
#  UNCERTAINTY PLOTS
# =========================================================================

def _plot_reliability_diagram(
	plots_dir: Path, pred_df: pd.DataFrame, n_bins: int = 10
) -> None:
	"""Reliability / calibration diagram with ECE.

	X-axis: mean predicted confidence per bin.
	Y-axis: observed fraction of positives (accuracy).
	Includes a bar histogram showing sample count per bin.
	"""
	y_true = pred_df["y_true"].to_numpy()
	y_prob = pred_df["y_prob"].to_numpy()

	# Confidence = max(p, 1-p) for binary classification
	confidence = np.where(y_prob >= 0.5, y_prob, 1.0 - y_prob)
	y_pred = (y_prob >= 0.5).astype(int)
	correct = (y_pred == y_true).astype(float)

	bin_edges = np.linspace(0.5, 1.0, n_bins + 1)
	bin_acc = np.zeros(n_bins)
	bin_conf = np.zeros(n_bins)
	bin_count = np.zeros(n_bins)

	for i in range(n_bins):
		low, high = bin_edges[i], bin_edges[i + 1]
		if i == n_bins - 1:
			mask = (confidence >= low) & (confidence <= high)
		else:
			mask = (confidence >= low) & (confidence < high)
		if mask.sum() > 0:
			bin_acc[i] = correct[mask].mean()
			bin_conf[i] = confidence[mask].mean()
			bin_count[i] = mask.sum()

	# ECE
	total = bin_count.sum()
	ece = np.sum(bin_count / max(1, total) * np.abs(bin_acc - bin_conf))

	fig, ax1 = plt.subplots(figsize=(7, 5))
	bin_width = (bin_edges[1] - bin_edges[0]) * 0.8
	bar_positions = (bin_edges[:-1] + bin_edges[1:]) / 2

	# Bar: sample count (secondary axis)
	ax2 = ax1.twinx()
	ax2.bar(bar_positions, bin_count, width=bin_width, alpha=0.2, color="steelblue", label="Samples")
	ax2.set_ylabel("Nº de muestras", color="steelblue")
	ax2.tick_params(axis="y", labelcolor="steelblue")

	# Line: accuracy vs confidence
	ax1.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", color="gray", label="Calibración perfecta")
	ax1.plot(bar_positions, bin_acc, "o-", color="crimson", linewidth=2, markersize=6, label="Modelo")
	ax1.set_xlabel("Confianza predicha")
	ax1.set_ylabel("Precisión observada")
	ax1.set_title(f"Diagrama de Confiabilidad (ECE = {ece:.4f})")
	ax1.set_xlim(0.45, 1.05)
	ax1.set_ylim(0.0, 1.05)
	ax1.legend(loc="upper left")
	fig.tight_layout()
	fig.savefig(plots_dir / "reliability_diagram.png", dpi=200)
	plt.close(fig)


def _plot_uncertainty_distribution(
	plots_dir: Path,
	pred_df: pd.DataFrame,
	uncertainty_col: str,
	pred_col: str,
) -> None:
	"""KDE/violin plot of uncertainty levels grouped by TP/TN/FP/FN."""
	if uncertainty_col not in pred_df.columns:
		return
	if pred_col not in pred_df.columns:
		return

	y_true = pred_df["y_true"].to_numpy()
	y_pred = pred_df[pred_col].to_numpy()
	unc = pred_df[uncertainty_col].to_numpy()

	categories = {
		"VP (True Positive)": (y_true == 1) & (y_pred == 1),
		"VN (True Negative)": (y_true == 0) & (y_pred == 0),
		"FP (False Positive)": (y_true == 0) & (y_pred == 1),
		"FN (False Negative)": (y_true == 1) & (y_pred == 0),
	}
	colors = {
		"VP (True Positive)": "#2ecc71",
		"VN (True Negative)": "#3498db",
		"FP (False Positive)": "#e74c3c",
		"FN (False Negative)": "#f39c12",
	}

	fig, ax = plt.subplots(figsize=(8, 5))
	for label, mask in categories.items():
		values = unc[mask]
		if len(values) < 2:
			continue
		sns.kdeplot(values, ax=ax, label=f"{label} (n={len(values)})",
		            color=colors[label], linewidth=2, fill=True, alpha=0.15)

	col_label = uncertainty_col.replace("_", " ").title()
	ax.set_xlabel(col_label)
	ax.set_ylabel("Densidad")
	ax.set_title(f"Distribución de {col_label} por Tipo de Predicción")
	ax.legend()
	fig.tight_layout()
	safe_name = uncertainty_col.replace(" ", "_")
	fig.savefig(plots_dir / f"uncertainty_distribution_{safe_name}.png", dpi=200)
	plt.close(fig)


def _plot_rejection_curve(
	plots_dir: Path,
	pred_df: pd.DataFrame,
	uncertainty_col: str,
	pred_col: str,
) -> None:
	"""Accuracy-Rejection curve.

	Sort images by decreasing uncertainty; X = % rejected, Y = accuracy on
	the remaining images.
	"""
	if uncertainty_col not in pred_df.columns:
		return
	if pred_col not in pred_df.columns:
		return

	y_true = pred_df["y_true"].to_numpy()
	y_pred = pred_df[pred_col].to_numpy()
	unc = pred_df[uncertainty_col].to_numpy()

	# Sort by decreasing uncertainty
	order = np.argsort(-unc)
	y_true_sorted = y_true[order]
	y_pred_sorted = y_pred[order]

	n = len(y_true)
	reject_fracs = np.linspace(0.0, 0.95, 50)
	accuracies = []

	baseline_acc = float((y_pred == y_true).mean())

	for frac in reject_fracs:
		n_reject = int(frac * n)
		remaining_true = y_true_sorted[n_reject:]
		remaining_pred = y_pred_sorted[n_reject:]
		if len(remaining_true) == 0:
			accuracies.append(np.nan)
		else:
			accuracies.append(float((remaining_pred == remaining_true).mean()))

	fig, ax = plt.subplots(figsize=(7, 5))
	ax.plot(reject_fracs * 100, accuracies, "o-", color="teal", linewidth=2, markersize=3, label="Modelo")
	ax.axhline(y=baseline_acc, color="gray", linestyle="--", linewidth=1,
	           label=f"Baseline (sin rechazo) = {baseline_acc:.3f}")
	col_label = uncertainty_col.replace("_", " ").title()
	ax.set_xlabel("Imágenes rechazadas (%)")
	ax.set_ylabel("Accuracy en imágenes restantes")
	ax.set_title(f"Curva de Rechazo ({col_label})")
	ax.legend()
	ax.set_xlim(-1, 100)
	ax.set_ylim(max(0, baseline_acc - 0.1), 1.02)
	fig.tight_layout()
	safe_name = uncertainty_col.replace(" ", "_")
	fig.savefig(plots_dir / f"rejection_curve_{safe_name}.png", dpi=200)
	plt.close(fig)


def run_symptom_results(symptom: str, config_path: str | None = None) -> None:
	"""Generate plots for a symptom-specific model run."""
	from pathlib import Path
	cfg = load_config(config_path)
	symptom_key = symptom.strip().upper()

	model_dir = Path(cfg["paths"]["results_dir"]) / "vit_multilabel" / symptom_key
	latest_file = model_dir / "latest.txt"
	if not latest_file.exists():
		raise FileNotFoundError(
			f"No run found for symptom {symptom_key}. Train first."
		)
	run_id = latest_file.read_text(encoding="utf-8").strip()
	run_dir = model_dir / run_id
	if not run_dir.exists():
		raise FileNotFoundError(f"Run directory not found: {run_dir}")

	plots_dir = run_dir / "plots"
	ensure_dir(str(plots_dir))
	test_cmatrix_dir = plots_dir / "test_cmatrix"
	val_cmatrix_dir = plots_dir / "val_cmatrix"
	ensure_dir(str(test_cmatrix_dir))
	ensure_dir(str(val_cmatrix_dir))

	vit_df = _load_predictions(run_dir)
	val_df = _load_val_predictions(run_dir)
	metrics = _load_test_metrics(run_dir)

	# ROC + PR curves
	fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
	fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
	_plot_roc_pr(ax_roc, ax_pr, vit_df["y_true"], vit_df["y_prob"], symptom_key)
	ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
	ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR"); ax_roc.legend()
	ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision"); ax_pr.legend()
	fig_roc.tight_layout(); fig_pr.tight_layout()
	fig_roc.savefig(plots_dir / "roc_curve.png", dpi=200)
	fig_pr.savefig(plots_dir / "pr_curve.png", dpi=200)
	plt.close(fig_roc); plt.close(fig_pr)

	# Confusion matrices
	_plot_all_confusion_matrices(test_cmatrix_dir, vit_df, "test")
	_plot_all_confusion_matrices(val_cmatrix_dir, val_df, "val")

	# Training history (if available)
	history_path = run_dir / "history.json"
	if history_path.exists():
		with open(history_path, "r", encoding="utf-8") as handle:
			history = json.load(handle)
		fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
		_plot_history(ax_hist, history, symptom_key)
		fig_hist.tight_layout()
		fig_hist.savefig(plots_dir / "train_val_loss.png", dpi=200)
		plt.close(fig_hist)

	# Uncertainty plots (if uncertainty columns exist)
	has_uncertainty = "predictive_entropy" in vit_df.columns
	if has_uncertainty:
		unc_dir = plots_dir / "uncertainty"
		ensure_dir(str(unc_dir))
		pred_col = "y_pred_se_at_95sp" if "y_pred_se_at_95sp" in vit_df.columns else "y_pred"
		_plot_reliability_diagram(unc_dir, vit_df)
		_plot_uncertainty_distribution(unc_dir, vit_df, "predictive_entropy", pred_col)
		_plot_uncertainty_distribution(unc_dir, vit_df, "epistemic_uncertainty", pred_col)
		if "aleatoric_uncertainty" in vit_df.columns:
			_plot_uncertainty_distribution(unc_dir, vit_df, "aleatoric_uncertainty", pred_col)
		_plot_rejection_curve(unc_dir, vit_df, "predictive_entropy", pred_col)
		_plot_rejection_curve(unc_dir, vit_df, "epistemic_uncertainty", pred_col)
		print(f"Uncertainty plots saved to: {unc_dir}")
	else:
		print(f"Plots saved to: {plots_dir}")



if __name__ == "__main__":
	import argparse
	parser = argparse.ArgumentParser(description="Generate ViT result plots")
	parser.add_argument("--symptom", type=str, default=None,
	                    help="Symptom key (e.g. LD, ANRS). Omit for binary glaucoma model.")
	parser.add_argument("--config", dest="config_path", type=str, default=None,
	                    help="Path to configs.yaml")
	args = parser.parse_args()

	if args.symptom:
		run_symptom_results(args.symptom, config_path=args.config_path)
	else:
		run_results(config_path=args.config_path)
