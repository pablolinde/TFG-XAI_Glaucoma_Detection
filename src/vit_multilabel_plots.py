from __future__ import annotations

from pathlib import Path

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from metrics import compute_multilabel_pr_auc
from utils import ensure_dir, load_config, resolve_run_dir


def _load_predictions(run_dir: Path, split: str) -> dict:
	pred_path = run_dir / f"{split}_predictions.csv"
	if not pred_path.exists():
		raise FileNotFoundError(f"Missing predictions: {pred_path}")
	return pd.read_csv(pred_path)


def _load_label_names(run_dir: Path, pred_df) -> list[str]:
	meta_path = run_dir / "best_meta.json"
	if meta_path.exists():
		with open(meta_path, "r", encoding="utf-8") as handle:
			meta = json.load(handle)
		label_names = meta.get("label_names")
		if isinstance(label_names, list) and label_names:
			return [str(name) for name in label_names]

	cols = [c for c in pred_df.columns if c.startswith("y_true_")]
	names = [c.replace("y_true_", "") for c in cols]
	return sorted(names)


def _extract_arrays(pred_df, label_names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	y_true = []
	y_prob = []
	mask = []
	for name in label_names:
		y_true.append(pred_df[f"y_true_{name}"].to_numpy())
		y_prob.append(pred_df[f"y_prob_{name}"].to_numpy())
		mask_col = f"mask_{name}"
		if mask_col in pred_df.columns:
			mask.append(pred_df[mask_col].to_numpy())
		else:
			mask.append(np.ones_like(y_true[-1]))
	return (
		np.stack(y_true, axis=1).astype(float),
		np.stack(y_prob, axis=1).astype(float),
		np.stack(mask, axis=1).astype(float),
	)


def _plot_pr_curves(ax, y_true, y_prob, mask, label_names, title: str):
	plotted = False
	for idx, name in enumerate(label_names):
		valid = mask[:, idx] > 0.5
		if not np.any(valid):
			continue
		y_true_k = y_true[valid, idx]
		if np.unique(y_true_k).size < 2:
			continue
		precision, recall, _ = precision_recall_curve(y_true_k, y_prob[valid, idx])
		pr_auc = auc(recall, precision)
		ax.plot(recall, precision, label=f"{name} ({pr_auc:.3f})")
		plotted = True

	ax.set_xlabel("Recall")
	ax.set_ylabel("Precision")
	ax.set_title(title)
	if plotted:
		ax.legend(fontsize=8, loc="best")


def _plot_roc_curves(ax, y_true, y_prob, mask, label_names, title: str):
	plotted = False
	for idx, name in enumerate(label_names):
		valid = mask[:, idx] > 0.5
		if not np.any(valid):
			continue
		y_true_k = y_true[valid, idx]
		if np.unique(y_true_k).size < 2:
			continue
		fpr, tpr, _ = roc_curve(y_true_k, y_prob[valid, idx])
		roc_auc = auc(fpr, tpr)
		ax.plot(fpr, tpr, label=f"{name} ({roc_auc:.3f})")
		plotted = True

	ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
	ax.set_xlabel("FPR")
	ax.set_ylabel("TPR")
	ax.set_title(title)
	if plotted:
		ax.legend(fontsize=8, loc="best")


def _plot_pr_auc_bar(ax, pr_auc: list[float], label_names: list[str], title: str) -> None:
	values = np.array(pr_auc, dtype=float)
	ax.bar(label_names, values, color="#4C72B0")
	ax.set_ylim(0.0, 1.0)
	ax.set_ylabel("PR-AUC")
	ax.set_title(title)
	ax.tick_params(axis="x", rotation=45)


def _load_metrics(run_dir: Path, split: str) -> dict:
	metrics_path = run_dir / f"{split}_metrics.json"
	if not metrics_path.exists():
		return {}
	with open(metrics_path, "r", encoding="utf-8") as handle:
		return json.load(handle)


def _compute_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
	row_sums = cm.sum(axis=1, keepdims=True).astype(float)
	row_sums[row_sums == 0.0] = 1.0
	cm_norm = cm / row_sums
	return cm, cm_norm


def _format_cell(cm: np.ndarray, cm_norm: np.ndarray, i: int, j: int) -> str:
	return f"{cm[i, j]}\n{cm_norm[i, j] * 100.0:.1f}%"


def _plot_confusion_grid(
	plots_dir: Path,
	pred_df,
	label_names: list[str],
	thresholds: dict,
	split_name: str,
	metric_label: str,
	file_tag: str,
) -> None:
	cols = 5
	rows = int(np.ceil(len(label_names) / cols))
	# Create a grid for heatmaps and a reserved narrow column for the colorbar
	fig = plt.figure(figsize=(cols * 3.2 + 2.2, rows * 3.2), constrained_layout=False)
	# Reserve an extra column on the right for the colorbar
	gs = fig.add_gridspec(rows, cols + 1, width_ratios=[1.0] * cols + [0.06])
	axes = []
	for r in range(rows):
		for c in range(cols):
			axes.append(fig.add_subplot(gs[r, c]))
	# Axis for colorbar spanning all rows
	color_ax = fig.add_subplot(gs[:, -1])

	first_heatmap = None
	for idx, name in enumerate(label_names):
		ax = axes[idx]
		threshold = thresholds.get(name)
		mask_col = f"mask_{name}"
		valid = pred_df[mask_col].to_numpy() > 0.5 if mask_col in pred_df.columns else None
		if threshold is None or valid is None or not np.any(valid):
			ax.axis("off")
			ax.set_title(name)
			ax.text(0.5, 0.5, "N/A", ha="center", va="center")
			continue

		y_true = pred_df.loc[valid, f"y_true_{name}"].to_numpy().astype(int)
		y_prob = pred_df.loc[valid, f"y_prob_{name}"].to_numpy().astype(float)
		y_pred = (y_prob >= threshold).astype(int)
		cm, cm_norm = _compute_confusion(y_true, y_pred)
		annot = np.array([
			[_format_cell(cm, cm_norm, 0, 0), _format_cell(cm, cm_norm, 0, 1)],
			[_format_cell(cm, cm_norm, 1, 0), _format_cell(cm, cm_norm, 1, 1)],
		])
		hm = sns.heatmap(
			cm_norm,
			annot=annot,
			fmt="",
			cmap="Blues",
			vmin=0.0,
			vmax=1.0,
			ax=ax,
				cbar=False,
		)
		if first_heatmap is None:
			first_heatmap = hm
		ax.set_title(name)
		ax.set_xlabel("Pred")
		ax.set_ylabel("True")

	for idx in range(len(label_names), len(axes)):
		axes[idx].axis("off")
	# Place a single colorbar to the right in the reserved column
	if first_heatmap is not None:
		fig.colorbar(
			first_heatmap.collections[0],
			cax=color_ax,
			label='Row-normalized',
		)
		# Adjust spacing to avoid overlap between colorbar and rightmost heatmaps
		fig.subplots_adjust(left=0.03, right=0.96, top=0.92, bottom=0.05, hspace=0.45, wspace=0.35)
	else:
		fig.subplots_adjust(left=0.03, right=0.98, top=0.92, bottom=0.05)

	fig.suptitle(f"ViT Multi-Label {split_name} Confusion Matrices ({metric_label})")
	fig.savefig(plots_dir / f"confusion_matrices_{file_tag}_{split_name}.png", dpi=200)
	plt.close(fig)


def _plot_history(ax, history: dict) -> None:
	if "train_loss" in history:
		ax.plot(history["train_loss"], label="train")
	if "val_loss" in history:
		ax.plot(history["val_loss"], label="val")
	ax.set_xlabel("Epoch")
	ax.set_ylabel("Loss")
	ax.legend()


def _plot_binary_confusions(plots_dir: Path, pred_df, split_name: str) -> None:
	threshold_types = [
		("standard", "Standard (0.5)", "y_pred_standard"),
		("f1", "F1", "y_pred_f1"),
		("f2", "F2", "y_pred_f2"),
		("se_at_95sp", "SE@95SP", "y_pred_se_at_95sp"),
	]
	for metric_key, metric_label, pred_col in threshold_types:
		if pred_col not in pred_df.columns:
			continue
		y_true = pred_df["y_true"].to_numpy()
		y_pred = pred_df[pred_col].to_numpy()
		cm, cm_norm = _compute_confusion(y_true, y_pred)
		annot = np.array([
			[_format_cell(cm, cm_norm, 0, 0), _format_cell(cm, cm_norm, 0, 1)],
			[_format_cell(cm, cm_norm, 1, 0), _format_cell(cm, cm_norm, 1, 1)],
		])
		fig, ax = plt.subplots(figsize=(5, 4))
		sns.heatmap(
			cm_norm,
			annot=annot,
			fmt="",
			cmap="Blues",
			vmin=0.0,
			vmax=1.0,
			ax=ax,
			cbar_kws={"label": "Row-normalized"},
		)
		ax.set_xlabel("Pred")
		ax.set_ylabel("True")
		ax.set_title(f"{split_name} {metric_label}")
		fig.tight_layout()
		fig.savefig(plots_dir / f"confusion_matrix_{metric_key}_{split_name}.png", dpi=200)
		plt.close(fig)


def _load_binary_predictions(run_dir: Path, split: str) -> pd.DataFrame:
	pred_path = run_dir / f"{split}_predictions.csv"
	if not pred_path.exists():
		raise FileNotFoundError(f"Missing predictions: {pred_path}")
	return pd.read_csv(pred_path)


def _plot_roc_pr(ax_roc, ax_pr, y_true, y_prob, label: str):
	fpr, tpr, _ = roc_curve(y_true, y_prob)
	roc_auc = auc(fpr, tpr)
	ax_roc.plot(fpr, tpr, label=f"{label} (AUC {roc_auc:.3f})")

	precision, recall, _ = precision_recall_curve(y_true, y_prob)
	pr_auc = auc(recall, precision)
	ax_pr.plot(recall, precision, label=f"{label} (AUC {pr_auc:.3f})")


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


def _format_percent(value: float) -> str:
	percent = value * 100.0
	return f"{percent:.1f}%"


def _plot_all_confusion_matrices(plots_dir: Path, pred_df: pd.DataFrame, split_name: str, title_prefix: str) -> None:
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

		fig_cm_counts, ax_cm_counts = plt.subplots(figsize=(5, 4))
		_plot_confusion(
			ax_cm_counts,
			cm,
			cm_norm,
			f"{title_prefix} {split_name} {metric_label} (counts)",
			cm,
			"d",
		)
		fig_cm_counts.tight_layout()
		fig_cm_counts.savefig(plots_dir / f"confusion_matrix_{metric_key}_counts.png", dpi=200)
		plt.close(fig_cm_counts)

		percent_labels = np.vectorize(_format_percent)(cm_norm)
		fig_cm_pct, ax_cm_pct = plt.subplots(figsize=(5, 4))
		_plot_confusion(
			ax_cm_pct,
			cm,
			cm_norm,
			f"{title_prefix} {split_name} {metric_label} (percent)",
			percent_labels,
			"",
		)
		fig_cm_pct.tight_layout()
		fig_cm_pct.savefig(plots_dir / f"confusion_matrix_{metric_key}_percent.png", dpi=200)
		plt.close(fig_cm_pct)


def run_results(config_path: str | None = None, symptom: str | None = None, run_id: str | None = None) -> None:
	cfg = load_config(config_path)
	if symptom:
		symptom_key = symptom.strip().upper()
		run_dir = resolve_run_dir(
			cfg["paths"]["results_dir"],
			f"vit_multilabel/{symptom_key}",
			run_id,
		)
		if not run_dir.exists():
			raise FileNotFoundError(f"Run directory not found: {run_dir}")

		plots_dir = run_dir / "plots"
		ensure_dir(str(plots_dir))
		test_cmatrix_dir = plots_dir / "test_cmatrix"
		val_cmatrix_dir = plots_dir / "val_cmatrix"
		ensure_dir(str(test_cmatrix_dir))
		ensure_dir(str(val_cmatrix_dir))

		test_df = _load_binary_predictions(run_dir, "test")
		val_df = _load_binary_predictions(run_dir, "val")

		fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
		fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
		_plot_roc_pr(ax_roc, ax_pr, test_df["y_true"], test_df["y_prob"], symptom_key)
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

		_plot_all_confusion_matrices(test_cmatrix_dir, test_df, "test", symptom_key)
		_plot_all_confusion_matrices(val_cmatrix_dir, val_df, "val", symptom_key)

		history_path = run_dir / "history.json"
		if history_path.exists():
			with open(history_path, "r", encoding="utf-8") as handle:
				history = json.load(handle)
			fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
			_plot_history(ax_hist, history)
			fig_hist.tight_layout()
			fig_hist.savefig(plots_dir / "train_val_loss.png", dpi=200)
			plt.close(fig_hist)
		return

	runs_cfg = cfg.get("runs", {})
	selected_run = run_id or runs_cfg.get("vit_multilabel") or runs_cfg.get("default")

	run_dir = resolve_run_dir(cfg["paths"]["results_dir"], "vit_multilabel", selected_run)
	if not run_dir.exists():
		raise FileNotFoundError(f"Run directory not found: {run_dir}")

	plots_dir = run_dir / "plots"
	ensure_dir(str(plots_dir))

	test_df = _load_predictions(run_dir, "test")
	val_df = _load_predictions(run_dir, "val")
	val_metrics = _load_metrics(run_dir, "val")

	label_names = _load_label_names(run_dir, test_df)
	test_true, test_prob, test_mask = _extract_arrays(test_df, label_names)
	val_true, val_prob, val_mask = _extract_arrays(val_df, label_names)

	test_pr_auc, test_macro = compute_multilabel_pr_auc(test_true, test_prob, test_mask)
	val_pr_auc, val_macro = compute_multilabel_pr_auc(val_true, val_prob, val_mask)

	fig_pr, ax_pr = plt.subplots(figsize=(7, 5))
	_plot_pr_curves(
		ax_pr,
		test_true,
		test_prob,
		test_mask,
		label_names,
		title=f"ViT Multi-Label PR Curves (macro {test_macro:.3f})",
	)
	fig_pr.tight_layout()
	fig_pr.savefig(plots_dir / "pr_curve.png", dpi=200)
	plt.close(fig_pr)

	fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
	_plot_roc_curves(
		ax_roc,
		test_true,
		test_prob,
		test_mask,
		label_names,
		title="ViT Multi-Label ROC Curves",
	)
	fig_roc.tight_layout()
	fig_roc.savefig(plots_dir / "roc_curve.png", dpi=200)
	plt.close(fig_roc)

	fig_pr_bar, ax_pr_bar = plt.subplots(figsize=(8, 4))
	_plot_pr_auc_bar(ax_pr_bar, test_pr_auc, label_names, "Test PR-AUC per class")
	fig_pr_bar.tight_layout()
	fig_pr_bar.savefig(plots_dir / "test_pr_auc_bar.png", dpi=200)
	plt.close(fig_pr_bar)

	fig_val_bar, ax_val_bar = plt.subplots(figsize=(8, 4))
	_plot_pr_auc_bar(ax_val_bar, val_pr_auc, label_names, "Val PR-AUC per class")
	fig_val_bar.tight_layout()
	fig_val_bar.savefig(plots_dir / "val_pr_auc_bar.png", dpi=200)
	plt.close(fig_val_bar)

	thresholds_block = val_metrics.get("decision_thresholds", {})
	se95_thresholds = val_metrics.get("se_at_95sp", {}).get("thresholds", {})
	if se95_thresholds and "se_at_95sp" not in thresholds_block:
		thresholds_block["se_at_95sp"] = se95_thresholds
	if "fixed_0.5" not in thresholds_block:
		thresholds_block["fixed_0.5"] = {name: 0.5 for name in label_names}

	metric_specs = [
		("fixed_0.5", "0.5"),
		("f1", "F1"),
		("f2", "F2"),
		("se_at_95sp", "SE@95SP"),
	]
	for key, label in metric_specs:
		thresholds = thresholds_block.get(key)
		if not isinstance(thresholds, dict) or not thresholds:
			continue
		_plot_confusion_grid(
			plots_dir,
			test_df,
			label_names,
			thresholds,
			"test",
			label,
			key,
		)
		_plot_confusion_grid(
			plots_dir,
			val_df,
			label_names,
			thresholds,
			"val",
			label,
			key,
		)

	history_path = run_dir / "history.json"
	if history_path.exists():
		with open(history_path, "r", encoding="utf-8") as handle:
			history = json.load(handle)
		fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
		_plot_history(ax_hist, history)
		fig_hist.tight_layout()
		fig_hist.savefig(plots_dir / "train_val_loss.png", dpi=200)
		plt.close(fig_hist)


def main() -> None:
	import argparse

	parser = argparse.ArgumentParser(description="Plot vit multilabel results")
	parser.add_argument("--symptom", "--sintoma", dest="symptom", help="Symptom code (e.g., DH)")
	parser.add_argument("--config", dest="config_path", help="Path to configs.yaml")
	parser.add_argument("--run-id", dest="run_id", help="Run id to plot")
	args = parser.parse_args()

	run_results(config_path=args.config_path, symptom=args.symptom, run_id=args.run_id)


if __name__ == "__main__":
	main()
