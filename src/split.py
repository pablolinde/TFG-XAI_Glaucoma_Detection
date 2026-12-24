from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from utils import ensure_dir, load_config
from fix_labels import SYMPTOMS


def _load_base_dataframe(data_root: str) -> pd.DataFrame:
	processed = Path(data_root) / "JustRAIGS_processed.csv"
	if processed.exists():
		return pd.read_csv(processed)
	from fix_labels import generate_processed_csv

	labels_path = Path(data_root) / "JustRAIGS_Train_labels.csv"
	if not labels_path.exists():
		raise FileNotFoundError("Could not find JustRAIGS_processed.csv or labels CSV.")

	generate_processed_csv(input_csv=labels_path, output_csv=processed)
	return pd.read_csv(processed)


def _ensure_group_id(df: pd.DataFrame) -> pd.DataFrame:
	if "group_id" in df.columns:
		return df
	if "Eye ID" in df.columns and "Fellow Eye ID" in df.columns:
		df = df.copy()
		df["group_id"] = df.apply(
			lambda row: "|".join(sorted([str(row["Eye ID"]), str(row["Fellow Eye ID"]) ])),
			axis=1,
		)
		return df
	return df


def _stratified_group_split(
	df: pd.DataFrame,
	label_col: str,
	group_col: str,
	ratios: Tuple[float, float, float],
	seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	train_ratio, val_ratio, test_ratio = ratios
	if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
		raise ValueError("Split ratios must sum to 1.0")

	group_df = df.groupby(group_col)[label_col].max().reset_index()
	groups = group_df[group_col].values
	labels = group_df[label_col].values

	sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
	train_idx, test_idx = next(sss1.split(groups, labels))
	train_groups = groups[train_idx]
	test_groups = groups[test_idx]

	train_df = df[df[group_col].isin(train_groups)].copy()
	test_df = df[df[group_col].isin(test_groups)].copy()

	val_size = val_ratio / (train_ratio + val_ratio)
	group_df_train = group_df[group_df[group_col].isin(train_groups)]
	groups_train = group_df_train[group_col].values
	labels_train = group_df_train[label_col].values
	sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
	train_idx2, val_idx2 = next(sss2.split(groups_train, labels_train))
	final_train_groups = groups_train[train_idx2]
	val_groups = groups_train[val_idx2]

	final_train_df = df[df[group_col].isin(final_train_groups)].copy()
	val_df = df[df[group_col].isin(val_groups)].copy()

	return final_train_df, val_df, test_df


def _stratified_split(
	df: pd.DataFrame,
	label_col: str,
	ratios: Tuple[float, float, float],
	seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	train_ratio, val_ratio, test_ratio = ratios
	sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
	train_idx, test_idx = next(sss1.split(df, df[label_col]))
	train_df = df.iloc[train_idx].copy()
	test_df = df.iloc[test_idx].copy()

	val_size = val_ratio / (train_ratio + val_ratio)
	sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
	train_idx2, val_idx2 = next(sss2.split(train_df, train_df[label_col]))
	final_train_df = train_df.iloc[train_idx2].copy()
	val_df = train_df.iloc[val_idx2].copy()
	return final_train_df, val_df, test_df


def _group_split(
	df: pd.DataFrame,
	group_col: str,
	ratios: Tuple[float, float, float],
	seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	train_ratio, val_ratio, test_ratio = ratios
	gss1 = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
	train_idx, test_idx = next(gss1.split(df, groups=df[group_col]))
	train_df = df.iloc[train_idx].copy()
	test_df = df.iloc[test_idx].copy()

	val_size = val_ratio / (train_ratio + val_ratio)
	gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
	train_idx2, val_idx2 = next(gss2.split(train_df, groups=train_df[group_col]))
	final_train_df = train_df.iloc[train_idx2].copy()
	val_df = train_df.iloc[val_idx2].copy()
	return final_train_df, val_df, test_df


def run_split(config_path: str | None = None) -> None:
	cfg = load_config(config_path)
	paths = cfg["paths"]
	split_cfg = cfg.get("split_generation", {})
	ratios = (
		split_cfg.get("train_ratio", 0.70),
		split_cfg.get("val_ratio", 0.15),
		split_cfg.get("test_ratio", 0.15),
	)
	train_cfg = cfg.get("train", {})
	if isinstance(train_cfg, dict) and "cnn" in train_cfg:
		seed = train_cfg["cnn"].get("seed", 42)
	else:
		seed = train_cfg.get("seed", 42) if isinstance(train_cfg, dict) else 42

	df = _load_base_dataframe(paths["data_root"])
	df = _ensure_group_id(df)
	if "target_main" not in df.columns:
		df["target_main"] = (df["Final Label"].astype(str).str.upper() == "RG").astype(int)

	if "group_id" in df.columns:
		train_df, val_df, test_df = _stratified_group_split(
			df, "target_main", "group_id", ratios, seed
		)
	else:
		train_df, val_df, test_df = _stratified_split(df, "target_main", ratios, seed)

	splits_dir = Path(paths["splits_dir"])
	ensure_dir(str(splits_dir))
	train_df.to_csv(splits_dir / "train_split.csv", index=False)
	val_df.to_csv(splits_dir / "val_split.csv", index=False)
	test_df.to_csv(splits_dir / "test_split.csv", index=False)


def run_split_multilabel(config_path: str | None = None) -> None:
	cfg = load_config(config_path)
	paths = cfg["paths"]
	split_cfg = cfg.get("split_generation", {})
	ratios = (
		split_cfg.get("train_ratio", 0.70),
		split_cfg.get("val_ratio", 0.15),
		split_cfg.get("test_ratio", 0.15),
	)
	train_cfg = cfg.get("train", {})
	if isinstance(train_cfg, dict) and "vit_multilabel" in train_cfg:
		seed = train_cfg["vit_multilabel"].get("seed", 42)
	else:
		seed = train_cfg.get("seed", 42) if isinstance(train_cfg, dict) else 42

	df = _load_base_dataframe(paths["data_root"])
	df = _ensure_group_id(df)
	if "target_main" not in df.columns:
		df["target_main"] = (df["Final Label"].astype(str).str.upper() == "RG").astype(int)

	# RG-only subset for multi-label training.
	df = df[df["target_main"] == 1].copy()

	label_cols = cfg.get("multilabel", {}).get(
		"label_columns",
		[f"target_{symptom}" for symptom in SYMPTOMS],
	)
	available_cols = [c for c in label_cols if c in df.columns]
	if not available_cols:
		raise KeyError("No target_* columns found for multi-label split generation.")

	label_values = df[available_cols].apply(pd.to_numeric, errors="coerce")
	df["symptom_present"] = (label_values >= 0.5).any(axis=1).astype(int)

	try:
		train_df, val_df, test_df = _stratified_group_split(
			df, "symptom_present", "group_id", ratios, seed
		)
	except ValueError:
		train_df, val_df, test_df = _group_split(df, "group_id", ratios, seed)

	splits_cfg = cfg.get("splits_multilabel", {})
	train_path = Path(splits_cfg.get("train_csv", Path(paths["data_root"]) / "train_split_multilabel.csv"))
	val_path = Path(splits_cfg.get("val_csv", Path(paths["data_root"]) / "val_split_multilabel.csv"))
	test_path = Path(splits_cfg.get("test_csv", Path(paths["data_root"]) / "test_split_multilabel.csv"))

	for path in (train_path, val_path, test_path):
		ensure_dir(str(path.parent))

	train_df.to_csv(train_path, index=False)
	val_df.to_csv(val_path, index=False)
	test_df.to_csv(test_path, index=False)


if __name__ == "__main__":
	run_split()
