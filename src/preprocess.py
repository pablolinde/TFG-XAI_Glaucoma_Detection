from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from tqdm import tqdm

from PVBM.DiscSegmenter import DiscSegmenter

from utils import build_run_id, ensure_dir, load_config


_WORKER_STATE = {}


def apply_clahe_rgb(img_rgb: np.ndarray, clip_limit: float, grid_size: Tuple[int, int]) -> np.ndarray:
	lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
	clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
	l_channel = lab[:, :, 0]

	# Mask out black background so CLAHE does not amplify it.
	mask = (img_rgb[:, :, 0] > 0) | (img_rgb[:, :, 1] > 0) | (img_rgb[:, :, 2] > 0)
	if mask.any():
		l_enhanced = clahe.apply(l_channel)
		l_channel = np.where(mask, l_enhanced, l_channel)
	else:
		l_channel = clahe.apply(l_channel)

	lab[:, :, 0] = l_channel
	return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def crop_around_center(img_rgb: np.ndarray, center: Tuple[int, int], crop_size: int) -> np.ndarray:
	h, w = img_rgb.shape[:2]
	cy, cx = center
	hs = crop_size // 2

	y1 = max(cy - hs, 0)
	y2 = min(cy + hs, h)
	x1 = max(cx - hs, 0)
	x2 = min(cx + hs, w)
	crop = img_rgb[y1:y2, x1:x2]

	pad_top = max(0, hs - cy)
	pad_left = max(0, hs - cx)
	pad_bottom = max(0, (cy + hs) - h)
	pad_right = max(0, (cx + hs) - w)

	if pad_top or pad_bottom or pad_left or pad_right:
		crop = cv2.copyMakeBorder(
			crop,
			pad_top,
			pad_bottom,
			pad_left,
			pad_right,
			borderType=cv2.BORDER_CONSTANT,
			value=(0, 0, 0),
		)

	if crop.shape[0] != crop_size or crop.shape[1] != crop_size:
		crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_CUBIC)
	return crop


def locate_disc_center(mask: np.ndarray, fallback_center: Tuple[int, int]) -> Tuple[int, int]:
	if mask.ndim == 3:
		mask = mask[:, :, 0]
	ys, xs = np.where(mask > 0)
	if len(xs) == 0 or len(ys) == 0:
		return fallback_center
	cx = int((xs.min() + xs.max()) / 2)
	cy = int((ys.min() + ys.max()) / 2)
	return cy, cx


def _build_session(model_path: str, use_gpu: bool) -> tuple[ort.InferenceSession, str]:
	providers = ["CPUExecutionProvider"]
	if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
		providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

	sess_options = ort.SessionOptions()
	sess_options.intra_op_num_threads = 1
	sess_options.inter_op_num_threads = 1

	session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
	input_name = session.get_inputs()[0].name
	return session, input_name


def _init_worker(model_path: str, use_gpu: bool, img_size: int, dataset_cfg: Dict) -> None:
	cv2.setNumThreads(0)
	session, input_name = _build_session(model_path, use_gpu)
	_WORKER_STATE["session"] = session
	_WORKER_STATE["input_name"] = input_name
	_WORKER_STATE["img_size"] = img_size
	_WORKER_STATE["dataset_cfg"] = dataset_cfg


def _to_tensor(image: Image.Image) -> np.ndarray:
	arr = np.asarray(image).astype(np.float32) / 255.0
	arr = arr.transpose(2, 0, 1)
	mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
	std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
	arr = (arr - mean) / std
	return arr


def _segment_batch(images: List[Image.Image]) -> List[np.ndarray]:
	session: ort.InferenceSession = _WORKER_STATE["session"]
	input_name: str = _WORKER_STATE["input_name"]
	img_size: int = _WORKER_STATE["img_size"]

	original_sizes = [img.size for img in images]
	resized = [img.resize((img_size, img_size), resample=Image.BILINEAR) for img in images]
	batch = np.stack([_to_tensor(img) for img in resized], axis=0)

	outputs = session.run(None, {input_name: batch})
	masks = outputs[0][:, 0] > 0
	masks = masks.astype(np.uint8) * 255

	resized_masks = []
	for mask, size in zip(masks, original_sizes):
		mask_img = Image.fromarray(mask)
		mask_resized = mask_img.resize(size, resample=Image.NEAREST)
		resized_masks.append(np.array(mask_resized))
	return resized_masks


def _save_processed(processed: np.ndarray, cache_path: Path, dataset_cfg: Dict) -> None:
	ensure_dir(str(cache_path.parent))
	image = Image.fromarray(processed)
	if dataset_cfg.get("cache_format", "jpg").lower() == "jpg":
		image.save(cache_path, format="JPEG", quality=dataset_cfg.get("cache_quality", 95))
	else:
		image.save(cache_path)


def _process_chunk(chunk: List[Tuple[str, str, str]]) -> int:
	dataset_cfg = _WORKER_STATE["dataset_cfg"]
	crop_size = dataset_cfg["crop_size"]
	output_size = dataset_cfg["image_size"]
	clahe_clip = dataset_cfg["clahe_clip"]
	clahe_grid = tuple(dataset_cfg["clahe_grid"])

	images = []
	meta = []
	for eye_id, image_path, cache_path in chunk:
		cache_file = Path(cache_path)
		if cache_file.exists():
			continue
		try:
			image = Image.open(image_path).convert("RGB")
		except Exception:
			continue
		images.append(image)
		meta.append((eye_id, image_path, cache_file))

	if not images:
		return 0

	try:
		masks = _segment_batch(images)
	except Exception as e:
		# Log the error and skip this chunk
		print(f"Error in _segment_batch for chunk: {e}")
		return 0

	processed_count = 0
	for image, mask, (_, _, cache_file) in zip(images, masks, meta):
		try:
			img_rgb = np.array(image)
			center = locate_disc_center(mask, (img_rgb.shape[0] // 2, img_rgb.shape[1] // 2))
			crop = crop_around_center(img_rgb, center, crop_size)
			resized = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_CUBIC)
			processed = apply_clahe_rgb(resized, clip_limit=clahe_clip, grid_size=clahe_grid)
			_save_processed(processed, cache_file, dataset_cfg)
			processed_count += 1
		except Exception as e:
			print(f"Error processing image {cache_file}: {e}")
			continue

	return processed_count


def _load_multilabel_splits(cfg: Dict) -> pd.DataFrame:
	splits = cfg.get("splits_multilabel", {})
	split_paths = [
		splits["train_csv"],
		splits["val_csv"],
		splits["test_csv"],
	]
	frames = []
	for path in split_paths:
		path_obj = Path(path)
		if path_obj.exists():
			frames.append(pd.read_csv(path))
	if not frames:
		raise FileNotFoundError("No multilabel split CSVs found.")
	return pd.concat(frames).drop_duplicates(subset=["Eye ID"]).reset_index(drop=True)


def _load_splits(cfg: Dict) -> pd.DataFrame:
	split_paths = [
		cfg["splits"]["train_csv"],
		cfg["splits"]["val_csv"],
		cfg["splits"]["test_csv"],
	]
	frames = []
	for path in split_paths:
		path_obj = Path(path)
		if path_obj.exists():
			frames.append(pd.read_csv(path))
	if not frames:
		raise FileNotFoundError("No split CSVs found. Run split.py first.")
	return pd.concat(frames).drop_duplicates(subset=["Eye ID"]).reset_index(drop=True)


def build_image_index(data_root: str) -> Dict[str, str]:
	data_root = Path(data_root)
	index = {}
	for pattern in ("*.JPG", "*.JPEG", "*.jpg", "*.jpeg"):
		for path in data_root.rglob(pattern):
			index[path.stem] = str(path)
	return index


def _chunk_items(items: List[Tuple[str, str, str]], batch_size: int) -> Iterable[List[Tuple[str, str, str]]]:
	for idx in range(0, len(items), batch_size):
		yield items[idx : idx + batch_size]


def run_preprocess(config_path: str | None = None) -> None:
	cfg = load_config(config_path)
	paths = cfg["paths"]
	dataset_cfg = cfg["dataset"]
	preprocess_cfg = cfg.get("preprocess", {})

	# Determine the true cache root (top-level) and the run directory.
	# `load_config` sets `paths["cache_root_dir"]` to the top-level cache folder
	# and `paths["cache_dir"]` may already point to a specific run. Use the
	# root to avoid creating nested run directories inside an existing run.
	cache_root = Path(paths.get("cache_root_dir", paths.get("cache_dir", ".")))
	ensure_dir(str(cache_root))
	run_tag = preprocess_cfg.get("run_tag", "")
	# Allow forcing a new run even when a tag matches an existing run.
	force_new = bool(preprocess_cfg.get("force_new_run", False))

	cache_run_id = None
	cache_dir = None
	if run_tag:
		safe_tag = "_".join(str(run_tag).strip().split())
		try:
			candidates = sorted(
				[p for p in cache_root.iterdir() if p.is_dir() and p.name.endswith(f"_{safe_tag}")]
			)
		except FileNotFoundError:
			candidates = []

		if candidates and not force_new:
			cache_dir = candidates[-1]
			cache_run_id = cache_dir.name
		else:
			cache_run_id = build_run_id(run_tag)
			cache_dir = cache_root / cache_run_id
	else:
		cache_run_id = build_run_id(run_tag)
		cache_dir = cache_root / cache_run_id

	ensure_dir(str(cache_dir))

	# Save run pointers/metadata so downstream scripts can select this cache.
	(cache_root / "latest.txt").write_text(cache_run_id, encoding="utf-8")
	meta = {
		"cache_run_id": cache_run_id,
		"created_at": datetime.now().isoformat(),
		"config_path": cfg.get("_config_path", ""),
		"dataset": {
			"image_size": dataset_cfg.get("image_size"),
			"crop_size": dataset_cfg.get("crop_size"),
			"clahe_clip": dataset_cfg.get("clahe_clip"),
			"clahe_grid": dataset_cfg.get("clahe_grid"),
			"cache_format": dataset_cfg.get("cache_format"),
			"cache_quality": dataset_cfg.get("cache_quality"),
		},
		"preprocess": {
			"use_gpu": preprocess_cfg.get("use_gpu", True),
			"use_multiprocessing": preprocess_cfg.get("use_multiprocessing", True),
			"num_workers": preprocess_cfg.get("num_workers", 4),
			"batch_size": preprocess_cfg.get("batch_size", 16),
			"run_tag": run_tag,
		},
	}
	with open(cache_dir / "meta.json", "w", encoding="utf-8") as handle:
		json.dump(meta, handle, indent=2, ensure_ascii=True)

	df = _load_splits(cfg)
	segmenter = DiscSegmenter()
	model_path = segmenter.model_path
	img_size = segmenter.img_size

	image_index = None
	if "image_path" not in df.columns:
		image_index = build_image_index(paths["data_root"])

	pending = []
	for _, row in df.iterrows():
		eye_id = str(row["Eye ID"])
		if "image_path" in df.columns:
			image_path = str(row["image_path"])
		else:
			if image_index is None:
				image_index = build_image_index(paths["data_root"])
			image_path = image_index.get(eye_id, "")

		if not image_path or image_path == "nan":
			continue

		cache_path = cache_dir / f"{eye_id}.{dataset_cfg.get('cache_format', 'jpg')}"
		if cache_path.exists():
			continue

		pending.append((eye_id, image_path, str(cache_path)))

	if not pending:
		print(f"Cache run ready: {cache_dir} (no new images to process)")
		return

	batch_size = int(preprocess_cfg.get("batch_size", 16))
	num_workers = int(preprocess_cfg.get("num_workers", 4))
	use_gpu = bool(preprocess_cfg.get("use_gpu", True))
	use_multiprocessing = bool(preprocess_cfg.get("use_multiprocessing", True))

	chunks = list(_chunk_items(pending, max(1, batch_size)))
	total_images = len(pending)

	if not use_multiprocessing or num_workers <= 1:
		_init_worker(model_path, use_gpu, img_size, dataset_cfg)
		with tqdm(total=total_images, desc="preprocess") as progress:
			for chunk in chunks:
				processed = _process_chunk(chunk)
				progress.update(processed)
		print(f"Cache run ready: {cache_dir}")
		return

	with ProcessPoolExecutor(
		max_workers=num_workers,
		initializer=_init_worker,
		initargs=(model_path, use_gpu, img_size, dataset_cfg),
	) as executor:
		with tqdm(total=total_images, desc="preprocess") as progress:
			for processed in executor.map(_process_chunk, chunks):
				progress.update(processed)

	print(f"Cache run ready: {cache_dir}")


def run_preprocess_symptom(
	symptom: str,
	config_path: str | None = None,
	image_size: int | None = None,
) -> None:
	"""Preprocess RG images for a symptom at a custom resolution (ImageNet init only)."""
	from vit_multilabel_utils import (
		default_symptom_image_size,
		resolve_symptom_cache_dir,
		resolve_symptom_cfg,
	)

	cfg = load_config(config_path)
	symptom_key = symptom.strip().upper()
	symptom_cfg = resolve_symptom_cfg(cfg, symptom_key)
	if image_size is not None:
		symptom_cfg["image_size"] = int(image_size)

	target_size = int(symptom_cfg.get("image_size", default_symptom_image_size(cfg)))
	default_size = default_symptom_image_size(cfg)
	if target_size == default_size:
		print(
			f"image_size={target_size} matches the global cache. "
			"Use run_preprocess() for the shared cache; no symptom cache required."
		)
		return

	cache_dir = Path(resolve_symptom_cache_dir(cfg, symptom_cfg, symptom_key))
	ensure_dir(str(cache_dir))

	dataset_cfg = dict(cfg["dataset"])
	dataset_cfg["image_size"] = target_size
	preprocess_cfg = cfg.get("preprocess", {})

	df = _load_multilabel_splits(cfg)
	if "target_main" in df.columns:
		df = df[df["target_main"] == 1]
	elif "Final Label" in df.columns:
		df = df[df["Final Label"].astype(str).str.upper() == "RG"]

	label_col = f"target_{symptom_key}"
	if label_col not in df.columns:
		raise KeyError(f"Missing label column: {label_col}")

	raw = pd.to_numeric(df[label_col], errors="coerce")
	invalid = set(cfg.get("multilabel", {}).get("invalid_values", [-1]))
	valid_mask = raw.notna()
	for value in invalid:
		valid_mask &= raw != value
	valid_mask &= raw >= 0.0
	df = df[valid_mask].drop_duplicates(subset=["Eye ID"]).reset_index(drop=True)

	paths = cfg["paths"]
	segmenter = DiscSegmenter()
	model_path = segmenter.model_path
	img_size = segmenter.img_size

	image_index = None
	if "image_path" not in df.columns:
		image_index = build_image_index(paths["data_root"])

	pending = []
	for _, row in df.iterrows():
		eye_id = str(row["Eye ID"])
		if "image_path" in df.columns:
			image_path = str(row["image_path"])
		else:
			if image_index is None:
				image_index = build_image_index(paths["data_root"])
			image_path = image_index.get(eye_id, "")

		if not image_path or image_path == "nan":
			continue

		cache_path = cache_dir / f"{eye_id}.{dataset_cfg.get('cache_format', 'jpg')}"
		if cache_path.exists():
			continue
		pending.append((eye_id, image_path, str(cache_path)))

	if not pending:
		print(f"Symptom cache ready: {cache_dir} ({len(df)} RG eyes with valid labels; nothing new)")
		return

	print(
		f"Preprocessing {len(pending)} images for symptom {symptom_key} "
		f"at {target_size}px into {cache_dir}"
	)

	batch_size = int(preprocess_cfg.get("batch_size", 16))
	num_workers = int(preprocess_cfg.get("num_workers", 4))
	use_gpu = bool(preprocess_cfg.get("use_gpu", True))
	use_multiprocessing = bool(preprocess_cfg.get("use_multiprocessing", True))
	chunks = list(_chunk_items(pending, max(1, batch_size)))
	total_images = len(pending)

	if not use_multiprocessing or num_workers <= 1:
		_init_worker(model_path, use_gpu, img_size, dataset_cfg)
		with tqdm(total=total_images, desc=f"preprocess_{symptom_key}") as progress:
			for chunk in chunks:
				processed = _process_chunk(chunk)
				progress.update(processed)
	else:
		with ProcessPoolExecutor(
			max_workers=num_workers,
			initializer=_init_worker,
			initargs=(model_path, use_gpu, img_size, dataset_cfg),
		) as executor:
			with tqdm(total=total_images, desc=f"preprocess_{symptom_key}") as progress:
				for processed in executor.map(_process_chunk, chunks):
					progress.update(processed)

	meta = {
		"symptom": symptom_key,
		"image_size": target_size,
		"num_eyes": len(df),
		"created_at": datetime.now().isoformat(),
	}
	with open(cache_dir / "meta.json", "w", encoding="utf-8") as handle:
		json.dump(meta, handle, indent=2, ensure_ascii=True)

	print(f"Symptom cache ready: {cache_dir}")


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Preprocess JustRAIGS retinal images")
	parser.add_argument("--symptom", "--sintoma", dest="symptom", help="Symptom code for custom-resolution cache")
	parser.add_argument("--image-size", dest="image_size", type=int, help="Output size for symptom cache")
	parser.add_argument("--config", dest="config_path", help="Path to configs.yaml")
	args = parser.parse_args()

	if args.symptom:
		run_preprocess_symptom(args.symptom, config_path=args.config_path, image_size=args.image_size)
	else:
		run_preprocess()
