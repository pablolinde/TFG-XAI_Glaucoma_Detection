from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml
from datetime import datetime


def resolve_path(base_dir: Path, path_value: str) -> str:
    if not path_value:
        return ""
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())


def load_config(config_path: str | None = None) -> Dict[str, Any]:
    if config_path is None:
        config_path = str(Path(__file__).with_name("configs.yaml"))
    config_path = str(Path(config_path).resolve())
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    config_dir = Path(config_path).resolve().parent
    cfg["_config_path"] = config_path
    cfg["_config_dir"] = str(config_dir)

    paths = cfg.get("paths", {})
    for key in list(paths.keys()):
        paths[key] = resolve_path(config_dir, paths[key])

    # Resolve effective cache dir from cache root and selected cache run.
    cache_root = Path(paths.get("cache_dir", "")).resolve() if paths.get("cache_dir") else None
    cache_cfg = cfg.get("cache", {})
    selected_run = str(cache_cfg.get("run", "latest")).strip() if cache_cfg is not None else "latest"
    cfg["cache"] = {
        "run": selected_run,
    }

    if cache_root is not None:
        effective_cache_dir = cache_root
        if selected_run.lower() in {"", "root", "none"}:
            effective_cache_dir = cache_root
        elif selected_run.lower() == "latest":
            latest_file = cache_root / "latest.txt"
            if latest_file.exists():
                latest_run = latest_file.read_text(encoding="utf-8").strip()
                if latest_run:
                    candidate = cache_root / latest_run
                    if candidate.exists():
                        effective_cache_dir = candidate
        else:
            candidate = cache_root / selected_run
            if candidate.exists():
                effective_cache_dir = candidate
            else:
                raise FileNotFoundError(
                    f"Configured cache.run '{selected_run}' does not exist under {cache_root}"
                )

        paths["cache_root_dir"] = str(cache_root)
        paths["cache_dir"] = str(effective_cache_dir)

    cfg["paths"] = paths

    splits = cfg.get("splits", {})
    for key in list(splits.keys()):
        splits[key] = resolve_path(config_dir, splits[key])
    cfg["splits"] = splits

    splits_multilabel = cfg.get("splits_multilabel", {})
    for key in list(splits_multilabel.keys()):
        splits_multilabel[key] = resolve_path(config_dir, splits_multilabel[key])
    cfg["splits_multilabel"] = splits_multilabel

    xai_cfg = cfg.get("xai", {})
    if "output_dir" in xai_cfg:
        xai_cfg["output_dir"] = resolve_path(config_dir, xai_cfg["output_dir"])
    cfg["xai"] = xai_cfg

    return cfg


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def timestamp_string() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def build_run_id(run_tag: str | None = None) -> str:
    timestamp = timestamp_string()
    if not run_tag:
        return timestamp
    safe_tag = "_".join(str(run_tag).strip().split())
    return f"{timestamp}_{safe_tag}"


def resolve_run_dir(results_dir: str, model_type: str, run_id: str | None = None) -> Path:
    model_dir = Path(results_dir) / model_type
    if run_id:
        return model_dir / run_id

    latest_file = model_dir / "latest.txt"
    if latest_file.exists():
        latest_id = latest_file.read_text(encoding="utf-8").strip()
        candidate = model_dir / latest_id
        if candidate.exists():
            return candidate

    if model_dir.exists():
        subdirs = sorted([p for p in model_dir.iterdir() if p.is_dir()])
        if subdirs:
            return subdirs[-1]

    return model_dir


def write_latest_run(model_dir: Path, run_id: str) -> None:
    ensure_dir(str(model_dir))
    (model_dir / "latest.txt").write_text(run_id, encoding="utf-8")
