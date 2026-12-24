from __future__ import annotations

from pathlib import Path

import json
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import cv2
from PIL import Image
import torch.nn.functional as F
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

from models import build_model
from utils import ensure_dir, get_device, load_config, resolve_run_dir


def _prepare_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    tensor = transform(Image.fromarray(img_rgb)).unsqueeze(0)
    return tensor


def _extract_binary_logit(model_output: torch.Tensor) -> torch.Tensor:
    if model_output.ndim == 2 and model_output.shape[1] == 1:
        return model_output[:, 0]
    if model_output.ndim == 1:
        return model_output
    raise RuntimeError(f"Unsupported model output shape for binary target: {tuple(model_output.shape)}")


class _BinaryLogitTarget:
    def __init__(self, target_label: int) -> None:
        self.target_label = int(target_label)

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        logit = _extract_binary_logit(model_output)
        return logit if self.target_label == 1 else -logit


def _predict_binary_label(model: torch.nn.Module, tensor: torch.Tensor, threshold: float) -> int:
    with torch.no_grad():
        output = model(tensor)
        logit = _extract_binary_logit(output)
        prob = torch.sigmoid(logit)
    return int((prob[0] >= float(threshold)).item())


def _normalize_stage_choice(raw: str | None) -> str:
    if raw is None:
        return "last"
    value = str(raw).strip().lower()
    aliases = {
        "last": "last",
        "ultimo": "last",
        "último": "last",
        "penultimate": "penultimate",
        "penultimo": "penultimate",
        "penúltimo": "penultimate",
    }
    return aliases.get(value, "last")


def _get_last_vit_block(model: torch.nn.Module, stage_choice: str = "last"):
    choice = _normalize_stage_choice(stage_choice)
    if hasattr(model, "layers"):
        stage_idx = -2 if choice == "penultimate" and len(model.layers) >= 2 else -1
        stage = model.layers[stage_idx]
        if hasattr(stage, "blocks") and len(stage.blocks) > 0:
            return stage.blocks[-1]
    if hasattr(model, "stages"):
        stage_idx = -2 if choice == "penultimate" and len(model.stages) >= 2 else -1
        stage = model.stages[stage_idx]
        if hasattr(stage, "blocks") and len(stage.blocks) > 0:
            return stage.blocks[-1]
    raise AttributeError("Could not locate a Swin block for attention extraction.")


def _get_vit_stage_blocks(model: torch.nn.Module, last_stages: int = 2) -> list[dict]:
    stage_modules: list[tuple[str, int, torch.nn.Module]] = []
    if hasattr(model, "layers"):
        for stage_idx, layer in enumerate(model.layers):
            stage_modules.append(("layers", stage_idx, layer))
    elif hasattr(model, "stages"):
        for stage_idx, stage in enumerate(model.stages):
            stage_modules.append(("stages", stage_idx, stage))

    if not stage_modules:
        raise AttributeError("Could not locate Swin stages for attention rollout.")

    stage_count = len(stage_modules)
    keep = stage_count if last_stages <= 0 else min(int(last_stages), stage_count)
    selected_stages = stage_modules[-keep:]

    blocks: list[dict] = []
    for stage_family, stage_idx, stage in selected_stages:
        if not hasattr(stage, "blocks"):
            continue
        for block_idx, block in enumerate(stage.blocks):
            blocks.append(
                {
                    "stage_family": stage_family,
                    "stage_idx": stage_idx,
                    "block_idx": block_idx,
                    "block": block,
                }
            )

    if not blocks:
        raise AttributeError("Could not locate Swin blocks for attention rollout.")
    return blocks


def _window_reverse_exact(
    token_importance: torch.Tensor,
    window_h: int,
    window_w: int,
    feat_h: int,
    feat_w: int,
    shift: tuple[int, int],
) -> np.ndarray:
    num_win = token_importance.shape[0]
    tokens = token_importance.shape[1]
    if tokens != (window_h * window_w):
        raise RuntimeError(
            f"Incompatible tokens/window size: tokens={tokens}, window={window_h}x{window_w}"
        )

    num_win_h = feat_h // window_h
    num_win_w = feat_w // window_w
    expected = num_win_h * num_win_w
    if num_win != expected:
        raise RuntimeError(
            f"Unexpected number of windows: got={num_win}, expected={expected}"
        )

    tok_np = token_importance.detach().cpu().numpy().astype(np.float32)
    wins = tok_np.reshape(num_win_h, num_win_w, window_h, window_w)
    merged = wins.transpose(0, 2, 1, 3).reshape(feat_h, feat_w)

    sy, sx = shift
    if sy != 0 or sx != 0:
        merged = np.roll(merged, shift=(sy, sx), axis=(0, 1))

    return merged


def _attention_rollout_map(model: torch.nn.Module, tensor: torch.Tensor, last_stages: int = 2) -> np.ndarray:
    blocks = _get_vit_stage_blocks(model, last_stages=last_stages)
    captured: list[dict] = []

    def _make_hook(block_info: dict):
        block = block_info["block"]

        def hook(_module, inputs, _output):
            x_in = inputs[0].detach()
            mask = inputs[1] if len(inputs) > 1 else None
            shift = getattr(block, "shift_size", 0)
            if isinstance(shift, (tuple, list)):
                shift_tuple = (int(shift[0]), int(shift[1]))
            else:
                shift_tuple = (int(shift), int(shift))
            captured.append(
                {
                    "stage_idx": block_info["stage_idx"],
                    "block_idx": block_info["block_idx"],
                    "attn_module": block.attn,
                    "x": x_in,
                    "mask": mask,
                    "window_size": tuple(int(v) for v in block.window_size),
                    "feat_size": tuple(int(v) for v in block.feat_size),
                    "shift": shift_tuple,
                }
            )

        return hook

    handles = [block["block"].attn.register_forward_hook(_make_hook(block)) for block in blocks]
    with torch.no_grad():
        _ = model(tensor)
    for handle in handles:
        handle.remove()

    if not captured:
        raise RuntimeError("No attention tensors captured for rollout.")

    rollout: np.ndarray | None = None
    for rec in captured:
        attn = _compute_window_attention(rec["attn_module"], rec["x"], rec["mask"])
        attn = attn.max(dim=1).values

        ws_h, ws_w = rec["window_size"]
        feat_h, feat_w = rec["feat_size"]
        num_win_h = feat_h // ws_h
        num_win_w = feat_w // ws_w
        num_win = num_win_h * num_win_w
        batch_size = attn.shape[0] // num_win
        if batch_size < 1:
            continue

        attn_sample = attn[:num_win]
        token_importance = attn_sample.mean(dim=1)
        layer_map = _window_reverse_exact(
            token_importance=token_importance,
            window_h=ws_h,
            window_w=ws_w,
            feat_h=feat_h,
            feat_w=feat_w,
            shift=rec["shift"],
        )
        layer_map = np.clip(layer_map, 0.0, None)
        if not np.allclose(layer_map.max(), layer_map.min()):
            layer_map = (layer_map - layer_map.min()) / (layer_map.max() - layer_map.min() + 1e-8)

        if rollout is None:
            rollout = layer_map
        else:
            if rollout.shape != layer_map.shape:
                layer_map = cv2.resize(layer_map, (rollout.shape[1], rollout.shape[0]), interpolation=cv2.INTER_LINEAR)
            rollout = rollout + layer_map

    if rollout is None:
        raise RuntimeError("Failed to compute attention rollout map.")

    if not np.allclose(rollout.max(), rollout.min()):
        rollout = (rollout - rollout.min()) / (rollout.max() - rollout.min() + 1e-8)
    return rollout.astype(np.float32)


def _get_vit_gradcam_target_layers(model: torch.nn.Module, stage_choice: str = "last"):
    block = _get_last_vit_block(model, stage_choice=stage_choice)
    if hasattr(block, "norm1"):
        return [block.norm1]
    return [block]


def _vit_reshape_transform(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        if x.shape[1] == x.shape[2]:
            return x.permute(0, 3, 1, 2)
        return x
    if x.ndim == 3:
        batch, tokens, channels = x.shape
        side = int(round(math.sqrt(tokens)))
        if side * side != tokens:
            raise RuntimeError(f"Cannot infer square map from token count {tokens}.")
        return x.reshape(batch, side, side, channels).permute(0, 3, 1, 2)
    raise RuntimeError(f"Unsupported tensor shape for reshape_transform: {tuple(x.shape)}")


def _vit_gradcam_map(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    target_label: int,
    stage_choice: str = "last",
) -> np.ndarray:
    target_layers = _get_vit_gradcam_target_layers(model, stage_choice=stage_choice)
    cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=_vit_reshape_transform)
    targets = [_BinaryLogitTarget(target_label)]
    grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]
    if not np.allclose(grayscale_cam.max(), grayscale_cam.min()):
        grayscale_cam = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min() + 1e-8)
    return grayscale_cam.astype(np.float32)


def _compute_window_attention(attn_module, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    bw, seq_len, channels = x.shape
    qkv = attn_module.qkv(x).view(bw, seq_len, 3, attn_module.num_heads, channels // attn_module.num_heads)
    qkv = qkv.permute(2, 0, 3, 1, 4)
    query, key, _ = qkv.unbind(0)

    attn = (F.normalize(query, dim=-1) @ F.normalize(key, dim=-1).transpose(-2, -1))
    logit_scale = torch.clamp(
        attn_module.logit_scale.reshape(1, attn_module.num_heads, 1, 1),
        max=math.log(1.0 / 0.01),
    ).exp()
    attn = attn * logit_scale
    attn = attn + attn_module._relative_positional_encodings()

    if mask is not None:
        num_win = mask.shape[0]
        attn = attn.view(bw // num_win, num_win, attn_module.num_heads, seq_len, seq_len)
        attn = attn + mask.unsqueeze(1).unsqueeze(0)
        attn = attn.view(-1, attn_module.num_heads, seq_len, seq_len)

    attn = attn.softmax(dim=-1)
    return attn


# =========================================================================
#  SVGP GRAD-CAM WRAPPER
# =========================================================================

class _SVGPGradCAMWrapper(nn.Module):
    """Thin wrapper around SVGPClassifier that exposes a differentiable scalar output.

    ``pytorch_grad_cam`` requires the model to return a plain ``torch.Tensor``.
    The SVGP forward returns a ``gpytorch.distributions.MultivariateNormal``,
    which is not backprop-transparent for the CAM library.

    This wrapper calls the full prediction path:
        backbone → bottleneck → GP → likelihood → pred.mean  (B, 1)

    Gradients therefore flow correctly from the predictive probability all the
    way back to the SwinV2 feature maps, enabling a faithful Grad-CAM.
    """

    def __init__(self, svgp_model) -> None:
        super().__init__()
        self.svgp = svgp_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import gpytorch
        with gpytorch.settings.fast_pred_var():
            gp_dist = self.svgp(x)                  # MultivariateNormal
            pred = self.svgp.likelihood(gp_dist)     # BernoulliLikelihood
            # pred.mean may be a lazy tensor in some GPyTorch versions — force eval
            prob = pred.mean
            if hasattr(prob, "evaluate"):
                prob = prob.evaluate()
            return prob.unsqueeze(-1)                # (B, 1) — compatible with _BinaryLogitTarget


class _SVGPProbTarget:
    """CAM target: maximise (or minimise) the GP predictive probability.

    Unlike ``_BinaryLogitTarget``, the SVGP wrapper already outputs a
    probability in [0, 1] rather than a raw logit.  We use a log-odds
    equivalent so that the gradient direction is correct:
        score = log(p) - log(1-p)   if target==1
        score = log(1-p) - log(p)   if target==0

    Note: pytorch_grad_cam iterates over the batch dimension before calling
    this function, so ``model_output`` may arrive as 1D ``(1,)`` even though
    the wrapper returns ``(B, 1)``.  We use ``flatten()`` to handle both.
    """

    def __init__(self, target_label: int) -> None:
        self.target_label = int(target_label)

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        # Flatten to 1D to handle both (B, 1) and (B,) shapes
        p = model_output.flatten().clamp(1e-6, 1.0 - 1e-6)
        log_odds = torch.log(p) - torch.log(1.0 - p)
        return log_odds if self.target_label == 1 else -log_odds


def _svgp_gradcam_map(
    svgp_full,
    tensor: torch.Tensor,
    target_label: int,
    stage_choice: str = "last",
) -> np.ndarray:
    """Grad-CAM for a full SVGPClassifier.

    Gradients are backpropagated from the GP predictive probability (after the
    Bernoulli likelihood) so they correctly traverse the bottleneck and reach
    the SwinV2 feature maps.  The target layers are the norm layers of the last
    Swin block inside the backbone — identical to the standard ViT case.
    """
    wrapper = _SVGPGradCAMWrapper(svgp_full)
    wrapper.eval()

    # Target layers live inside the backbone
    target_layers = _get_vit_gradcam_target_layers(svgp_full.backbone, stage_choice=stage_choice)
    cam = GradCAM(model=wrapper, target_layers=target_layers, reshape_transform=_vit_reshape_transform)
    targets = [_SVGPProbTarget(target_label)]
    grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]
    if not np.allclose(grayscale_cam.max(), grayscale_cam.min()):
        grayscale_cam = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min() + 1e-8)
    return grayscale_cam.astype(np.float32)


# =========================================================================
#  ENSEMBLE XAI HELPERS
# =========================================================================

def _ensemble_xai_maps(
    models: list[torch.nn.Module],
    tensor: torch.Tensor,
    target_label: int,
    stage_choice: str = "last",
    last_stages: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate per-member Grad-CAM and Rollout maps, then aggregate.

    Returns
    -------
    mean_gradcam : (H, W) float32 — pixel-wise mean of all members' Grad-CAM maps
    var_gradcam  : (H, W) float32 — pixel-wise variance (disagreement map)
    mean_rollout : (H, W) float32 — pixel-wise mean of all members' Rollout maps
    var_rollout  : (H, W) float32 — pixel-wise variance of all members' Rollout maps
    """
    gc_maps: list[np.ndarray] = []
    ro_maps: list[np.ndarray] = []

    for model in models:
        model.eval()
        gc = _vit_gradcam_map(model, tensor, target_label=target_label, stage_choice=stage_choice)
        gc_maps.append(gc)
        ro = _attention_rollout_map(model, tensor, last_stages=last_stages)
        ro_maps.append(ro)

    stacked_gc = np.stack(gc_maps, axis=0)    # (N, H, W)
    stacked_ro = np.stack(ro_maps, axis=0)    # (N, H, W)

    mean_gc  = stacked_gc.mean(axis=0)        # (H, W)
    var_gc   = stacked_gc.var(axis=0)         # (H, W)
    mean_ro  = stacked_ro.mean(axis=0)        # (H, W)
    var_ro   = stacked_ro.var(axis=0)         # (H, W)

    # Normalise mean maps to [0, 1] (variance maps keep raw values for interpretability)
    def _norm(arr: np.ndarray) -> np.ndarray:
        if not np.allclose(arr.max(), arr.min()):
            return ((arr - arr.min()) / (arr.max() - arr.min() + 1e-8)).astype(np.float32)
        return arr.astype(np.float32)

    return _norm(mean_gc), _norm(var_gc), _norm(mean_ro), _norm(var_ro)


# =========================================================================
#  IMAGE / DATA HELPERS
# =========================================================================

def _load_cached_image(cfg: dict, eye_id: str) -> np.ndarray:
    cache_dir = Path(cfg["paths"]["cache_dir"])
    cache_format = cfg["dataset"].get("cache_format", "jpg")
    cache_path = cache_dir / f"{eye_id}.{cache_format}"
    if not cache_path.exists():
        raise FileNotFoundError(f"Cached image not found: {cache_path}")
    image = Image.open(cache_path).convert("RGB")
    return np.array(image)


def _select_examples(df: pd.DataFrame, rng: np.random.Generator, pred_col: str = "y_pred") -> dict:
    categories = {
        "tp": (df["y_true"] == 1) & (df[pred_col] == 1),
        "tn": (df["y_true"] == 0) & (df[pred_col] == 0),
        "fp": (df["y_true"] == 0) & (df[pred_col] == 1),
        "fn": (df["y_true"] == 1) & (df[pred_col] == 0),
    }
    selected = {}
    for key, mask in categories.items():
        subset = df[mask]
        if subset.empty:
            selected[key] = None
            continue

        row = subset.sample(n=1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]
        selected[key] = row
    return selected


# =========================================================================
#  MAIN XAI ENTRY POINT
# =========================================================================

def run_xai(config_path: str | None = None, symptom: str | None = None) -> None:
    cfg = load_config(config_path)
    image_path = cfg["xai"].get("image_path", "")
    xai_cfg = cfg.get("xai", {})
    stage_cfg = xai_cfg.get("gradcam_stage", {})
    rollout_cfg = xai_cfg.get("attention_rollout_last_stages", {})
    vit_stage_choice = _normalize_stage_choice(stage_cfg.get("vit", "penultimate"))
    vit_rollout_last_stages = int(rollout_cfg.get("vit", 2))

    device = get_device()
    
    if symptom:
        from vit_multilabel_utils import resolve_symptom_cfg, build_symptom_model
        current_type = "vit_multilabel"
        train_cfg = cfg["train"]["vit_multilabel"]
        symptom_key = symptom.strip().upper()
        symptom_cfg = resolve_symptom_cfg(cfg, symptom_key)
        model_size = int(symptom_cfg.get("image_size", train_cfg.get("image_size", cfg["dataset"]["image_size"])))
        model = build_symptom_model(cfg, symptom_cfg, device).to(device)
        
        runs_cfg = cfg.get("runs", {})
        model_dir = Path(cfg["paths"]["results_dir"]) / "vit_multilabel" / symptom_key
        latest_file = model_dir / "latest.txt"
        if latest_file.exists():
            run_id = latest_file.read_text(encoding="utf-8").strip()
        else:
            run_id = runs_cfg.get("vit_multilabel") or runs_cfg.get("default")
        run_dir = model_dir / run_id
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory not found for symptom {symptom_key}: {run_dir}")
        unc_mode_config = symptom_cfg.get("uncertainty", {}).get("mode", "none").lower()
    else:
        current_type = "vit"
        train_cfg = cfg["train"]["vit"]
        model_size = int(train_cfg.get("image_size", cfg["dataset"]["image_size"]))
        model = build_model("vit", cfg).to(device)
        runs_cfg = cfg.get("runs", {})
        run_id = runs_cfg.get("vit") or runs_cfg.get("default")
        run_dir = resolve_run_dir(cfg["paths"]["results_dir"], "vit", run_id)
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory not found for vit: {run_dir}")
        unc_mode_config = train_cfg.get("uncertainty", {}).get("mode", "none").lower()

    # ---- Auto-detect uncertainty mode from run directory ---------------------
    # The best_meta.json in the run directory is the authoritative source of
    # truth for the mode — it was written at training/test time and is correct
    # even when configs.yaml is pointing at a different run than what was last
    # trained with.
    unc_mode = unc_mode_config   # default: use config

    meta_path = run_dir / "best_meta.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        # Override with stored mode if available
        stored_mode = meta.get("mode", "").lower()
        if stored_mode in ("svgp", "ensemble"):
            unc_mode = stored_mode
        best_threshold = meta.get("best_threshold_f1", meta.get("best_threshold", 0.5))
    else:
        meta = {}
        best_threshold = 0.5

    checkpoint_path = run_dir / "best_model.pt"

    # ---- Load model(s) depending on uncertainty mode -------------------------
    svgp_full = None          # used in SVGP mode
    ensemble_models = []      # used in Ensemble mode

    if unc_mode == "svgp":
        from uncertainty import SVGPClassifier, resolve_uncertainty_cfg
        from models import get_backbone_feature_dim
        if symptom:
            svgp_cfg = symptom_cfg.get("uncertainty", {}).get("svgp", {})
        else:
            svgp_cfg = resolve_uncertainty_cfg(cfg)["svgp"]
        backbone_dim = get_backbone_feature_dim(model)
        model.reset_classifier(0)
        dummy_inducing = torch.randn(int(svgp_cfg["n_inducing"]), int(svgp_cfg["feature_dim"]))
        svgp_full = SVGPClassifier(
            backbone=model, backbone_dim=backbone_dim,
            feature_dim=int(svgp_cfg["feature_dim"]),
            inducing_points=dummy_inducing,
            kernel=svgp_cfg.get("kernel", "rbf"),
        ).to(device)
        ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
        svgp_full.load_state_dict(ckpt["model_state"])
        svgp_full.eval()
        # Keep backbone reference for rollout (deterministic, no GP needed)
        model = svgp_full.backbone
        model.eval()

    elif unc_mode == "ensemble":
        # Try to resolve n_members: prefer config, fall back to counting dirs
        try:
            from uncertainty import resolve_uncertainty_cfg
            ens_cfg = resolve_uncertainty_cfg(cfg)["ensemble"]
            n_members = int(ens_cfg["n_members"])
        except Exception:
            n_members = sum(
                1 for p in run_dir.iterdir()
                if p.is_dir() and p.name.startswith("member_")
            )
        for i in range(n_members):
            member_dir = run_dir / f"member_{i}"
            member_ckpt = member_dir / "best_model.pt"
            if not member_ckpt.exists():
                print(f"Warning: missing checkpoint for member {i}: {member_ckpt}. Skipping.")
                continue
            if symptom:
                member_model = build_symptom_model(cfg, symptom_cfg, device).to(device)
            else:
                member_model = build_model(current_type, cfg).to(device)
            state_dict = torch.load(str(member_ckpt), map_location=device, weights_only=True)
            if isinstance(state_dict, dict) and "model_state" in state_dict:
                state_dict = state_dict["model_state"]
            member_model.load_state_dict(state_dict)
            member_model.eval()
            ensemble_models.append(member_model)
        if not ensemble_models:
            raise RuntimeError("No ensemble members found — cannot run XAI.")
        # For threshold: prefer ensemble-level meta, then member_0 meta
        member_meta_path = run_dir / "member_0" / "best_meta.json"
        if member_meta_path.exists():
            with open(member_meta_path, "r", encoding="utf-8") as handle:
                mmeta = json.load(handle)
            best_threshold = mmeta.get("best_threshold_f1", mmeta.get("best_threshold", best_threshold))
        # model = first member (used for standard prediction fallback)
        model = ensemble_models[0]

    else:
        # Standard (no uncertainty) or unknown mode
        try:
            state_dict = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
            if isinstance(state_dict, dict) and "model_state" in state_dict:
                state_dict = state_dict["model_state"]
        except Exception:
            print("Legacy checkpoint format detected. Consider retraining to regenerate weights-only checkpoint.")
            legacy = torch.load(str(checkpoint_path), map_location=device)
            state_dict = legacy.get("model_state", legacy)
            best_threshold = legacy.get("best_threshold", best_threshold)
        model.load_state_dict(state_dict)
        model.eval()

    # ---- Select examples from predictions CSV --------------------------------
    pred_path = run_dir / "test_predictions.csv"
    if not pred_path.exists() and not image_path:
        raise FileNotFoundError(f"Missing test predictions: {pred_path}")

    model_out_dir = run_dir / "plots" / "xai"
    ensure_dir(str(model_out_dir))

    rng = np.random.default_rng()
    if image_path:
        eye_id = Path(image_path).stem
        img_rgb = _load_cached_image(cfg, eye_id)
        selected = {"custom": pd.Series({"eye_id": eye_id})}
    else:
        pred_df = pd.read_csv(pred_path)
        if "y_pred" not in pred_df.columns:
            pred_df["y_pred"] = (pred_df["y_prob"] >= best_threshold).astype(int)
        ref_pred_col = "y_pred_se_at_95sp" if "y_pred_se_at_95sp" in pred_df.columns else "y_pred"
        selected = _select_examples(pred_df, rng, pred_col=ref_pred_col)

    # ---- Generate maps per example -------------------------------------------
    for label, row in selected.items():
        if row is None:
            print(f"No samples for {current_type} - {label} in test set.")
            continue

        eye_id = row["eye_id"] if label == "custom" else str(row["eye_id"])

        img_rgb = _load_cached_image(cfg, eye_id)
        if img_rgb.shape[0] != model_size or img_rgb.shape[1] != model_size:
            model_img = cv2.resize(img_rgb, (model_size, model_size), interpolation=cv2.INTER_CUBIC)
        else:
            model_img = img_rgb

        tensor = _prepare_tensor(model_img).to(device)

        # Determine prediction label for CAM target
        if label != "custom":
            if "y_pred_se_at_95sp" in row.index and pd.notna(row["y_pred_se_at_95sp"]):
                pred_label = int(row["y_pred_se_at_95sp"])
            elif "y_pred" in row and pd.notna(row["y_pred"]):
                pred_label = int(row["y_pred"])
            else:
                pred_label = _predict_binary_label(model, tensor, threshold=best_threshold)
        else:
            pred_label = _predict_binary_label(model, tensor, threshold=best_threshold)

        image_float = model_img.astype(np.float32) / 255.0

        # ------------------------------------------------------------------
        # ENSEMBLE XAI — mean + variance maps + prob/uncertainty annotation
        # ------------------------------------------------------------------
        if unc_mode == "ensemble":
            # Compute per-member probabilities for the annotation
            member_probs = []
            with torch.no_grad():
                for m in ensemble_models:
                    logit = m(tensor).squeeze()
                    member_probs.append(torch.sigmoid(logit).item())
            mean_prob = float(np.mean(member_probs))
            unc_score = float(np.var(member_probs))   # predictive variance

            mean_gc, var_gc, mean_ro, var_ro = _ensemble_xai_maps(
                ensemble_models, tensor, pred_label,
                stage_choice=vit_stage_choice,
                last_stages=vit_rollout_last_stages,
            )
            h, w = model_img.shape[0], model_img.shape[1]
            mean_gc_r = cv2.resize(mean_gc, (w, h), interpolation=cv2.INTER_CUBIC)
            var_gc_r  = cv2.resize(var_gc,  (w, h), interpolation=cv2.INTER_CUBIC)
            mean_ro_r = cv2.resize(mean_ro, (w, h), interpolation=cv2.INTER_CUBIC)
            var_ro_r  = cv2.resize(var_ro,  (w, h), interpolation=cv2.INTER_CUBIC)

            gradcam_mean_img  = show_cam_on_image(image_float, mean_gc_r, use_rgb=True)
            gradcam_var_img   = show_cam_on_image(image_float, var_gc_r,  use_rgb=True)
            attn_mean_img     = show_cam_on_image(image_float, mean_ro_r, use_rgb=True)
            attn_var_img      = show_cam_on_image(image_float, var_ro_r,  use_rgb=True)

            prob_label = f"P({symptom.strip().upper()})" if symptom else "P(glaucoma)"
            sup = (
                f"Ensemble XAI — {label.upper()} ({len(ensemble_models)} miembros)\n"
                f"{prob_label}={mean_prob:.3f}   Incertidumbre (var)={unc_score:.4f}"
            )
            fig, axes = plt.subplots(1, 5, figsize=(17.5, 4.5))
            fig.suptitle(sup, fontsize=10)
            axes[0].imshow(model_img);          axes[0].set_title("Original");             axes[0].axis("off")
            axes[1].imshow(gradcam_mean_img);   axes[1].set_title("Grad-CAM (media)");     axes[1].axis("off")
            axes[2].imshow(gradcam_var_img);    axes[2].set_title("Grad-CAM (varianza)");  axes[2].axis("off")
            axes[3].imshow(attn_mean_img);      axes[3].set_title("Rollout (media)");      axes[3].axis("off")
            axes[4].imshow(attn_var_img);       axes[4].set_title("Rollout (varianza)");   axes[4].axis("off")
            fig.tight_layout()
            out_name = f"vit_ensemble_{label}_{eye_id}.png"
            fig.savefig(model_out_dir / out_name, dpi=200)
            plt.close(fig)
            print(f"Saved ensemble XAI [{label}]: {model_out_dir / out_name}  "
                  f"(P={mean_prob:.3f}, var={unc_score:.4f})")
            continue

        # ------------------------------------------------------------------
        # SVGP XAI — Grad-CAM via GP likelihood wrapper + uncertainty
        # ------------------------------------------------------------------
        if unc_mode == "svgp":
            import gpytorch
            svgp_full.eval()
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                gp_dist = svgp_full(tensor)
                pred_dist = svgp_full.likelihood(gp_dist)
                mean_prob = float(pred_dist.mean.item())
                # Predictive entropy: H = -p*log(p) - (1-p)*log(1-p)
                p_clamp = max(1e-6, min(mean_prob, 1.0 - 1e-6))
                pred_entropy = -(p_clamp * np.log(p_clamp) + (1 - p_clamp) * np.log(1 - p_clamp))
                # Aleatoric (latent variance propagated through sigmoid)
                lat_var = float(gp_dist.variance.mean().item())

            gradcam_map = _svgp_gradcam_map(
                svgp_full, tensor,
                target_label=pred_label,
                stage_choice=vit_stage_choice,
            )
            unc_score = pred_entropy
            prob_label = f"P({symptom.strip().upper()})" if symptom else "P(glaucoma)"
            sup = (
                f"SVGP XAI — {label.upper()}\n"
                f"{prob_label}={mean_prob:.3f}   Entropía={pred_entropy:.3f}   Var. latente={lat_var:.3f}"
            )
        else:
            with torch.no_grad():
                logit = model(tensor).squeeze()
                mean_prob = float(torch.sigmoid(logit).item())
            gradcam_map = _vit_gradcam_map(
                model, tensor,
                target_label=pred_label,
                stage_choice=vit_stage_choice,
            )
            prob_label = f"P({symptom.strip().upper()})" if symptom else "P(glaucoma)"
            sup = f"{label.upper()}\n{prob_label}={mean_prob:.3f}"

        gradcam_map = cv2.resize(gradcam_map, (model_img.shape[1], model_img.shape[0]), interpolation=cv2.INTER_CUBIC)
        if not np.allclose(gradcam_map.max(), gradcam_map.min()):
            gradcam_map = (gradcam_map - gradcam_map.min()) / (gradcam_map.max() - gradcam_map.min() + 1e-8)

        # Rollout always uses the backbone (deterministic, unchanged for SVGP)
        attn_map = _attention_rollout_map(model, tensor, last_stages=vit_rollout_last_stages)
        attn_map = cv2.resize(attn_map, (model_img.shape[1], model_img.shape[0]), interpolation=cv2.INTER_CUBIC)
        if not np.allclose(attn_map.max(), attn_map.min()):
            attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

        gradcam_image = show_cam_on_image(image_float, gradcam_map, use_rgb=True)
        attn_image    = show_cam_on_image(image_float, attn_map,    use_rgb=True)

        fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.5))
        fig.suptitle(sup, fontsize=10)
        axes[0].imshow(model_img);      axes[0].set_title("Original");          axes[0].axis("off")
        axes[1].imshow(gradcam_image);  axes[1].set_title("Grad-CAM");          axes[1].axis("off")
        axes[2].imshow(attn_image);     axes[2].set_title("Attention Rollout"); axes[2].axis("off")
        fig.tight_layout()
        out_name = f"vit_{label}_{eye_id}.png"
        fig.savefig(model_out_dir / out_name, dpi=200)
        plt.close(fig)
        print(f"Saved XAI [{label}]: {model_out_dir / out_name}  (P={mean_prob:.3f})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run XAI for ViT or Symptom models")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument("--symptom", type=str, default=None, help="Symptom key (e.g. ANRS) to run XAI for")
    args = parser.parse_args()
    
    run_xai(config_path=args.config, symptom=args.symptom)
