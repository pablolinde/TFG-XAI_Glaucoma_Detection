"""Uncertainty quantification for binary ViT glaucoma detection.

This module provides two uncertainty modes, selectable via ``configs.yaml``:

* **ensemble** – Deep Ensemble of *N* independently-trained ViT models.
* **svgp** – Sparse Variational Gaussian Process head on top of the SwinV2
  backbone.

The public entry-points consumed by the existing pipeline are:

* :func:`train_ensemble` / :func:`train_svgp` (called from *train_utils*)
* :func:`test_ensemble` / :func:`test_svgp` (called from *test_utils*)
* :func:`compute_ensemble_uncertainty` / :func:`compute_svgp_uncertainty`
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm

import gpytorch
from gpytorch.models import ApproximateGP
from gpytorch.variational import (
    CholeskyVariationalDistribution,
    VariationalStrategy,
)
from gpytorch.likelihoods import BernoulliLikelihood
from gpytorch.mlls import VariationalELBO
from sklearn.cluster import KMeans

from data import build_dataloaders
from metrics import (
    compute_metrics,
    find_best_f1_threshold,
    find_best_f2_threshold,
    find_best_se_at_95sp_threshold,
)
from models import build_model, get_backbone_feature_dim, load_backbone_from_checkpoint, set_backbone_trainable
from utils import (
    build_run_id,
    ensure_dir,
    get_device,
    load_config,
    save_json,
    set_seed,
    write_latest_run,
)


# ---------------------------------------------------------------------------
# Helper: resolve binary glaucoma checkpoint path for SVGP backbone init
# ---------------------------------------------------------------------------

def _resolve_binary_checkpoint(cfg: dict, svgp_cfg: dict) -> Path:
    """Return the path to ``best_model.pt`` for the binary glaucoma run.

    Resolution order:
    1. ``svgp.backbone_checkpoint_run`` in configs.yaml (explicit run-id).
    2. ``runs.vit`` in configs.yaml (the vit run currently set for evaluation).

    Raises ``ValueError`` if neither is set.
    """
    explicit = str(svgp_cfg.get("backbone_checkpoint_run", "")).strip()
    if explicit:
        run_id = explicit
    else:
        run_id = str(cfg.get("runs", {}).get("vit", "")).strip()

    if not run_id:
        raise ValueError(
            "backbone_init is 'binary_checkpoint' but no run_id is configured.\n"
            "Set svgp.backbone_checkpoint_run or runs.vit in configs.yaml."
        )

    results_dir = Path(cfg["paths"]["results_dir"])
    ckpt = results_dir / "vit" / run_id / "best_model.pt"
    return ckpt


# ---------------------------------------------------------------------------
# Helper: resolve uncertainty config with sensible defaults
# ---------------------------------------------------------------------------

def resolve_uncertainty_cfg(cfg: dict) -> dict:
    """Return the effective uncertainty config for the vit model."""
    train_cfg = cfg["train"]["vit"]
    unc = dict(train_cfg.get("uncertainty", {}))
    unc.setdefault("mode", "none")

    # Ensemble defaults
    ens = dict(unc.get("ensemble", {}))
    ens.setdefault("n_members", 5)
    ens.setdefault("seeds", None)
    ens.setdefault("seed_base", train_cfg.get("seed", 42))
    # Build seed list if not provided explicitly
    if ens["seeds"] is None:
        ens["seeds"] = [int(ens["seed_base"]) + i for i in range(int(ens["n_members"]))]
    ens["n_members"] = len(ens["seeds"])
    unc["ensemble"] = ens

    # SVGP defaults
    svgp = dict(unc.get("svgp", {}))
    svgp.setdefault("feature_dim", 128)
    svgp.setdefault("n_inducing", 64)
    svgp.setdefault("kernel", "rbf")
    svgp.setdefault("warmup_epochs", 5)
    svgp.setdefault("lr_gp", 1e-3)
    svgp.setdefault("lr_backbone_finetune", 1e-5)
    svgp.setdefault("kmeans_subset", 1000)
    unc["svgp"] = svgp

    return unc


# =========================================================================
#  SVGP MODEL CLASSES
# =========================================================================

class SVGPHead(ApproximateGP):
    """Sparse Variational GP classification head.

    Operates in a low-dimensional feature space (``feature_dim``).
    """

    def __init__(self, inducing_points: torch.Tensor, kernel: str = "rbf"):
        n_inducing, feature_dim = inducing_points.shape
        variational_distribution = CholeskyVariationalDistribution(n_inducing)
        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(variational_strategy)

        self.mean_module = gpytorch.means.ConstantMean()
        if kernel == "matern":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=feature_dim)
            )
        else:  # rbf
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel(ard_num_dims=feature_dim)
            )

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, covar)


class SVGPClassifier(nn.Module):
    """SwinV2 backbone → linear bottleneck → SVGP head.

    Parameters
    ----------
    backbone : nn.Module
        A ``timm`` model **without** its original classification head
        (``num_classes=0``).  We rebuild it internally from a standard
        ``build_model`` call and strip the head.
    feature_dim : int
        Bottleneck dimensionality fed to the GP.
    inducing_points : torch.Tensor
        Shape ``(n_inducing, feature_dim)`` – the initial inducing locations.
    kernel : str
        ``"rbf"`` or ``"matern"``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        backbone_dim: int,
        feature_dim: int,
        inducing_points: torch.Tensor,
        kernel: str = "rbf",
    ):
        super().__init__()
        self.backbone = backbone
        self._backbone_dim = backbone_dim
        self.bottleneck = nn.Sequential(
            nn.Linear(backbone_dim, feature_dim),
            nn.LayerNorm(feature_dim),
        )
        self.gp = SVGPHead(inducing_points, kernel=kernel)
        self.likelihood = BernoulliLikelihood()

    # ------------------------------------------------------------------
    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Run the backbone and return the *pooled* feature vector.

        We avoid calling ``forward_head`` because with ``reset_classifier(0)``
        some timm SwinV2-CR variants return un-flattened spatial tensors from
        that method, producing shape mismatches downstream.  Instead we handle
        pooling explicitly based on the raw ``forward_features`` output shape.
        """
        feat = self.backbone.forward_features(x)
        if feat.ndim == 4:
            # Detect NCHW vs NHWC by checking which axis matches backbone_dim.
            if feat.shape[1] == self._backbone_dim:
                # NCHW: (B, C, H, W) → avg-pool spatial dims
                feat = feat.mean(dim=[2, 3])
            else:
                # NHWC: (B, H, W, C) → avg-pool spatial dims
                feat = feat.mean(dim=[1, 2])
        elif feat.ndim == 3:
            # (B, L, C) from sequence-output ViTs
            feat = feat.mean(dim=1)
        # Already (B, C) — nothing to do
        return self.bottleneck(feat)

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        features = self._extract_features(x)
        return self.gp(features)

    def predict(self, x: torch.Tensor):
        """Return likelihood posterior (probabilities) given input images."""
        gp_dist = self.forward(x)
        return self.likelihood(gp_dist)


# =========================================================================
#  INDUCING POINT INITIALISATION (K-Means)
# =========================================================================

@torch.no_grad()
def init_inducing_points_kmeans(
    svgp_model: SVGPClassifier,
    dataloader,
    n_inducing: int,
    n_subset: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract features from a data subset and cluster with K-Means.

    Returns
    -------
    centroids : torch.Tensor
        Shape ``(n_inducing, feature_dim)`` — centroid locations.
    feature_stds : torch.Tensor
        Per-dimension standard deviations of the collected features,
        used for kernel length-scale initialisation.
    """
    svgp_model.eval()
    features_list: list[np.ndarray] = []
    collected = 0
    for images, _, _ in dataloader:
        images = images.to(device)
        feat = svgp_model._extract_features(images)
        features_list.append(feat.cpu().numpy())
        collected += images.size(0)
        if collected >= n_subset:
            break

    all_features = np.concatenate(features_list, axis=0)[:n_subset]
    n_clusters = min(n_inducing, len(all_features))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(all_features)
    centroids = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)
    feature_stds = torch.tensor(
        all_features.std(axis=0), dtype=torch.float32
    ).clamp(min=1e-4)
    tqdm.write(f"K-Means inducing points initialised: {centroids.shape}")
    return centroids, feature_stds


def _init_kernel_lengthscales(
    svgp_model: SVGPClassifier,
    feature_stds: torch.Tensor,
    feature_dim: int,
) -> None:
    """Initialise RBF/Matérn ARD lengthscales from data statistics.

    With *D*-dimensional features whose per-dimension std is σ_d,
    the expected squared Euclidean distance between two random points
    is Σ 2σ_d².  Setting each lengthscale to ``σ_d · √(D)`` ensures
    that the kernel argument  Σ (x_d−z_d)²/l_d² ≈ 2  on average,
    yielding an initial kernel value of  exp(−1) ≈ 0.37  instead of the
    near-zero values produced by GPyTorch’s default lengthscale (≈0.7)
    in high dimensions.
    """
    import math
    base_kernel = svgp_model.gp.covar_module.base_kernel
    initial_ls = feature_stds * math.sqrt(feature_dim)
    base_kernel.lengthscale = initial_ls.unsqueeze(0).to(
        base_kernel.raw_lengthscale.device
    )
    tqdm.write(
        f"Kernel lengthscales initialised: "
        f"mean={initial_ls.mean():.4f} std={initial_ls.std():.4f}"
    )


# =========================================================================
#  UNCERTAINTY COMPUTATION
# =========================================================================

_EPS = 1e-7


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    """Element-wise binary entropy H(p) with numerical clamping."""
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def compute_ensemble_uncertainty(
    probs_list: List[np.ndarray],
) -> Dict[str, np.ndarray]:
    """Compute predictive statistics from an ensemble of probability arrays.

    Parameters
    ----------
    probs_list : list of np.ndarray
        Each array has shape ``(N,)`` and contains sigmoid probabilities
        from one ensemble member.

    Returns
    -------
    dict with keys:
        mean_prob, variance, predictive_entropy,
        aleatoric_uncertainty, epistemic_uncertainty
    """
    stacked = np.stack(probs_list, axis=0)  # (M, N)
    mean_prob = stacked.mean(axis=0)         # (N,)
    variance = stacked.var(axis=0)           # (N,)

    # H_total  = H(mean_prob)
    predictive_entropy = _binary_entropy(mean_prob)

    # H_aleatoric = mean of individual entropies
    individual_entropies = np.stack([_binary_entropy(p) for p in probs_list], axis=0)
    aleatoric = individual_entropies.mean(axis=0)

    # H_epistemic = mutual information = H_total - H_aleatoric
    epistemic = np.maximum(predictive_entropy - aleatoric, 0.0)

    return {
        "mean_prob": mean_prob,
        "variance": variance,
        "predictive_entropy": predictive_entropy,
        "aleatoric_uncertainty": aleatoric,
        "epistemic_uncertainty": epistemic,
    }


def compute_svgp_uncertainty(
    latent_mean: np.ndarray,
    latent_var: np.ndarray,
    probs: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute uncertainty decomposition from SVGP latent outputs.

    Parameters
    ----------
    latent_mean : np.ndarray  (N,)
        GP posterior mean in the latent space.
    latent_var : np.ndarray  (N,)
        GP posterior variance (epistemic uncertainty in latent space).
    probs : np.ndarray  (N,)
        Predicted probabilities after passing through the Bernoulli likelihood.
    """
    predictive_entropy = _binary_entropy(probs)

    # Epistemic: latent variance (the GP's own uncertainty)
    epistemic = latent_var.copy()

    # Aleatoric: residual = H_total − epistemic_normalised
    # We normalise the latent variance to entropy scale for the decomposition
    # using the relationship: aleatoric ≈ H_total - MI.
    # For Bernoulli likelihood the aleatoric noise is inherent in the
    # sigmoid squashing; approximate as H_total − f(epistemic).
    # A cleaner way: sample from the GP posterior and average entropies.
    # Here we use the direct formula consistent with the ensemble approach.
    aleatoric = np.maximum(predictive_entropy - epistemic, 0.0)

    return {
        "mean_prob": probs,
        "latent_mean": latent_mean,
        "latent_variance": latent_var,
        "predictive_entropy": predictive_entropy,
        "aleatoric_uncertainty": aleatoric,
        "epistemic_uncertainty": epistemic,
    }



# =========================================================================
#  TEMPERATURE SCALING (post-hoc calibration)
# =========================================================================

def _fit_temperature_scaling(
    probs: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Find the optimal temperature T* on a held-out set.

    Extracts the effective logit ``f = logit(p)`` from the model's output
    probabilities and minimises binary NLL over the single scalar T:

        NLL(T) = -mean[ y * log sigmoid(f/T) + (1-y) * log(1 - sigmoid(f/T)) ]

    This is the standard post-hoc temperature scaling formulation (Guo et al.,
    2017) and works regardless of the model type (SVGP, BCE network, etc.).
    Operating on ``logit(p)`` avoids assumptions about the internal GP latent
    space and is numerically stable for probs in (0, 1).

    Parameters
    ----------
    probs : np.ndarray  (N,)
        Model output probabilities on the calibration (validation) set.
    labels : np.ndarray  (N,) of 0/1
        Ground-truth binary labels.

    Returns
    -------
    float
        Optimal temperature T*.  Values > 1 soften overconfident models;
        values < 1 sharpen underconfident ones.
    """
    from scipy.optimize import minimize_scalar
    from scipy.special import expit, logit

    labels = labels.astype(np.float64)
    # Clip probs to avoid logit overflow
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    f = logit(p)  # effective logit: sigmoid(f) = p

    def nll(T: float) -> float:
        q = expit(f / T)
        q = np.clip(q, 1e-7, 1.0 - 1e-7)
        return -np.mean(labels * np.log(q) + (1.0 - labels) * np.log(1.0 - q))

    result = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(result.x)


def _apply_temperature(
    probs: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Return calibrated probabilities ``sigmoid(logit(p) / T)``."""
    from scipy.special import expit, logit
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return expit(logit(p) / temperature).astype(np.float32)


# =========================================================================
#  ENSEMBLE TRAINING
# =========================================================================

def _train_single_model(
    cfg: dict,
    member_seed: int,
    output_dir: Path,
    device: torch.device,
) -> Dict[str, float]:
    """Train one ensemble member — mirrors the logic in train_utils.train_model
    but with a specific seed and output directory."""
    model_type = "vit"
    train_cfg = cfg["train"][model_type]
    set_seed(member_seed)

    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

    train_loader, val_loader, _ = build_dataloaders(cfg, model_type)
    model = build_model(model_type, cfg).to(device)
    criterion = nn.BCEWithLogitsLoss()

    optimizer_name = train_cfg.get("optimizer", "adamw").lower()
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
        )
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=train_cfg["lr"],
            weight_decay=train_cfg["weight_decay"],
            momentum=train_cfg.get("momentum", 0.9),
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
        )
    scaler = GradScaler(enabled=use_amp)

    scheduler_cfg = train_cfg.get("scheduler", {})
    scheduler_type = str(scheduler_cfg.get("type", "none")).lower()
    scheduler = None
    if scheduler_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(scheduler_cfg.get("step_size", 5)),
            gamma=float(scheduler_cfg.get("gamma", 0.5)),
        )
    elif scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(train_cfg["epochs"]),
            eta_min=float(scheduler_cfg.get("min_lr", 1e-6)),
        )
    elif scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max",
            patience=int(scheduler_cfg.get("plateau_patience", 2)),
            factor=float(scheduler_cfg.get("plateau_factor", 0.5)),
            min_lr=float(scheduler_cfg.get("min_lr", 1e-6)),
        )

    early_cfg = train_cfg.get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 5))
    early_min_delta = float(early_cfg.get("min_delta", 0.0))
    early_counter = 0

    ensure_dir(str(output_dir))

    history: Dict[str, list] = {
        "train_loss": [], "val_loss": [], "val_auc_pr": [],
        "val_auc_roc": [], "val_f1": [], "val_threshold": [], "lr": [],
    }
    best_auc_pr = -1.0
    best_threshold = 0.5
    best_metrics: Dict[str, float] = {}
    best_meta_path = output_dir / "best_meta.json"

    epochs = train_cfg["epochs"]
    train_start = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        elif hasattr(getattr(train_loader, "batch_sampler", None), "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        freeze_epochs = train_cfg.get("freeze_backbone_epochs", 0)
        set_backbone_trainable(model, epoch >= freeze_epochs)

        model.train()
        running_loss = 0.0
        accumulation_steps = max(1, int(train_cfg.get("accumulation_steps", 1)))
        train_bar = tqdm(train_loader, desc=f"epoch {epoch+1}/{epochs}", unit="batch")
        optimizer.zero_grad(set_to_none=True)
        seen_samples = 0
        train_probs_list: list[np.ndarray] = []
        train_labels_list: list[np.ndarray] = []

        for step, (images, labels, _) in enumerate(train_bar):
            images = images.to(device)
            labels = labels.to(device)
            with autocast(device_type=device.type, enabled=use_amp):
                logits = model(images).squeeze(1)
                loss = criterion(logits, labels) / accumulation_steps

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            do_step = ((step + 1) % accumulation_steps == 0) or (step + 1 == len(train_loader))
            if do_step:
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            loss_value = loss.item() * accumulation_steps
            running_loss += loss_value * images.size(0)
            seen_samples += images.size(0)
            train_probs_list.append(torch.sigmoid(logits).detach().cpu().numpy())
            train_labels_list.append(labels.detach().cpu().numpy())
            if (step + 1) % 10 == 0:
                train_bar.set_postfix(loss=f"{running_loss / max(1, seen_samples):.4f}")

        train_denom = len(train_loader.sampler) if train_loader.sampler is not None else len(train_loader.dataset)
        train_loss = running_loss / train_denom

        model.eval()
        val_loss = 0.0
        val_probs_list: list[np.ndarray] = []
        val_labels_list: list[np.ndarray] = []
        with torch.no_grad():
            for images, labels, _ in tqdm(val_loader, desc="val", leave=False, unit="batch"):
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images).squeeze(1)
                loss = criterion(logits, labels)
                val_loss += loss.item() * images.size(0)
                val_probs_list.append(torch.sigmoid(logits).cpu().numpy())
                val_labels_list.append(labels.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_probs = np.concatenate(val_probs_list)
        val_labels = np.concatenate(val_labels_list)

        threshold_f1, val_f1 = find_best_f1_threshold(val_labels, val_probs)
        threshold_f2, _ = find_best_f2_threshold(val_labels, val_probs)
        threshold_se, _ = find_best_se_at_95sp_threshold(val_labels, val_probs)
        val_metrics_f1 = compute_metrics(val_labels, val_probs, threshold_f1)
        val_auc_pr = val_metrics_f1["auc_pr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc_pr"].append(val_auc_pr)
        history["val_auc_roc"].append(val_metrics_f1["auc_roc"])
        history["val_f1"].append(val_f1)
        history["val_threshold"].append(threshold_f1)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        save_json(history, str(output_dir / "history.json"))

        if val_auc_pr > best_auc_pr + early_min_delta:
            best_auc_pr = val_auc_pr
            best_threshold = threshold_f1
            best_metrics = val_metrics_f1
            early_counter = 0
            torch.save(model.state_dict(), str(output_dir / "best_model.pt"))
            save_json({
                "best_threshold": best_threshold,
                "best_threshold_f1": float(threshold_f1),
                "best_threshold_f2": float(threshold_f2),
                "best_threshold_se_at_95sp": float(threshold_se),
                "best_val_metrics": best_metrics,
                "best_val_auc_pr": best_auc_pr,
                "epoch": epoch + 1,
                "seed": member_seed,
            }, str(best_meta_path))
            tqdm.write(
                f"  Checkpoint saved: val_auc_pr={val_auc_pr:.4f} "
                f"thr_f1={threshold_f1:.4f} thr_f2={threshold_f2:.4f} thr_se95={threshold_se:.4f}"
            )
        elif early_enabled:
            early_counter += 1

        if scheduler is not None:
            if scheduler_type == "plateau":
                scheduler.step(val_auc_pr)
            else:
                scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        avg_time = (time.perf_counter() - train_start) / (epoch + 1)
        remaining = avg_time * (epochs - epoch - 1)
        tqdm.write(
            f"  Epoch {epoch+1}/{epochs} | train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_auc_pr={val_auc_pr:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} time={epoch_time:.1f}s ETA={remaining/60:.1f}m"
        )

        if early_enabled and early_counter >= early_patience:
            tqdm.write(f"  Early stopping at epoch {epoch+1}.")
            break

    return best_metrics


def train_ensemble(config_path: str | None = None) -> Dict[str, float]:
    """Train a Deep Ensemble of N ViT models with different seeds."""
    cfg = load_config(config_path)
    unc_cfg = resolve_uncertainty_cfg(cfg)
    ens_cfg = unc_cfg["ensemble"]
    train_cfg = cfg["train"]["vit"]

    device = get_device()
    if device.type == "cuda":
        tqdm.write(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        tqdm.write("CUDA not available. Training will run on CPU.")

    n_members = int(ens_cfg["n_members"])
    seeds = [int(s) for s in ens_cfg["seeds"]]

    model_dir = Path(cfg["paths"]["results_dir"]) / "vit"
    run_id = build_run_id(train_cfg.get("run_tag", ""))
    ensemble_dir = model_dir / run_id
    ensure_dir(str(ensemble_dir))
    log_dir = Path(cfg["paths"]["logs_dir"])
    ensure_dir(str(log_dir))

    all_metrics: list[dict] = []
    for i, seed in enumerate(seeds):
        tqdm.write(f"\n{'='*60}")
        tqdm.write(f"  ENSEMBLE MEMBER {i+1}/{n_members}  (seed={seed})")
        tqdm.write(f"{'='*60}")
        member_dir = ensemble_dir / f"member_{i}"
        metrics = _train_single_model(cfg, member_seed=seed, output_dir=member_dir, device=device)
        all_metrics.append(metrics)

    # Save ensemble metadata
    save_json({
        "mode": "ensemble",
        "n_members": n_members,
        "seeds": seeds,
        "member_dirs": [f"member_{i}" for i in range(n_members)],
    }, str(ensemble_dir / "ensemble_meta.json"))

    write_latest_run(model_dir, run_id)

    log_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_json({
        "mode": "ensemble",
        "n_members": n_members,
        "seeds": seeds,
        "run_dir": str(ensemble_dir),
        "member_metrics": all_metrics,
    }, str(log_dir / f"vit_train_{log_ts}.json"))

    return all_metrics[-1] if all_metrics else {}


# =========================================================================
#  SVGP TRAINING
# =========================================================================

def train_svgp(config_path: str | None = None) -> Dict[str, float]:
    """Train a SwinV2 + SVGP classifier in two phases."""
    cfg = load_config(config_path)
    unc_cfg = resolve_uncertainty_cfg(cfg)
    svgp_cfg = unc_cfg["svgp"]
    train_cfg = cfg["train"]["vit"]

    set_seed(train_cfg.get("seed", 42))
    device = get_device()
    if device.type == "cuda":
        tqdm.write(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        tqdm.write("CUDA not available. Training will run on CPU.")

    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    train_loader, val_loader, _ = build_dataloaders(cfg, "vit")

    # Build backbone (standard timm model with num_classes=1)
    backbone = build_model("vit", cfg)
    backbone_dim = get_backbone_feature_dim(backbone)
    feature_dim = int(svgp_cfg["feature_dim"])
    n_inducing = int(svgp_cfg["n_inducing"])

    # ---- Backbone initialisation ----------------------------------------
    backbone_init = str(svgp_cfg.get("backbone_init", "pretrained")).strip().lower()
    if backbone_init == "binary_checkpoint":
        ckpt_path = _resolve_binary_checkpoint(cfg, svgp_cfg)
        tqdm.write(f"Loading backbone from binary glaucoma checkpoint: {ckpt_path}")
        load_backbone_from_checkpoint(backbone, ckpt_path)
    else:
        tqdm.write("Backbone initialised from ImageNet pretrained weights.")

    # Strip the classification head — we replace it with GP
    backbone.reset_classifier(0)

    # Build SVGPClassifier with dummy inducing points (will be replaced)
    dummy_inducing = torch.randn(n_inducing, feature_dim)
    svgp_model = SVGPClassifier(
        backbone=backbone,
        backbone_dim=backbone_dim,
        feature_dim=feature_dim,
        inducing_points=dummy_inducing,
        kernel=svgp_cfg.get("kernel", "rbf"),
    ).to(device)

    # Initialise inducing points via K-Means
    tqdm.write("Initialising inducing points with K-Means...")
    inducing_points, feature_stds = init_inducing_points_kmeans(
        svgp_model, train_loader,
        n_inducing=n_inducing,
        n_subset=int(svgp_cfg["kmeans_subset"]),
        device=device,
    )
    inducing_points = inducing_points.to(device)
    # Replace the dummy inducing points
    svgp_model.gp.variational_strategy.inducing_points.data.copy_(inducing_points)

    # Initialise kernel lengthscales from feature statistics to avoid
    # near-zero RBF values in high-dimensional feature spaces.
    _init_kernel_lengthscales(svgp_model, feature_stds, feature_dim)

    likelihood = svgp_model.likelihood
    mll = VariationalELBO(likelihood, svgp_model.gp, num_data=len(train_loader.dataset))

    # ---- Output dirs ----
    model_dir = Path(cfg["paths"]["results_dir"]) / "vit"
    run_id = build_run_id(train_cfg.get("run_tag", ""))
    output_dir = model_dir / run_id
    ensure_dir(str(output_dir))
    log_dir = Path(cfg["paths"]["logs_dir"])
    ensure_dir(str(log_dir))

    history: Dict[str, list] = {
        "train_loss": [], "val_loss": [], "val_auc_pr": [],
        "val_auc_roc": [], "val_f1": [], "val_threshold": [],
        "lr": [], "phase": [],
    }
    best_auc_pr = -1.0
    best_threshold = 0.5
    best_metrics: Dict[str, float] = {}
    best_meta_path = output_dir / "best_meta.json"

    warmup_epochs = int(svgp_cfg["warmup_epochs"])
    total_epochs = int(train_cfg["epochs"])
    early_cfg = train_cfg.get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 5))
    early_min_delta = float(early_cfg.get("min_delta", 0.0))
    early_counter = 0

    # =====================================================================
    #  Phase 1: Warmup — freeze backbone, train GP + bottleneck only
    # =====================================================================
    tqdm.write(f"\n--- SVGP Phase 1: Warmup ({warmup_epochs} epochs, backbone frozen) ---")
    for param in svgp_model.backbone.parameters():
        param.requires_grad = False

    gp_params = list(svgp_model.bottleneck.parameters()) + \
                list(svgp_model.gp.parameters()) + \
                list(likelihood.parameters())
    optimizer_gp = torch.optim.Adam(gp_params, lr=float(svgp_cfg["lr_gp"]))

    train_start = time.perf_counter()
    for epoch in range(warmup_epochs):
        epoch_start = time.perf_counter()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        elif hasattr(getattr(train_loader, "batch_sampler", None), "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        svgp_model.train()
        likelihood.train()
        running_loss = 0.0
        seen = 0
        train_bar = tqdm(train_loader, desc=f"warmup {epoch+1}/{warmup_epochs}", unit="batch")
        for images, labels, _ in train_bar:
            images = images.to(device)
            labels = labels.to(device)
            optimizer_gp.zero_grad()
            # AMP only for the backbone feature extraction; GPyTorch ELBO
            # (Cholesky, log-det) is numerically unstable in float16.
            with autocast(device_type=device.type, enabled=use_amp):
                features = svgp_model._extract_features(images)
            features = features.float()  # ensure float32 for GP
            gp_dist = svgp_model.gp(features)
            loss = -mll(gp_dist, labels)
            loss.backward()
            optimizer_gp.step()
            running_loss += loss.item() * images.size(0)
            seen += images.size(0)
            if seen % (10 * images.size(0)) == 0:
                train_bar.set_postfix(loss=f"{running_loss / max(1, seen):.4f}")

        train_loss = running_loss / max(1, seen)

        # Validate
        val_probs, val_labels = _svgp_validate(svgp_model, val_loader, device)
        threshold_f1, val_f1 = find_best_f1_threshold(val_labels, val_probs)
        val_metrics_f1 = compute_metrics(val_labels, val_probs, threshold_f1)
        val_auc_pr = val_metrics_f1["auc_pr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(0.0)  # ELBO loss, not directly comparable
        history["val_auc_pr"].append(val_auc_pr)
        history["val_auc_roc"].append(val_metrics_f1["auc_roc"])
        history["val_f1"].append(val_f1)
        history["val_threshold"].append(threshold_f1)
        history["lr"].append(float(optimizer_gp.param_groups[0]["lr"]))
        history["phase"].append("warmup")
        save_json(history, str(output_dir / "history.json"))

        if val_auc_pr > best_auc_pr + early_min_delta:
            best_auc_pr = val_auc_pr
            best_threshold = threshold_f1
            best_metrics = val_metrics_f1
            _save_svgp_checkpoint(svgp_model, likelihood, output_dir, best_meta_path,
                                  threshold_f1, epoch, val_auc_pr, train_cfg)

        epoch_time = time.perf_counter() - epoch_start
        tqdm.write(
            f"  Warmup {epoch+1}/{warmup_epochs} | loss={train_loss:.4f} "
            f"val_auc_pr={val_auc_pr:.4f} time={epoch_time:.1f}s"
        )

    # =====================================================================
    #  Phase 2: End-to-end fine-tuning
    # =====================================================================
    finetune_epochs = total_epochs - warmup_epochs
    tqdm.write(f"\n--- SVGP Phase 2: End-to-end ({finetune_epochs} epochs) ---")
    for param in svgp_model.backbone.parameters():
        param.requires_grad = True

    # Two parameter groups: backbone with weight decay, GP head WITHOUT.
    # The ELBO already includes KL regularisation for variational parameters;
    # additional weight decay pushes them toward 0 and prevents learning.
    bb_wd = float(train_cfg.get("weight_decay", 0.05))
    optimizer_e2e = torch.optim.AdamW([
        {"params": svgp_model.backbone.parameters(),
         "lr": float(svgp_cfg["lr_backbone_finetune"]),
         "weight_decay": bb_wd},
        {"params": list(svgp_model.bottleneck.parameters()) +
                   list(svgp_model.gp.parameters()) +
                   list(likelihood.parameters()),
         "lr": float(svgp_cfg["lr_gp"]),
         "weight_decay": 0.0},
    ])

    scheduler_e2e = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_e2e, T_max=finetune_epochs,
        eta_min=float(train_cfg.get("scheduler", {}).get("min_lr", 1e-6)),
    )
    scaler_e2e = GradScaler(enabled=use_amp)

    for epoch in range(finetune_epochs):
        global_epoch = warmup_epochs + epoch
        epoch_start = time.perf_counter()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(global_epoch)
        elif hasattr(getattr(train_loader, "batch_sampler", None), "set_epoch"):
            train_loader.batch_sampler.set_epoch(global_epoch)

        svgp_model.train()
        likelihood.train()
        running_loss = 0.0
        seen = 0
        accumulation_steps = max(1, int(train_cfg.get("accumulation_steps", 1)))
        train_bar = tqdm(train_loader, desc=f"e2e {epoch+1}/{finetune_epochs}", unit="batch")
        optimizer_e2e.zero_grad(set_to_none=True)

        for step, (images, labels, _) in enumerate(train_bar):
            images = images.to(device)
            labels = labels.to(device)
            # AMP for backbone feature extraction only; GPyTorch ELBO must
            # run in float32 to avoid numerical instability in Cholesky solves.
            with autocast(device_type=device.type, enabled=use_amp):
                features = svgp_model._extract_features(images)
            features = features.float()  # ensure float32 for GP
            gp_dist = svgp_model.gp(features)
            loss = -mll(gp_dist, labels) / accumulation_steps
            if use_amp:
                scaler_e2e.scale(loss).backward()
            else:
                loss.backward()

            do_step = ((step + 1) % accumulation_steps == 0) or (step + 1 == len(train_loader))
            if do_step:
                if use_amp:
                    scaler_e2e.unscale_(optimizer_e2e)
                torch.nn.utils.clip_grad_norm_(svgp_model.parameters(), 1.0)
                if use_amp:
                    scaler_e2e.step(optimizer_e2e)
                    scaler_e2e.update()
                else:
                    optimizer_e2e.step()
                optimizer_e2e.zero_grad(set_to_none=True)

            loss_val = loss.item() * accumulation_steps
            running_loss += loss_val * images.size(0)
            seen += images.size(0)

        train_loss = running_loss / max(1, seen)
        scheduler_e2e.step()

        # Validate
        val_probs, val_labels = _svgp_validate(svgp_model, val_loader, device)
        threshold_f1, val_f1 = find_best_f1_threshold(val_labels, val_probs)
        threshold_f2, _ = find_best_f2_threshold(val_labels, val_probs)
        threshold_se, _ = find_best_se_at_95sp_threshold(val_labels, val_probs)
        val_metrics_f1 = compute_metrics(val_labels, val_probs, threshold_f1)
        val_auc_pr = val_metrics_f1["auc_pr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(0.0)
        history["val_auc_pr"].append(val_auc_pr)
        history["val_auc_roc"].append(val_metrics_f1["auc_roc"])
        history["val_f1"].append(val_f1)
        history["val_threshold"].append(threshold_f1)
        history["lr"].append(float(optimizer_e2e.param_groups[0]["lr"]))
        history["phase"].append("e2e")
        save_json(history, str(output_dir / "history.json"))

        if val_auc_pr > best_auc_pr + early_min_delta:
            best_auc_pr = val_auc_pr
            best_threshold = threshold_f1
            best_metrics = val_metrics_f1
            early_counter = 0
            _save_svgp_checkpoint(svgp_model, likelihood, output_dir, best_meta_path,
                                  threshold_f1, global_epoch, val_auc_pr, train_cfg)
            tqdm.write(
                f"  Checkpoint saved: val_auc_pr={val_auc_pr:.4f} "
                f"thr_f1={threshold_f1:.4f}"
            )
        elif early_enabled:
            early_counter += 1

        epoch_time = time.perf_counter() - epoch_start
        avg_time = (time.perf_counter() - train_start) / (global_epoch + 1)
        remaining = avg_time * (total_epochs - global_epoch - 1)
        tqdm.write(
            f"  E2E {epoch+1}/{finetune_epochs} | loss={train_loss:.4f} "
            f"val_auc_pr={val_auc_pr:.4f} "
            f"lr_bb={optimizer_e2e.param_groups[0]['lr']:.2e} "
            f"time={epoch_time:.1f}s ETA={remaining/60:.1f}m"
        )

        if early_enabled and early_counter >= early_patience:
            tqdm.write(f"  Early stopping at epoch {global_epoch+1}.")
            break

    # Save ensemble/svgp metadata
    save_json({"mode": "svgp", "svgp_cfg": svgp_cfg}, str(output_dir / "svgp_meta.json"))
    write_latest_run(model_dir, run_id)

    log_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_json({
        "mode": "svgp",
        "run_dir": str(output_dir),
        "best_val_auc_pr": best_auc_pr,
        "best_threshold": best_threshold,
        "best_val_metrics": best_metrics,
    }, str(log_dir / f"vit_train_{log_ts}.json"))

    return best_metrics


# ---- SVGP helpers ----

@torch.no_grad()
def _svgp_validate(
    svgp_model: SVGPClassifier, val_loader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Run SVGP validation and return (probs, labels)."""
    svgp_model.eval()
    svgp_model.likelihood.eval()
    probs_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for images, labels, _ in val_loader:
        images = images.to(device)
        gp_dist = svgp_model(images)
        pred = svgp_model.likelihood(gp_dist)
        probs_list.append(pred.mean.cpu().numpy())
        labels_list.append(labels.numpy())
    return np.concatenate(probs_list), np.concatenate(labels_list)


def _save_svgp_checkpoint(
    svgp_model: SVGPClassifier,
    likelihood: BernoulliLikelihood,
    output_dir: Path,
    best_meta_path: Path,
    threshold_f1: float,
    epoch: int,
    val_auc_pr: float,
    train_cfg: dict,
) -> None:
    torch.save({
        "model_state": svgp_model.state_dict(),
        "likelihood_state": likelihood.state_dict(),
    }, str(output_dir / "best_model.pt"))
    save_json({
        "best_threshold": float(threshold_f1),
        "best_threshold_f1": float(threshold_f1),
        "best_val_auc_pr": float(val_auc_pr),
        "epoch": epoch + 1,
        "mode": "svgp",
    }, str(best_meta_path))


# =========================================================================
#  ENSEMBLE INFERENCE (used by test_utils)
# =========================================================================

def test_ensemble(config_path: str | None = None) -> Dict:
    """Load all ensemble members, run inference, compute uncertainty."""
    import json
    import pandas as pd
    from metrics import sensitivity_at_95_specificity

    cfg = load_config(config_path)
    unc_cfg = resolve_uncertainty_cfg(cfg)
    ens_cfg = unc_cfg["ensemble"]
    device = get_device()
    n_members = int(ens_cfg["n_members"])

    runs_cfg = cfg.get("runs", {})
    run_id = runs_cfg.get("vit") or runs_cfg.get("default")
    from utils import resolve_run_dir
    ensemble_dir = resolve_run_dir(cfg["paths"]["results_dir"], "vit", run_id)
    if not ensemble_dir.exists():
        raise FileNotFoundError(f"Ensemble directory not found: {ensemble_dir}")
    ensure_dir(str(ensemble_dir))

    _train_loader, val_loader, test_loader = build_dataloaders(cfg, "vit")

    # Collect probabilities from all members
    member_test_probs: list[np.ndarray] = []
    member_val_probs: list[np.ndarray] = []
    test_labels = None
    test_eye_ids = None
    val_labels = None
    val_eye_ids = None

    for i in range(n_members):
        member_dir = ensemble_dir / f"member_{i}"
        checkpoint = member_dir / "best_model.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing checkpoint for member {i}: {checkpoint}")

        model = build_model("vit", cfg).to(device)
        state_dict = torch.load(str(checkpoint), map_location=device, weights_only=True)
        if isinstance(state_dict, dict) and "model_state" in state_dict:
            state_dict = state_dict["model_state"]
        model.load_state_dict(state_dict)
        model.eval()

        # Test inference
        t_probs, t_labels, t_ids = _collect_probs_and_labels_standard(model, test_loader, device)
        member_test_probs.append(t_probs)
        if test_labels is None:
            test_labels = t_labels
            test_eye_ids = t_ids

        # Validation inference
        v_probs, v_labels, v_ids = _collect_probs_and_labels_standard(model, val_loader, device)
        member_val_probs.append(v_probs)
        if val_labels is None:
            val_labels = v_labels
            val_eye_ids = v_ids

        tqdm.write(f"  Member {i} inference done.")

    # Compute ensemble uncertainty
    test_unc = compute_ensemble_uncertainty(member_test_probs)
    val_unc = compute_ensemble_uncertainty(member_val_probs)

    # Compute thresholds on validation set using mean_prob
    val_mean_prob = val_unc["mean_prob"]
    threshold_f1, _ = find_best_f1_threshold(val_labels, val_mean_prob)
    threshold_f2, _ = find_best_f2_threshold(val_labels, val_mean_prob)
    se_result = sensitivity_at_95_specificity(
        val_labels, val_mean_prob, min_specificity=cfg["eval"]["min_specificity"]
    )
    threshold_se = float(se_result["threshold"])
    standard_threshold = 0.5

    # --- Build test metrics ---
    test_mean_prob = test_unc["mean_prob"]
    metrics = _build_hierarchical_metrics(
        test_labels, test_mean_prob, standard_threshold, threshold_f1, threshold_f2, threshold_se, cfg
    )
    val_metrics = _build_hierarchical_metrics(
        val_labels, val_mean_prob, standard_threshold, threshold_f1, threshold_f2, threshold_se, cfg
    )

    # Save predictions with uncertainty columns
    _save_predictions_with_uncertainty(
        ensemble_dir, "test_predictions.csv",
        test_eye_ids, test_labels, test_mean_prob,
        standard_threshold, threshold_f1, threshold_f2, threshold_se,
        test_unc,
    )
    _save_predictions_with_uncertainty(
        ensemble_dir, "val_predictions.csv",
        val_eye_ids, val_labels, val_mean_prob,
        standard_threshold, threshold_f1, threshold_f2, threshold_se,
        val_unc,
    )

    save_json(metrics, str(ensemble_dir / "test_metrics.json"))

    # Update best_meta
    save_json({
        "mode": "ensemble",
        "standard_threshold": float(standard_threshold),
        "best_threshold_f1": float(threshold_f1),
        "best_threshold_f2": float(threshold_f2),
        "best_threshold_se_at_95sp": float(threshold_se),
    }, str(ensemble_dir / "best_meta.json"))

    return metrics


# =========================================================================
#  SVGP INFERENCE (used by test_utils)
# =========================================================================

def test_svgp(config_path: str | None = None) -> Dict:
    """Load SVGP model, run inference, compute uncertainty."""
    import json
    import pandas as pd
    from metrics import sensitivity_at_95_specificity

    cfg = load_config(config_path)
    unc_cfg = resolve_uncertainty_cfg(cfg)
    svgp_cfg = unc_cfg["svgp"]
    train_cfg = cfg["train"]["vit"]
    device = get_device()

    runs_cfg = cfg.get("runs", {})
    run_id = runs_cfg.get("vit") or runs_cfg.get("default")
    from utils import resolve_run_dir
    output_dir = resolve_run_dir(cfg["paths"]["results_dir"], "vit", run_id)
    if not output_dir.exists():
        raise FileNotFoundError(f"SVGP run directory not found: {output_dir}")
    ensure_dir(str(output_dir))

    _train_loader, val_loader, test_loader = build_dataloaders(cfg, "vit")

    # Rebuild SVGP model
    backbone = build_model("vit", cfg)
    backbone_dim = get_backbone_feature_dim(backbone)
    feature_dim = int(svgp_cfg["feature_dim"])
    n_inducing = int(svgp_cfg["n_inducing"])
    backbone.reset_classifier(0)

    dummy_inducing = torch.randn(n_inducing, feature_dim)
    svgp_model = SVGPClassifier(
        backbone=backbone,
        backbone_dim=backbone_dim,
        feature_dim=feature_dim,
        inducing_points=dummy_inducing,
        kernel=svgp_cfg.get("kernel", "rbf"),
    ).to(device)

    checkpoint = torch.load(str(output_dir / "best_model.pt"), map_location=device, weights_only=True)
    svgp_model.load_state_dict(checkpoint["model_state"])
    svgp_model.likelihood.load_state_dict(checkpoint["likelihood_state"])
    svgp_model.eval()
    svgp_model.likelihood.eval()

    # Inference
    def _infer_svgp_loader(loader):
        probs_list, latent_means, latent_vars, labels_list, ids_list = [], [], [], [], []
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            for images, labels, eye_ids in tqdm(loader, desc="svgp infer", leave=False):
                images = images.to(device)
                gp_dist = svgp_model(images)
                pred = svgp_model.likelihood(gp_dist)
                probs_list.append(pred.mean.cpu().numpy())
                latent_means.append(gp_dist.mean.cpu().numpy())
                latent_vars.append(gp_dist.variance.cpu().numpy())
                labels_list.append(labels.numpy())
                ids_list.extend(eye_ids)
        return (
            np.concatenate(probs_list),
            np.concatenate(latent_means),
            np.concatenate(latent_vars),
            np.concatenate(labels_list),
            ids_list,
        )

    test_probs, test_lm, test_lv, test_labels, test_ids = _infer_svgp_loader(test_loader)
    val_probs, val_lm, val_lv, val_labels, val_ids = _infer_svgp_loader(val_loader)

    # ---- Temperature scaling (post-hoc calibration) ----------------------
    temperature: float = 1.0
    if bool(svgp_cfg.get("temperature_scaling", False)):
        temperature = _fit_temperature_scaling(val_probs, val_labels)
        tqdm.write(f"  Temperature scaling: T = {temperature:.4f}")
        # Replace raw probs with calibrated ones (ranking is preserved)
        val_probs = _apply_temperature(val_probs, temperature)
        test_probs = _apply_temperature(test_probs, temperature)
    # ----------------------------------------------------------------------

    test_unc = compute_svgp_uncertainty(test_lm, test_lv, test_probs)
    val_unc = compute_svgp_uncertainty(val_lm, val_lv, val_probs)

    # Thresholds from validation
    threshold_f1, _ = find_best_f1_threshold(val_labels, val_probs)
    threshold_f2, _ = find_best_f2_threshold(val_labels, val_probs)
    se_result = sensitivity_at_95_specificity(
        val_labels, val_probs, min_specificity=cfg["eval"]["min_specificity"]
    )
    threshold_se = float(se_result["threshold"])
    standard_threshold = 0.5

    metrics = _build_hierarchical_metrics(
        test_labels, test_probs, standard_threshold, threshold_f1, threshold_f2, threshold_se, cfg
    )

    _save_predictions_with_uncertainty(
        output_dir, "test_predictions.csv",
        test_ids, test_labels, test_probs,
        standard_threshold, threshold_f1, threshold_f2, threshold_se,
        test_unc,
    )
    _save_predictions_with_uncertainty(
        output_dir, "val_predictions.csv",
        val_ids, val_labels, val_probs,
        standard_threshold, threshold_f1, threshold_f2, threshold_se,
        val_unc,
    )

    save_json(metrics, str(output_dir / "test_metrics.json"))

    save_json({
        "mode": "svgp",
        "temperature": temperature,
        "standard_threshold": float(standard_threshold),
        "best_threshold_f1": float(threshold_f1),
        "best_threshold_f2": float(threshold_f2),
        "best_threshold_se_at_95sp": float(threshold_se),
    }, str(output_dir / "best_meta.json"))

    return metrics


# =========================================================================
#  SVGP TRAINING/INFERENCE FOR INDIVIDUAL SYMPTOM MODELS
# =========================================================================

def train_svgp_symptom(symptom: str, config_path: str | None = None) -> Dict:
    """Train an SVGP model for a single glaucoma symptom.

    Mirrors ``train_svgp`` but uses the symptom-specific dataloaders and model
    builder, and saves to ``results/vit_multilabel/{SYMPTOM}/{run_id}/``.

    Parameters
    ----------
    symptom : str
        Symptom code, e.g. ``"ANRS"``, ``"DH"``, ``"LC"``.
    config_path : str | None
        Path to ``configs.yaml``.
    """
    from data import build_symptom_dataloaders
    from vit_multilabel_utils import build_symptom_model, resolve_symptom_cfg
    from utils import build_run_id, write_latest_run

    cfg = load_config(config_path)
    symptom_key = symptom.strip().upper()
    train_cfg = cfg["train"]["vit_multilabel"]
    symptom_cfg = resolve_symptom_cfg(cfg, symptom_key)
    svgp_cfg = symptom_cfg.get("uncertainty", {}).get("svgp", {})
    device = get_device()

    feature_dim   = int(svgp_cfg.get("feature_dim", 32))
    n_inducing    = int(svgp_cfg.get("n_inducing", 64))
    kernel        = str(svgp_cfg.get("kernel", "rbf"))
    warmup_epochs = int(svgp_cfg.get("warmup_epochs", 2))
    lr_gp         = float(svgp_cfg.get("lr_gp", 1e-3))
    lr_finetune   = float(svgp_cfg.get("lr_backbone_finetune", 1e-5))
    kmeans_subset = int(svgp_cfg.get("kmeans_subset", 500))
    backbone_init = str(svgp_cfg.get("backbone_init", "binary_checkpoint"))
    temp_scaling  = bool(svgp_cfg.get("temperature_scaling", False))
    set_seed(int(symptom_cfg.get("seed", 42)))

    use_amp = bool(symptom_cfg.get("use_amp", True)) and device.type == "cuda"
    epochs  = int(symptom_cfg.get("epochs", train_cfg.get("epochs", 50)))

    train_loader, val_loader, _ = build_symptom_dataloaders(cfg, symptom_key)

    # Build backbone — use symptom model builder (returns num_classes=1 SwinV2)
    backbone = build_symptom_model(cfg, symptom_cfg, device)
    from models import get_backbone_feature_dim

    # Optional: init backbone from binary glaucoma checkpoint
    if backbone_init == "binary_checkpoint":
        runs_cfg = cfg.get("runs", {})
        bin_run_id = runs_cfg.get("vit") or runs_cfg.get("default")
        if bin_run_id:
            bin_run_dir = Path(cfg["paths"]["results_dir"]) / "vit" / bin_run_id
            bin_ckpt = bin_run_dir / "best_model.pt"
            if not bin_ckpt.exists() and (bin_run_dir / "member_0" / "best_model.pt").exists():
                bin_ckpt = bin_run_dir / "member_0" / "best_model.pt"

            if bin_ckpt.exists():
                from models import load_backbone_from_checkpoint
                tqdm.write(f"  Loading backbone from binary checkpoint: {bin_ckpt}")
                load_backbone_from_checkpoint(backbone, bin_ckpt)
            else:
                tqdm.write(f"  Binary checkpoint not found ({bin_ckpt}); using symptom init.")
        else:
            tqdm.write("  runs.vit not set; using symptom init weights.")

    backbone_dim = get_backbone_feature_dim(backbone)
    backbone.reset_classifier(0)
    backbone = backbone.to(device)

    tqdm.write("Initialising inducing points with K-Means...")
    dummy_ip = torch.zeros(n_inducing, feature_dim)
    svgp_model = SVGPClassifier(backbone, backbone_dim, feature_dim, dummy_ip, kernel).to(device)
    likelihood = svgp_model.likelihood

    centroids, feature_stds = init_inducing_points_kmeans(
        svgp_model, train_loader, n_inducing, kmeans_subset, device
    )
    svgp_model.gp.variational_strategy.inducing_points.data.copy_(centroids)
    _init_kernel_lengthscales(svgp_model, feature_stds, feature_dim)
    tqdm.write(f"K-Means inducing points initialised: {centroids.shape}")

    # Output directory
    model_dir = Path(cfg["paths"]["results_dir"]) / "vit_multilabel" / symptom_key
    run_tag = symptom_cfg.get("run_tag", f"swinv2_{symptom_key.lower()}_svgp")
    run_id = build_run_id(run_tag)
    output_dir = model_dir / run_id
    ensure_dir(str(output_dir))
    best_meta_path = output_dir / "best_meta.json"

    scaler = GradScaler(enabled=use_amp)
    best_val_auc_pr = -1.0
    threshold_f1 = 0.5

    # ---- Warmup phase (backbone frozen) ----
    tqdm.write(f"\n--- SVGP Symptom {symptom_key} Warmup ({warmup_epochs} epochs) ---")
    for param in svgp_model.backbone.parameters():
        param.requires_grad = False
    for param in svgp_model.bottleneck.parameters():
        param.requires_grad = False

    gp_params = list(svgp_model.gp.parameters()) + list(likelihood.parameters())
    warmup_opt = torch.optim.Adam(gp_params, lr=lr_gp)
    mll = VariationalELBO(likelihood, svgp_model.gp, num_data=len(train_loader.dataset))

    for epoch in range(warmup_epochs):
        svgp_model.train(); likelihood.train()
        run_loss = 0.0; seen = 0
        bar = tqdm(train_loader, desc=f"warmup {epoch+1}/{warmup_epochs}", leave=False)
        for images, labels, _ in bar:
            images, labels = images.to(device), labels.float().to(device)
            warmup_opt.zero_grad()
            with autocast(device_type=device.type, enabled=use_amp), gpytorch.settings.cholesky_jitter(1e-4):
                out = svgp_model(images)
                loss = -mll(out, labels)
            if use_amp:
                scaler.scale(loss).backward(); scaler.step(warmup_opt); scaler.update()
            else:
                loss.backward(); warmup_opt.step()
            run_loss += loss.item() * images.size(0); seen += images.size(0)
            bar.set_postfix(loss=f"{run_loss/max(1,seen):.4f}")

        with gpytorch.settings.cholesky_jitter(1e-4):
            val_probs, val_labels = _collect_val_probs_svgp(svgp_model, likelihood, val_loader, device)
            threshold_f1, _ = find_best_f1_threshold(val_labels, val_probs)
            val_metrics_f1 = compute_metrics(val_labels, val_probs, threshold_f1)
            val_auc_pr = val_metrics_f1["auc_pr"]
        tqdm.write(f"  Warmup {epoch+1}/{warmup_epochs} | val_auc_pr={val_auc_pr:.4f}")

    # ---- End-to-end phase ----
    for param in svgp_model.parameters():
        param.requires_grad = True
    all_params = [
        {"params": svgp_model.backbone.parameters(),   "lr": lr_finetune},
        {"params": svgp_model.bottleneck.parameters(), "lr": lr_finetune},
        {"params": svgp_model.gp.parameters(),         "lr": lr_gp},
        {"params": likelihood.parameters(),             "lr": lr_gp},
    ]
    e2e_opt = torch.optim.Adam(all_params)
    early_cfg = symptom_cfg.get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 20))
    early_min_delta = float(early_cfg.get("min_delta", 0.0))
    early_counter = 0

    tqdm.write(f"\n--- SVGP Symptom {symptom_key} End-to-End ({epochs} epochs) ---")
    for epoch in range(epochs):
        svgp_model.train(); likelihood.train()
        run_loss = 0.0; seen = 0
        bar = tqdm(train_loader, desc=f"e2e {epoch+1}/{epochs}", leave=False)
        for images, labels, _ in bar:
            images, labels = images.to(device), labels.float().to(device)
            e2e_opt.zero_grad()
            with autocast(device_type=device.type, enabled=use_amp), gpytorch.settings.cholesky_jitter(1e-4):
                out = svgp_model(images)
                loss = -mll(out, labels)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(e2e_opt)
                torch.nn.utils.clip_grad_norm_(svgp_model.parameters(), 1.0)
                scaler.step(e2e_opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(svgp_model.parameters(), 1.0)
                e2e_opt.step()
            run_loss += loss.item() * images.size(0); seen += images.size(0)
            bar.set_postfix(loss=f"{run_loss/max(1,seen):.4f}")

        with gpytorch.settings.cholesky_jitter(1e-4):
            val_probs, val_labels = _collect_val_probs_svgp(svgp_model, likelihood, val_loader, device)
            threshold_f1, _ = find_best_f1_threshold(val_labels, val_probs)
            val_metrics_f1 = compute_metrics(val_labels, val_probs, threshold_f1)
            val_auc_pr = val_metrics_f1["auc_pr"]
        tqdm.write(
            f"  E2E {epoch+1}/{epochs} | loss={run_loss/max(1,seen):.4f} val_auc_pr={val_auc_pr:.4f}"
        )

        if val_auc_pr > best_val_auc_pr + early_min_delta:
            best_val_auc_pr = val_auc_pr
            _save_svgp_checkpoint(
                svgp_model, likelihood, output_dir, best_meta_path,
                threshold_f1, epoch, val_auc_pr, symptom_cfg,
            )
            early_counter = 0
        elif early_enabled:
            early_counter += 1

        if early_enabled and early_counter >= early_patience:
            tqdm.write(f"  Early stopping at epoch {epoch+1}.")
            break

    write_latest_run(model_dir, run_id)
    tqdm.write(f"\nBest val_auc_pr = {best_val_auc_pr:.4f} | run_id = {run_id}")
    return {"val_auc_pr": best_val_auc_pr, "run_id": run_id}


def _collect_val_probs_svgp(svgp_model, likelihood, loader, device):
    """Collect val probs and labels for threshold selection during training."""
    probs_list, labels_list = [], []
    svgp_model.eval(); likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        for images, labels, _ in loader:
            images = images.to(device)
            gp_dist = svgp_model(images)
            pred = likelihood(gp_dist)
            probs_list.append(pred.mean.cpu().numpy())
            labels_list.append(labels.numpy())
    return np.concatenate(probs_list).ravel(), np.concatenate(labels_list).ravel().astype(int)


def test_svgp_symptom(symptom: str, config_path: str | None = None) -> Dict:
    """Load and evaluate an SVGP symptom model on the test set.

    Mirrors ``test_svgp`` but uses symptom-specific dataloaders and paths.
    """
    import pandas as pd
    from data import build_symptom_dataloaders
    from vit_multilabel_utils import build_symptom_model, resolve_symptom_cfg
    from metrics import sensitivity_at_95_specificity

    cfg = load_config(config_path)
    symptom_key = symptom.strip().upper()
    train_cfg = cfg["train"]["vit_multilabel"]
    symptom_cfg = resolve_symptom_cfg(cfg, symptom_key)
    svgp_cfg = symptom_cfg.get("uncertainty", {}).get("svgp", {})
    device = get_device()

    feature_dim = int(svgp_cfg.get("feature_dim", 32))
    n_inducing  = int(svgp_cfg.get("n_inducing", 64))
    kernel      = str(svgp_cfg.get("kernel", "rbf"))
    temp_scaling = bool(svgp_cfg.get("temperature_scaling", False))

    model_dir = Path(cfg["paths"]["results_dir"]) / "vit_multilabel" / symptom_key
    latest_file = model_dir / "latest.txt"
    if not latest_file.exists():
        raise FileNotFoundError(
            f"No SVGP run found for symptom {symptom_key}. Train first."
        )
    run_id = latest_file.read_text(encoding="utf-8").strip()
    output_dir = model_dir / run_id
    if not output_dir.exists():
        raise FileNotFoundError(f"SVGP run directory not found: {output_dir}")

    _, val_loader, test_loader = build_symptom_dataloaders(cfg, symptom_key)

    backbone = build_symptom_model(cfg, symptom_cfg, device)
    from models import get_backbone_feature_dim
    backbone_dim = get_backbone_feature_dim(backbone)
    backbone.reset_classifier(0)
    backbone = backbone.to(device)

    dummy_ip = torch.zeros(n_inducing, feature_dim)
    svgp_model = SVGPClassifier(backbone, backbone_dim, feature_dim, dummy_ip, kernel).to(device)

    ckpt = torch.load(str(output_dir / "best_model.pt"), map_location=device, weights_only=True)
    svgp_model.load_state_dict(ckpt["model_state"])
    svgp_model.likelihood.load_state_dict(ckpt["likelihood_state"])
    svgp_model.eval(); svgp_model.likelihood.eval()

    def _infer(loader):
        probs_list, lms, lvs, labels_list, ids_list = [], [], [], [], []
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            for images, labels, eye_ids in tqdm(loader, desc="svgp infer", leave=False):
                images = images.to(device)
                gp_dist = svgp_model(images)
                pred = svgp_model.likelihood(gp_dist)
                probs_list.append(pred.mean.cpu().numpy())
                lms.append(gp_dist.mean.cpu().numpy())
                lvs.append(gp_dist.variance.cpu().numpy())
                labels_list.append(labels.numpy())
                ids_list.extend(eye_ids)
        return (
            np.concatenate(probs_list), np.concatenate(lms),
            np.concatenate(lvs), np.concatenate(labels_list), ids_list,
        )

    test_probs, test_lm, test_lv, test_labels, test_ids = _infer(test_loader)
    val_probs,  val_lm,  val_lv,  val_labels,  val_ids  = _infer(val_loader)

    # Temperature scaling
    temperature: float = 1.0
    if temp_scaling:
        temperature = _fit_temperature_scaling(val_probs, val_labels)
        tqdm.write(f"  Temperature scaling: T = {temperature:.4f}")
        val_probs  = _apply_temperature(val_probs,  temperature)
        test_probs = _apply_temperature(test_probs, temperature)

    test_unc = compute_svgp_uncertainty(test_lm, test_lv, test_probs)
    val_unc  = compute_svgp_uncertainty(val_lm,  val_lv,  val_probs)

    threshold_f1, _ = find_best_f1_threshold(val_labels, val_probs)
    threshold_f2, _ = find_best_f2_threshold(val_labels, val_probs)
    se_result = sensitivity_at_95_specificity(
        val_labels, val_probs,
        min_specificity=cfg.get("eval", {}).get("min_specificity", 0.95),
    )
    threshold_se = float(se_result["threshold"])
    standard_threshold = 0.5

    metrics = _build_hierarchical_metrics(
        test_labels, test_probs,
        standard_threshold, threshold_f1, threshold_f2, threshold_se, cfg,
    )

    _save_predictions_with_uncertainty(
        output_dir, "test_predictions.csv",
        test_ids, test_labels, test_probs,
        standard_threshold, threshold_f1, threshold_f2, threshold_se,
        test_unc,
    )
    _save_predictions_with_uncertainty(
        output_dir, "val_predictions.csv",
        val_ids, val_labels, val_probs,
        standard_threshold, threshold_f1, threshold_f2, threshold_se,
        val_unc,
    )

    save_json(metrics, str(output_dir / "test_metrics.json"))
    save_json({
        "symptom": symptom_key,
        "mode": "svgp",
        "temperature": temperature,
        "standard_threshold": float(standard_threshold),
        "best_threshold_f1": float(threshold_f1),
        "best_threshold_f2": float(threshold_f2),
        "best_threshold_se_at_95sp": float(threshold_se),
    }, str(output_dir / "best_meta.json"))

    return metrics


# =========================================================================
#  SHARED INFERENCE / IO HELPERS
# =========================================================================

@torch.no_grad()
def _collect_probs_and_labels_standard(
    model: torch.nn.Module, loader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, list]:
    """Standard BCE model inference — mirrors test_utils._collect_probs_and_labels."""
    probs, labels, ids = [], [], []
    for images, batch_labels, batch_ids in loader:
        images = images.to(device)
        logits = model(images).squeeze(1)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(batch_labels.numpy())
        ids.extend(batch_ids)
    return np.concatenate(probs), np.concatenate(labels), ids


def _build_hierarchical_metrics(
    y_true, y_prob, standard_thr, thr_f1, thr_f2, thr_se, cfg
) -> dict:
    """Build the standard hierarchical metrics dict."""
    from metrics import sensitivity_at_95_specificity
    metrics_std = compute_metrics(y_true, y_prob, standard_thr)
    metrics_f1 = compute_metrics(y_true, y_prob, thr_f1)
    metrics_f2 = compute_metrics(y_true, y_prob, thr_f2)
    metrics_se = compute_metrics(y_true, y_prob, thr_se)
    se_recall = float(metrics_se["recall"])
    se_specificity = float(metrics_se["tn"] / max(1, metrics_se["tn"] + metrics_se["fp"]))
    return {
        "standard_threshold": {"threshold": float(standard_thr), "metrics": metrics_std},
        "f1_optimization": {"threshold": float(thr_f1), "metrics": metrics_f1},
        "f2_optimization": {"threshold": float(thr_f2), "metrics": metrics_f2},
        "clinical_95sp": {
            "threshold": float(thr_se),
            "se_at_95sp": se_recall,
            "specificity": se_specificity,
            "metrics": metrics_se,
        },
    }


def _save_predictions_with_uncertainty(
    output_dir: Path,
    filename: str,
    eye_ids,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thr_std: float,
    thr_f1: float,
    thr_f2: float,
    thr_se: float,
    unc: dict,
) -> None:
    """Save predictions CSV with uncertainty columns."""
    import pandas as pd
    data = {
        "eye_id": eye_ids,
        "y_true": y_true.astype(int),
        "y_prob": y_prob,
        "y_pred_standard": (y_prob >= thr_std).astype(int),
        "y_pred_f1": (y_prob >= thr_f1).astype(int),
        "y_pred_f2": (y_prob >= thr_f2).astype(int),
        "y_pred_se_at_95sp": (y_prob >= thr_se).astype(int),
        "y_pred": (y_prob >= thr_f1).astype(int),
    }
    # Add uncertainty columns
    for key in ("predictive_entropy", "aleatoric_uncertainty",
                "epistemic_uncertainty", "variance",
                "latent_mean", "latent_variance"):
        if key in unc:
            data[key] = unc[key]
    pd.DataFrame(data).to_csv(output_dir / filename, index=False)
