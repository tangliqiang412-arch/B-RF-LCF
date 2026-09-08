"""Shared species-distribution experiment pipeline for B-RF-LCF.

Optional raw-data layout:

    project-root/
        data/Records/train_po/NZtrain_po.csv
        data/Records/train_bg/NZtrain_bg.csv
        bio/bio1.tif ... bio/bio19.tif

Experiment protocol:
1. True 1 km thinning in projected NZMG coordinates.
2. Outer spatial-block cross-validation for unbiased final evaluation.
3. Inner spatial-block cross-validation for Optuna tuning.
4. Training-only out-of-fold threshold calibration.
5. Fold-local scaling and feature selection.
6. Feature-token Transformer (sequence length = selected features, not one).
7. Correct class-sensitive binary focal loss.
8. Fold-level outputs and paired repeated-measures statistics.

Example:
    python scripts/run_experiment.py --base-dir .

Fast smoke test:
    python scripts/run_experiment.py --quick --species-limit 2 --models TL RF
"""

from __future__ import annotations

import argparse
import json
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import rasterio as rio
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyproj import Transformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from torch.utils.data import DataLoader, TensorDataset

try:
    import optuna
except ImportError as exc:
    raise ImportError("Install Optuna: pip install optuna") from exc

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    import elapid as ela
except ImportError:
    ela = None


BIO_COLS = [f"bio{i}.tif" for i in range(1, 20)]
DEFAULT_MODELS = ["TL", "RF", "XGB", "BRT", "LASSO", "MAXENT"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path.cwd(),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional pre-extracted environmental_samples.parquet.",
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument(
        "--outer-protocol",
        choices=["spatial", "random"],
        default="spatial",
        help=(
            "Use spatial grouped outer folds for confirmatory evaluation or "
            "random stratified outer folds for exploratory screening."
        ),
    )
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--block-size-km", type=float, default=100.0)
    parser.add_argument("--thin-size-km", type=float, default=1.0)
    parser.add_argument("--background-ratio", type=int, default=10)
    parser.add_argument("--background-repeats", type=int, default=3)
    parser.add_argument("--optuna-trials", type=int, default=30)
    parser.add_argument("--baseline-optuna-trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument(
        "--tuning-epochs",
        type=int,
        default=30,
        help=(
            "Training epochs used only inside Optuna. The selected configuration "
            "is still refitted with --epochs before outer-fold evaluation."
        ),
    )
    parser.add_argument("--species-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-stratified-inner-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use training-only stratified inner folds when sparse presence blocks "
            "make spatial inner folds impossible. Outer evaluation remains spatial."
        ),
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_settings(args: argparse.Namespace) -> argparse.Namespace:
    args.models = [name.upper() for name in args.models]
    invalid = sorted(set(args.models).difference(DEFAULT_MODELS))
    if invalid:
        raise ValueError(f"Unknown models: {invalid}")
    if XGBClassifier is None and "XGB" in args.models:
        warnings.warn("xgboost is unavailable; XGB will be skipped.")
        args.models.remove("XGB")
    if ela is None and "MAXENT" in args.models:
        warnings.warn("elapid is unavailable; MAXENT will be skipped.")
        args.models.remove("MAXENT")
    if args.quick:
        args.outer_folds = min(args.outer_folds, 3)
        args.inner_folds = min(args.inner_folds, 2)
        args.background_repeats = 1
        args.optuna_trials = min(args.optuna_trials, 2)
        args.baseline_optuna_trials = min(args.baseline_optuna_trials, 1)
        args.epochs = min(args.epochs, 3)
        args.tuning_epochs = min(args.tuning_epochs, 2)
        args.species_limit = args.species_limit or 2
    args.output_dir = args.output_dir or args.base_dir / "output_experiment"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


def load_and_extract_data(base_dir: Path, cache_path: Path) -> pd.DataFrame:
    if cache_path.exists():
        print(f"Loading cached environmental table: {cache_path}")
        return pd.read_parquet(cache_path)

    po_path = base_dir / "data/Records/train_po/NZtrain_po.csv"
    bg_path = base_dir / "data/Records/train_bg/NZtrain_bg.csv"
    bio_dir = base_dir / "bio"
    if not po_path.exists() or not bg_path.exists():
        raise FileNotFoundError("Presence/background CSV files were not found.")

    po = pd.read_csv(po_path).iloc[:, 1:4].copy()
    bg = pd.read_csv(bg_path).iloc[:, 1:4].copy()
    po.columns = ["species_name", "x", "y"]
    bg.columns = ["species_name", "x", "y"]
    po["label"] = 1
    bg["label"] = 0
    data = pd.concat([po, bg], ignore_index=True)
    data["species_name"] = data["species_name"].astype(str)
    for column in ["x", "y"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["x", "y"])

    transformer = Transformer.from_crs("EPSG:27200", "EPSG:4326", always_xy=True)
    data["Longitude"], data["Latitude"] = transformer.transform(
        data["x"].to_numpy(), data["y"].to_numpy()
    )

    coords = list(zip(data["Longitude"], data["Latitude"]))
    for i, column in enumerate(BIO_COLS, start=1):
        raster_path = bio_dir / f"bio{i}.tif"
        if not raster_path.exists():
            raise FileNotFoundError(raster_path)
        print(f"Extracting {column}")
        with rio.open(raster_path) as src:
            values = np.asarray([value[0] for value in src.sample(coords)], dtype=np.float32)
            if src.nodata is not None:
                values[np.isclose(values, src.nodata)] = np.nan
            values[~np.isfinite(values)] = np.nan
            data[column] = values

    data = data.dropna(subset=BIO_COLS).reset_index(drop=True)
    try:
        data.to_parquet(cache_path, index=False)
    except Exception as exc:
        warnings.warn(f"Could not write parquet cache: {exc}")
    return data


def spatial_thin(
    data: pd.DataFrame,
    cell_size_m: float,
    seed: int,
    strata: Iterable[str],
) -> pd.DataFrame:
    """Keep at most one record per projected grid cell within each stratum."""

    result = data.copy()
    result["_gx"] = np.floor(result["x"] / cell_size_m).astype(np.int64)
    result["_gy"] = np.floor(result["y"] / cell_size_m).astype(np.int64)
    result = result.sample(frac=1.0, random_state=seed)
    result = result.drop_duplicates(subset=[*strata, "_gx", "_gy"])
    return result.drop(columns=["_gx", "_gy"]).reset_index(drop=True)


def make_spatial_groups(data: pd.DataFrame, block_size_m: float) -> np.ndarray:
    gx = np.floor(data["x"].to_numpy() / block_size_m).astype(np.int64)
    gy = np.floor(data["y"].to_numpy() / block_size_m).astype(np.int64)
    return pd.factorize(pd.Series(list(zip(gx, gy))), sort=True)[0]


def valid_grouped_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    requested_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create grouped splits and reject folds missing either class."""

    max_splits = min(requested_splits, len(np.unique(groups)))
    for n_splits in range(max_splits, 1, -1):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        try:
            splits = list(splitter.split(X, y, groups))
        except ValueError:
            continue
        if all(len(np.unique(y[train])) == 2 and len(np.unique(y[test])) == 2
               for train, test in splits):
            return splits
    raise ValueError("Unable to create grouped folds containing both classes.")


def valid_inner_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    requested_splits: int,
    seed: int,
    allow_stratified_fallback: bool,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create training-only inner folds, with an explicit sparse-data fallback."""

    try:
        return valid_grouped_splits(X, y, groups, requested_splits, seed)
    except ValueError:
        if not allow_stratified_fallback:
            raise
        minority_count = int(np.bincount(y.astype(int), minlength=2).min())
        n_splits = min(requested_splits, minority_count)
        if n_splits < 2:
            raise ValueError("Insufficient minority samples for inner cross-validation.")
        warnings.warn(
            "Spatial inner folds are infeasible for this outer-training partition; "
            "using training-only stratified inner folds. Outer evaluation remains spatial."
        )
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(X, y))


class BinaryFocalLoss(nn.Module):
    def __init__(self, positive_alpha: float, gamma: float) -> None:
        super().__init__()
        self.positive_alpha = float(positive_alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probabilities = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probabilities, 1 - probabilities)
        alpha_t = torch.where(
            targets == 1,
            torch.full_like(targets, self.positive_alpha),
            torch.full_like(targets, 1 - self.positive_alpha),
        )
        return (alpha_t * (1 - pt).pow(self.gamma) * bce).mean()


class FeatureTokenConformer(nn.Module):
    """One token per selected covariate, followed by CNN and self-attention."""

    def __init__(
        self,
        selected_features: Iterable[int],
        embed_dim: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        total_features: int = len(BIO_COLS),
    ) -> None:
        super().__init__()
        selected = torch.as_tensor(list(selected_features), dtype=torch.long)
        if selected.numel() == 0:
            raise ValueError("No selected features")
        self.register_buffer("selected_features", selected)
        self.value_projection = nn.Linear(1, embed_dim)
        self.feature_embedding = nn.Embedding(int(total_features), embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.local_conv = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.local_norm = nn.LayerNorm(embed_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1),
        )
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.index_select(1, self.selected_features)
        tokens = self.value_projection(x.unsqueeze(-1))
        tokens = tokens + self.feature_embedding(self.selected_features).unsqueeze(0)
        local_tokens = self.local_conv(tokens.transpose(1, 2)).transpose(1, 2)
        tokens = self.local_norm(tokens + local_tokens)
        cls_token = self.cls_token.expand(tokens.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls_token, tokens], dim=1))
        return self.classifier(encoded[:, 0]).squeeze(-1)


def select_features(X_train_scaled: np.ndarray, y_train: np.ndarray, seed: int) -> np.ndarray:
    minority_count = int(np.bincount(y_train.astype(int), minlength=2).min())
    if minority_count < 2:
        return np.arange(X_train_scaled.shape[1])
    selector = LogisticRegressionCV(
        Cs=10,
        cv=min(3, minority_count),
        penalty="l1",
        solver="liblinear",
        class_weight="balanced",
        scoring="average_precision",
        max_iter=3000,
        random_state=seed,
    )
    selector.fit(X_train_scaled, y_train)
    selected = np.flatnonzero(selector.coef_.ravel() != 0)
    return selected if len(selected) else np.arange(X_train_scaled.shape[1])


def fit_tl(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    device: torch.device,
    seed: int,
):
    seed_everything(seed)
    preprocessing_started = time.perf_counter()
    scaler = StandardScaler().fit(X_train)
    X_scaled = scaler.transform(X_train).astype(np.float32)
    selected = select_features(X_scaled, y_train, seed)
    preprocessing_seconds = time.perf_counter() - preprocessing_started
    neural_started = time.perf_counter()
    model = FeatureTokenConformer(
        selected_features=selected,
        embed_dim=int(params["embed_dim"]),
        nhead=int(params["nhead"]),
        num_layers=int(params["num_layers"]),
        dropout=float(params["dropout"]),
        total_features=X_train.shape[1],
    ).to(device)
    positive_alpha = float(np.mean(y_train == 0))
    criterion = BinaryFocalLoss(positive_alpha, float(params["gamma"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(params["epochs"]))
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_scaled), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=int(params["batch_size"]),
        shuffle=True,
        generator=generator,
    )
    model.train()
    for _ in range(int(params["epochs"])):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x.to(device)), batch_y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()
    l_conformer_seconds = time.perf_counter() - neural_started
    rf_started = time.perf_counter()
    tree_model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    tree_model.fit(X_scaled, y_train)
    rf_seconds = time.perf_counter() - rf_started
    return {
        "model": model,
        "tree_model": tree_model,
        "scaler": scaler,
        "device": device,
        "selected": selected,
        "fusion_weight": float(params.get("fusion_weight", 0.5)),
        "runtime_seconds": {
            "preprocessing": float(preprocessing_seconds),
            "l_conformer": float(l_conformer_seconds),
            "rf": float(rf_seconds),
        },
    }


def predict_tl_components(
    fitted: dict[str, Any], X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    X_scaled = fitted["scaler"].transform(X).astype(np.float32)
    fitted["model"].eval()
    with torch.no_grad():
        logits = fitted["model"](torch.from_numpy(X_scaled).to(fitted["device"]))
    neural_probability = torch.sigmoid(logits).cpu().numpy()
    tree_probability = fitted["tree_model"].predict_proba(X_scaled)[:, 1]
    return neural_probability, tree_probability


def predict_tl(fitted: dict[str, Any], X: np.ndarray) -> np.ndarray:
    neural_probability, tree_probability = predict_tl_components(fitted, X)
    weight = fitted["fusion_weight"]
    return weight * neural_probability + (1 - weight) * tree_probability


def select_fusion_weight(
    y: np.ndarray,
    neural_probability: np.ndarray,
    tree_probability: np.ndarray,
    grid_size: int = 21,
) -> tuple[float, float]:
    """Select the neural/tree blend using inner-CV predictions only."""

    weights = np.linspace(0.0, 1.0, grid_size)
    scores = [
        average_precision_score(
            y, weight * neural_probability + (1.0 - weight) * tree_probability
        )
        for weight in weights
    ]
    best_index = int(np.argmax(scores))
    return float(weights[best_index]), float(scores[best_index])


class MaxentAdapter:
    def __init__(self) -> None:
        self.model = ela.MaxentModel()

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.asarray(self.model.predict(X)).reshape(-1)
        return np.column_stack([1 - p, p])


def make_baseline(
    model_name: str,
    y_train: np.ndarray,
    seed: int,
    params: dict[str, Any] | None = None,
):
    params = params or {}
    if model_name == "RF":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 500)),
            max_depth=params.get("max_depth"),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            max_features=params.get("max_features", "sqrt"),
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "XGB":
        ratio = float(np.sum(y_train == 0) / np.sum(y_train == 1))
        return XGBClassifier(
            n_estimators=int(params.get("n_estimators", 500)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            max_depth=int(params.get("max_depth", 5)),
            min_child_weight=float(params.get("min_child_weight", 1.0)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            scale_pos_weight=ratio,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "BRT":
        return GradientBoostingClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            max_depth=int(params.get("max_depth", 3)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            subsample=float(params.get("subsample", 1.0)),
            random_state=seed,
        )
    if model_name == "LASSO":
        minority_count = int(np.bincount(y_train.astype(int), minlength=2).min())
        if minority_count < 2:
            return LogisticRegression(
                C=1.0,
                penalty="l1",
                solver="liblinear",
                class_weight="balanced",
                max_iter=3000,
                random_state=seed,
            )
        return LogisticRegressionCV(
            Cs=10,
            cv=min(3, minority_count),
            penalty="l1",
            solver="liblinear",
            class_weight="balanced",
            scoring="average_precision",
            max_iter=3000,
            random_state=seed,
        )
    if model_name == "MAXENT":
        return MaxentAdapter()
    raise ValueError(model_name)


def fit_baseline(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    params: dict[str, Any] | None = None,
):
    scaler = StandardScaler().fit(X_train)
    X_scaled = scaler.transform(X_train)
    model = make_baseline(model_name, y_train, seed, params)
    if model_name == "BRT":
        counts = np.bincount(y_train.astype(int), minlength=2)
        weights = np.where(
            y_train == 1,
            len(y_train) / (2 * counts[1]),
            len(y_train) / (2 * counts[0]),
        )
        model.fit(X_scaled, y_train, sample_weight=weights)
    else:
        model.fit(X_scaled, y_train)
    return {"model": model, "scaler": scaler}


def predict_baseline(fitted: dict[str, Any], X: np.ndarray) -> np.ndarray:
    X_scaled = fitted["scaler"].transform(X)
    return np.asarray(fitted["model"].predict_proba(X_scaled))[:, 1]


def suggest_tl_params(trial: optuna.Trial, epochs: int) -> dict[str, Any]:
    embed_dim = trial.suggest_categorical("embed_dim", [32, 64])
    valid_heads = [head for head in [2, 4] if embed_dim % head == 0]
    return {
        "embed_dim": embed_dim,
        "nhead": trial.suggest_categorical("nhead", valid_heads),
        "num_layers": trial.suggest_int("num_layers", 1, 2),
        "dropout": trial.suggest_float("dropout", 0.2, 0.5),
        "gamma": trial.suggest_float("gamma", 1.0, 4.0),
        "lr": trial.suggest_float("lr", 1e-4, 2e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "epochs": epochs,
    }


def tune_tl_params(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    inner_folds: int,
    trials: int,
    tuning_epochs: int,
    final_epochs: int,
    device: torch.device,
    seed: int,
    allow_stratified_fallback: bool,
) -> dict[str, Any]:
    splits = valid_inner_splits(
        X, y, groups, inner_folds, seed, allow_stratified_fallback
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_tl_params(trial, tuning_epochs)
        labels = []
        neural_probabilities = []
        tree_probabilities = []
        for fold, (train_idx, val_idx) in enumerate(splits):
            fitted = fit_tl(
                X[train_idx], y[train_idx], params, device, seed + fold
            )
            neural, tree = predict_tl_components(fitted, X[val_idx])
            labels.append(y[val_idx])
            neural_probabilities.append(neural)
            tree_probabilities.append(tree)
        weight, score = select_fusion_weight(
            np.concatenate(labels),
            np.concatenate(neural_probabilities),
            np.concatenate(tree_probabilities),
        )
        trial.set_user_attr("fusion_weight", weight)
        return score

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    best = dict(study.best_params)
    best["fusion_weight"] = float(study.best_trial.user_attrs["fusion_weight"])
    best["epochs"] = final_epochs
    return best


def suggest_baseline_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    if model_name == "RF":
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [300, 500, 800]),
            "max_depth": trial.suggest_categorical("max_depth", [None, 5, 10, 20]),
            "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [1, 2, 4]),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.8]),
        }
    if model_name == "XGB":
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [300, 500, 800]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 10, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
    if model_name == "BRT":
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [200, 300, 500]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 1, 5),
            "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [1, 2, 4]),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    raise ValueError(f"No Optuna search space for {model_name}")


def tune_baseline_params(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    inner_folds: int,
    trials: int,
    seed: int,
    allow_stratified_fallback: bool,
) -> dict[str, Any]:
    splits = valid_inner_splits(
        X, y, groups, inner_folds, seed, allow_stratified_fallback
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_baseline_params(trial, model_name)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(splits):
            fitted = fit_baseline(
                model_name, X[train_idx], y[train_idx], seed + fold, params
            )
            probabilities = predict_baseline(fitted, X[val_idx])
            scores.append(average_precision_score(y[val_idx], probabilities))
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return dict(study.best_params)


def training_oof_probabilities(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    inner_folds: int,
    params: dict[str, Any] | None,
    device: torch.device,
    seed: int,
    allow_stratified_fallback: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate training-only OOF probabilities for threshold calibration."""

    splits = valid_inner_splits(
        X, y, groups, inner_folds, seed, allow_stratified_fallback
    )
    probabilities = np.full(len(y), np.nan, dtype=float)
    for fold, (train_idx, val_idx) in enumerate(splits):
        fold_seed = seed + fold
        if model_name == "TL":
            fitted = fit_tl(X[train_idx], y[train_idx], params, device, fold_seed)
            probabilities[val_idx] = predict_tl(fitted, X[val_idx])
        else:
            fitted = fit_baseline(
                model_name, X[train_idx], y[train_idx], fold_seed, params
            )
            probabilities[val_idx] = predict_baseline(fitted, X[val_idx])
    valid = np.isfinite(probabilities)
    return y[valid], probabilities[valid]


def select_threshold(y_calibration: np.ndarray, p_calibration: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_calibration, p_calibration)
    finite = np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((tpr - fpr)[finite])])


@dataclass
class FoldMetrics:
    Species: str
    Background_Repeat: int
    Outer_Fold: int
    Model: str
    N_Train: int
    N_Test: int
    N_Presence_Train: int
    N_Presence_Test: int
    Threshold: float
    ROC_AUC: float
    COR: float
    Accuracy: float
    PR_AUC: float
    Brier_Score: float
    Log_Loss: float
    TSS: float
    F1: float
    Sensitivity: float
    Specificity: float
    Runtime_Seconds: float
    Parameters_JSON: str


def evaluate_test_fold(
    species: str,
    repeat: int,
    outer_fold: int,
    model_name: str,
    y_train: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    threshold: float,
    runtime: float,
    params: dict[str, Any] | None,
) -> FoldMetrics:
    predictions = (p_test >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    correlation = float(np.corrcoef(y_test, p_test)[0, 1])
    if not np.isfinite(correlation):
        correlation = 0.0
    return FoldMetrics(
        Species=species,
        Background_Repeat=repeat,
        Outer_Fold=outer_fold,
        Model=model_name,
        N_Train=len(y_train),
        N_Test=len(y_test),
        N_Presence_Train=int(np.sum(y_train == 1)),
        N_Presence_Test=int(np.sum(y_test == 1)),
        Threshold=threshold,
        ROC_AUC=float(roc_auc_score(y_test, p_test)),
        COR=correlation,
        Accuracy=float(np.mean(predictions == y_test)),
        PR_AUC=float(average_precision_score(y_test, p_test)),
        Brier_Score=float(brier_score_loss(y_test, p_test)),
        Log_Loss=float(log_loss(y_test, np.clip(p_test, 1e-7, 1 - 1e-7))),
        TSS=float(sensitivity + specificity - 1),
        F1=float(f1_score(y_test, predictions, zero_division=0)),
        Sensitivity=float(sensitivity),
        Specificity=float(specificity),
        Runtime_Seconds=float(runtime),
        Parameters_JSON=json.dumps(params or {}, sort_keys=True),
    )


def prepare_species_dataset(
    master: pd.DataFrame,
    species: str,
    background_ratio: int,
    thin_size_m: float,
    repeat_seed: int,
) -> pd.DataFrame:
    presence = master[
        (master["species_name"] == species) & (master["label"] == 1)
    ].copy()
    background = master[master["label"] == 0].copy()
    presence = spatial_thin(presence, thin_size_m, repeat_seed, strata=["label"])
    background = spatial_thin(background, thin_size_m, repeat_seed, strata=["label"])

    presence_cells = set(zip(
        np.floor(presence["x"] / thin_size_m).astype(np.int64),
        np.floor(presence["y"] / thin_size_m).astype(np.int64),
    ))
    bg_cells = list(zip(
        np.floor(background["x"] / thin_size_m).astype(np.int64),
        np.floor(background["y"] / thin_size_m).astype(np.int64),
    ))
    background = background[
        [cell not in presence_cells for cell in bg_cells]
    ]
    n_background = min(len(background), len(presence) * background_ratio)
    background = background.sample(n=n_background, random_state=repeat_seed)
    return pd.concat([presence, background], ignore_index=True).sample(
        frac=1.0, random_state=repeat_seed
    ).reset_index(drop=True)


def append_record(path: Path, record: dict[str, Any]) -> None:
    frame = pd.DataFrame([record])
    frame.to_csv(
        path,
        mode="a" if path.exists() else "w",
        header=not path.exists(),
        index=False,
        encoding="utf-8-sig",
    )


def run_experiment(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    cache_path = args.cache_path or args.output_dir / "environmental_samples.parquet"
    master = load_and_extract_data(args.base_dir, cache_path)
    species = sorted(master.loc[master["label"] == 1, "species_name"].astype(str).unique())
    if args.species_limit:
        species = species[: args.species_limit]

    fold_csv = args.output_dir / "outer_fold_results.csv"
    if fold_csv.exists() and args.overwrite:
        fold_csv.unlink()
    completed = set()
    if fold_csv.exists():
        existing = pd.read_csv(fold_csv, encoding="utf-8-sig")
        completed = set(zip(
            existing["Species"],
            existing["Background_Repeat"],
            existing["Outer_Fold"],
            existing["Model"],
        ))

    for species_index, species_name in enumerate(species, start=1):
        for repeat in range(args.background_repeats):
            repeat_seed = args.seed + repeat * 1000
            current = prepare_species_dataset(
                master,
                species_name,
                args.background_ratio,
                args.thin_size_km * 1000,
                repeat_seed,
            )
            X = current[BIO_COLS].to_numpy(dtype=np.float32)
            y = current["label"].to_numpy(dtype=int)
            groups = make_spatial_groups(current, args.block_size_km * 1000)
            try:
                if args.outer_protocol == "spatial":
                    outer_splits = valid_grouped_splits(
                        X, y, groups, args.outer_folds, repeat_seed
                    )
                else:
                    outer_splits = list(
                        StratifiedKFold(
                            n_splits=args.outer_folds,
                            shuffle=True,
                            random_state=repeat_seed,
                        ).split(X, y)
                    )
            except ValueError as exc:
                warnings.warn(f"{species_name} repeat {repeat}: {exc}")
                continue

            print(
                f"[{species_index}/{len(species)}] {species_name}, repeat={repeat}, "
                f"presence={np.sum(y == 1)}, background={np.sum(y == 0)}, "
                f"outer_protocol={args.outer_protocol}, folds={len(outer_splits)}"
            )
            for outer_fold, (train_idx, test_idx) in enumerate(outer_splits):
                X_train, y_train = X[train_idx], y[train_idx]
                X_test, y_test = X[test_idx], y[test_idx]
                groups_train = groups[train_idx]

                for model_name in args.models:
                    key = (species_name, repeat, outer_fold, model_name)
                    if key in completed:
                        continue
                    start = time.time()
                    try:
                        params = None
                        if model_name == "TL":
                            params = tune_tl_params(
                                X_train,
                                y_train,
                                groups_train,
                                args.inner_folds,
                                args.optuna_trials,
                                args.tuning_epochs,
                                args.epochs,
                                device,
                                repeat_seed + outer_fold * 100,
                                args.allow_stratified_inner_fallback,
                            )
                        elif model_name in {"RF", "XGB", "BRT"}:
                            params = tune_baseline_params(
                                model_name,
                                X_train,
                                y_train,
                                groups_train,
                                args.inner_folds,
                                args.baseline_optuna_trials,
                                repeat_seed + outer_fold * 100,
                                args.allow_stratified_inner_fallback,
                            )

                        y_cal, p_cal = training_oof_probabilities(
                            model_name,
                            X_train,
                            y_train,
                            groups_train,
                            args.inner_folds,
                            params,
                            device,
                            repeat_seed + outer_fold * 100,
                            args.allow_stratified_inner_fallback,
                        )
                        threshold = select_threshold(y_cal, p_cal)

                        if model_name == "TL":
                            fitted = fit_tl(
                                X_train,
                                y_train,
                                params,
                                device,
                                repeat_seed + outer_fold,
                            )
                            p_test = predict_tl(fitted, X_test)
                        else:
                            fitted = fit_baseline(
                                model_name,
                                X_train,
                                y_train,
                                repeat_seed + outer_fold,
                                params,
                            )
                            p_test = predict_baseline(fitted, X_test)

                        metrics = evaluate_test_fold(
                            species_name,
                            repeat,
                            outer_fold,
                            model_name,
                            y_train,
                            y_test,
                            p_test,
                            threshold,
                            time.time() - start,
                            params,
                        )
                        append_record(fold_csv, asdict(metrics))
                        print(
                            f"  fold={outer_fold} model={model_name} "
                            f"PR-AUC={metrics.PR_AUC:.3f} TSS={metrics.TSS:.3f}"
                        )
                    except Exception as exc:
                        warnings.warn(
                            f"Failed: species={species_name}, repeat={repeat}, "
                            f"fold={outer_fold}, model={model_name}: {exc}"
                        )
    return fold_csv


def summarize_results(fold_csv: Path, output_dir: Path) -> None:
    folds = pd.read_csv(fold_csv, encoding="utf-8-sig")
    metric_cols = [
        "ROC_AUC",
        "COR",
        "Accuracy",
        "PR_AUC",
        "TSS",
        "F1",
        "Threshold",
        "Sensitivity",
        "Specificity",
    ]
    species_results = (
        folds.groupby(["Species", "Background_Repeat", "Model"], as_index=False)[metric_cols]
        .mean()
        .groupby(["Species", "Model"], as_index=False)[metric_cols]
        .mean()
    )
    species_results.to_csv(
        output_dir / "species_level_results.csv", index=False, encoding="utf-8-sig"
    )

    summary = species_results.groupby("Model")[metric_cols].agg(["mean", "std"])
    summary.to_csv(output_dir / "model_summary.csv", encoding="utf-8-sig")

    if "TL" in set(species_results["Model"]):
        tl_report = species_results[species_results["Model"] == "TL"].rename(
            columns={
                "ROC_AUC": "AUC_orig",
                "COR": "COR_orig",
                "Accuracy": "Accuracy_orig",
                "F1": "F1_Score",
                "Threshold": "Best_Threshold",
            }
        )
        tl_report[
            [
                "Species",
                "AUC_orig",
                "COR_orig",
                "Accuracy_orig",
                "PR_AUC",
                "TSS",
                "F1_Score",
                "Best_Threshold",
            ]
        ].to_csv(
            output_dir / "L-Conformer_Full_Metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )

    statistics_records = []
    for metric in ["PR_AUC", "TSS", "F1"]:
        wide = species_results.pivot(index="Species", columns="Model", values=metric)
        wide = wide.dropna(axis=0, how="any")
        if wide.shape[1] < 2 or wide.shape[0] < 2:
            continue
        if wide.shape[1] >= 3:
            statistic, p_value = stats.friedmanchisquare(
                *(wide[column].to_numpy() for column in wide.columns)
            )
            statistics_records.append({
                "Metric": metric,
                "Test": "Friedman",
                "Comparison": "All models",
                "N_Species": len(wide),
                "Statistic": statistic,
                "P_Unadjusted": p_value,
                "P_Holm": np.nan,
            })
        if "TL" in wide:
            pair_rows = []
            for baseline in wide.columns:
                if baseline == "TL":
                    continue
                try:
                    statistic, p_value = stats.wilcoxon(
                        wide["TL"],
                        wide[baseline],
                        alternative="greater",
                        zero_method="pratt",
                    )
                except ValueError:
                    statistic, p_value = 0.0, 1.0
                pair_rows.append({
                    "Metric": metric,
                    "Test": "Paired Wilcoxon (TL > baseline)",
                    "Comparison": f"TL vs {baseline}",
                    "N_Species": len(wide),
                    "Statistic": statistic,
                    "P_Unadjusted": p_value,
                    "Mean_Difference": float((wide["TL"] - wide[baseline]).mean()),
                })
            if pair_rows:
                adjusted = multipletests(
                    [row["P_Unadjusted"] for row in pair_rows], method="holm"
                )[1]
                for row, p_holm in zip(pair_rows, adjusted):
                    row["P_Holm"] = p_holm
                    statistics_records.append(row)

    pd.DataFrame(statistics_records).to_csv(
        output_dir / "paired_statistics.csv", index=False, encoding="utf-8-sig"
    )
    print(f"Completed. Results: {output_dir}")


def main() -> None:
    args = resolve_settings(parse_args())
    with open(args.output_dir / "run_configuration.json", "w", encoding="utf-8") as file:
        json.dump(vars(args), file, default=str, ensure_ascii=False, indent=2)
    fold_csv = run_experiment(args)
    if fold_csv.exists():
        summarize_results(fold_csv, args.output_dir)


if __name__ == "__main__":
    main()
