"""Core neural components for the B-RF-LCF experiment."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from statsmodels.stats.multitest import multipletests


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FeatureTokenConformer(nn.Module):
    """CNN-Transformer model that retains one token per selected feature."""

    def __init__(
        self,
        selected_features: Iterable[int],
        total_features: int = 19,
        embed_dim: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        selected = torch.as_tensor(list(selected_features), dtype=torch.long)
        if selected.numel() == 0:
            raise ValueError("selected_features must contain at least one index")
        if embed_dim % nhead:
            raise ValueError("embed_dim must be divisible by nhead")

        self.register_buffer("selected_features", selected)
        self.value_projection = nn.Linear(1, embed_dim)
        self.feature_embedding = nn.Embedding(total_features, embed_dim)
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
        local = self.local_conv(tokens.transpose(1, 2)).transpose(1, 2)
        tokens = self.local_norm(tokens + local)
        cls_token = self.cls_token.expand(tokens.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls_token, tokens], dim=1))
        return self.classifier(encoded[:, 0]).squeeze(-1)


class BinaryFocalLoss(nn.Module):
    """Binary focal loss with distinct positive and negative class weights."""

    def __init__(self, positive_alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        if not 0.0 <= positive_alpha <= 1.0:
            raise ValueError("positive_alpha must be between 0 and 1")
        self.positive_alpha = positive_alpha
        self.gamma = gamma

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


def positive_alpha_from_labels(y: np.ndarray) -> float:
    """Set positive alpha to the negative-class prevalence."""

    y = np.asarray(y).astype(int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("y must contain both binary classes")
    return float(np.mean(y == 0))


def select_fusion_weight(
    y: np.ndarray,
    neural_probability: np.ndarray,
    tree_probability: np.ndarray,
    grid_size: int = 21,
) -> tuple[float, float]:
    """Select a neural/tree blend from calibration predictions."""

    weights = np.linspace(0.0, 1.0, grid_size)
    scores = [
        average_precision_score(
            y, weight * neural_probability + (1.0 - weight) * tree_probability
        )
        for weight in weights
    ]
    best_index = int(np.argmax(scores))
    return float(weights[best_index]), float(scores[best_index])


def make_spatial_blocks(
    x: np.ndarray,
    y: np.ndarray,
    block_size: float = 100_000.0,
) -> np.ndarray:
    """Create deterministic square spatial blocks.

    Use projected coordinates and matching units. For NZMG coordinates,
    block_size=100_000 corresponds to 100 km.
    """

    if block_size <= 0:
        raise ValueError("block_size must be positive")
    block_x = np.floor(np.asarray(x) / block_size).astype(np.int64)
    block_y = np.floor(np.asarray(y) / block_size).astype(np.int64)
    pairs = pd.Series(list(zip(block_x, block_y)))
    return pd.factorize(pairs, sort=True)[0]


def spatial_outer_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
):
    """Return stratified grouped folds with no spatial block overlap."""

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    return splitter.split(X, y, groups)


def select_tss_threshold(y_calibration: np.ndarray, p_calibration: np.ndarray) -> float:
    """Select a threshold using calibration data only."""

    fpr, tpr, thresholds = roc_curve(y_calibration, p_calibration)
    finite = np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((tpr - fpr)[finite])])


@dataclass(frozen=True)
class EvaluationMetrics:
    roc_auc: float
    pr_auc: float
    tss: float
    f1: float
    threshold: float


def evaluate_at_frozen_threshold(
    y_test: np.ndarray,
    p_test: np.ndarray,
    threshold: float,
) -> EvaluationMetrics:
    """Evaluate an untouched test fold using a preselected threshold."""

    y_test = np.asarray(y_test).astype(int)
    p_test = np.asarray(p_test)
    y_pred = (p_test >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return EvaluationMetrics(
        roc_auc=float(roc_auc_score(y_test, p_test)),
        pr_auc=float(average_precision_score(y_test, p_test)),
        tss=float(sensitivity + specificity - 1),
        f1=float(f1_score(y_test, y_pred, zero_division=0)),
        threshold=float(threshold),
    )


def paired_model_comparison(
    results: pd.DataFrame,
    proposed_model: str,
    metric: str = "TSS",
) -> tuple[dict[str, float], pd.DataFrame]:
    """Friedman omnibus test plus Holm-adjusted paired Wilcoxon tests."""

    required = {"Species", "Model", metric}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    wide = results.pivot_table(index="Species", columns="Model", values=metric)
    wide = wide.dropna(axis=0, how="any")
    if proposed_model not in wide:
        raise ValueError(f"Unknown proposed model: {proposed_model}")

    friedman_stat, friedman_p = friedmanchisquare(
        *(wide[column].to_numpy() for column in wide.columns)
    )
    rows = []
    for baseline in wide.columns:
        if baseline == proposed_model:
            continue
        statistic, p_value = wilcoxon(
            wide[proposed_model],
            wide[baseline],
            alternative="greater",
            zero_method="pratt",
        )
        rows.append(
            {
                "Proposed": proposed_model,
                "Baseline": baseline,
                "N_Species": len(wide),
                "Mean_Difference": float(
                    (wide[proposed_model] - wide[baseline]).mean()
                ),
                "Wilcoxon_Statistic": float(statistic),
                "P_Unadjusted": float(p_value),
            }
        )

    comparisons = pd.DataFrame(rows)
    if not comparisons.empty:
        comparisons["P_Holm"] = multipletests(
            comparisons["P_Unadjusted"], method="holm"
        )[1]
        comparisons["Reject_0.05"] = comparisons["P_Holm"] < 0.05
    omnibus = {
        "N_Species": int(len(wide)),
        "Friedman_Statistic": float(friedman_stat),
        "Friedman_P": float(friedman_p),
    }
    return omnibus, comparisons
