"""Spatial outer-CV component ablation for B-RF-LCF."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from brflcf.experiment import (
    BIO_COLS,
    BinaryFocalLoss,
    evaluate_test_fold,
    load_and_extract_data,
    make_spatial_groups,
    prepare_species_dataset,
    seed_everything,
    select_features,
    select_threshold,
    valid_grouped_splits,
    valid_inner_splits,
)
from brflcf.residual_experiment import fixed_l_conformer_params, probability_metrics


CONFIGURATIONS = {
    "B-RF-LCF": {"lasso": True, "conv": True, "transformer": True, "focal": True, "bounded": False},
    "Bounded RF-LCF": {"lasso": True, "conv": True, "transformer": True, "focal": True, "bounded": True},
    "No LassoCV": {"lasso": False, "conv": True, "transformer": True, "focal": True, "bounded": False},
    "No Conv1D": {"lasso": True, "conv": False, "transformer": True, "focal": True, "bounded": False},
    "No Transformer": {"lasso": True, "conv": True, "transformer": False, "focal": True, "bounded": False},
    "BCE instead of Focal Loss": {"lasso": True, "conv": True, "transformer": True, "focal": False, "bounded": False},
}


class AblationConformer(nn.Module):
    def __init__(
        self,
        selected_features: np.ndarray,
        embed_dim: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        use_conv: bool,
        use_transformer: bool,
    ) -> None:
        super().__init__()
        selected = torch.as_tensor(selected_features, dtype=torch.long)
        self.register_buffer("selected_features", selected)
        self.value_projection = nn.Linear(1, embed_dim)
        self.feature_embedding = nn.Embedding(len(BIO_COLS), embed_dim)
        self.use_conv = use_conv
        self.use_transformer = use_transformer
        if use_conv:
            self.local_conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
            self.local_norm = nn.LayerNorm(embed_dim)
        if use_transformer:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x.index_select(1, self.selected_features)
        tokens = self.value_projection(values.unsqueeze(-1))
        tokens = tokens + self.feature_embedding(self.selected_features).unsqueeze(0)
        if self.use_conv:
            local = self.local_conv(tokens.transpose(1, 2)).transpose(1, 2)
            tokens = self.local_norm(tokens + torch.nn.functional.gelu(local))
        if self.use_transformer:
            cls = self.cls_token.expand(tokens.shape[0], -1, -1)
            representation = self.encoder(torch.cat([cls, tokens], dim=1))[:, 0]
        else:
            representation = tokens.mean(dim=1)
        return self.classifier(representation).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=2)
    parser.add_argument("--block-size-km", type=float, default=100.0)
    parser.add_argument("--thin-size-km", type=float, default=1.0)
    parser.add_argument("--background-ratio", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--blend-max-weight", type=float, default=0.70)
    parser.add_argument("--blend-step", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--species-limit", type=int, default=None)
    parser.add_argument("--allow-stratified-inner-fallback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def blend_score(metrics: dict[str, float]) -> float:
    """Equal-weight objective for the four manuscript performance metrics."""

    return float(
        np.mean([metrics["PR_AUC"], metrics["ROC_AUC"], metrics["TSS"], metrics["F1"]])
    )


def satisfies_rf_guardrail(
    candidate: dict[str, float],
    rf_reference: dict[str, float],
    auc_margin: float = 0.002,
    threshold_margin: float = 0.01,
) -> bool:
    """Keep the learned fusion from degrading the RF anchor on OOF data."""

    return (
        candidate["PR_AUC"] >= rf_reference["PR_AUC"] - auc_margin
        and candidate["ROC_AUC"] >= rf_reference["ROC_AUC"] - auc_margin
        and candidate["TSS"] >= rf_reference["TSS"] - threshold_margin
        and candidate["F1"] >= rf_reference["F1"] - threshold_margin
    )


def select_learned_blend(
    y: np.ndarray,
    rf_probability: np.ndarray,
    neural_probability: np.ndarray,
    max_weight: float,
    step: float,
) -> dict[str, Any]:
    """Select the RF/L-Conformer blend using training-only OOF predictions."""

    if step <= 0:
        raise ValueError("--blend-step must be positive.")
    max_weight = float(np.clip(max_weight, 0.0, 1.0))
    weights = np.arange(0.0, max_weight + step / 2.0, step)
    weights = np.unique(np.clip(np.append(weights, 0.5), 0.0, max_weight))

    rf_metrics = probability_metrics(y, rf_probability)
    best = {
        "weight": 0.0,
        "metrics": rf_metrics,
        "score": blend_score(rf_metrics),
        "fallback_to_rf": True,
    }
    for weight in weights:
        probability = (1.0 - weight) * rf_probability + weight * neural_probability
        metrics = probability_metrics(y, probability)
        score = blend_score(metrics)
        if satisfies_rf_guardrail(metrics, rf_metrics) and score > best["score"] + 1e-12:
            best = {
                "weight": float(weight),
                "metrics": metrics,
                "score": score,
                "fallback_to_rf": bool(weight == 0.0),
            }
    return best


def fit_variant(
    X: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any],
    config: dict[str, bool],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    seed_everything(seed)
    scaler = StandardScaler().fit(X)
    scaled = scaler.transform(X).astype(np.float32)
    selected = select_features(scaled, y, seed) if config["lasso"] else np.arange(X.shape[1])
    model = AblationConformer(
        selected,
        int(params["embed_dim"]),
        int(params["nhead"]),
        int(params["num_layers"]),
        float(params["dropout"]),
        config["conv"],
        config["transformer"],
    ).to(device)
    if config["focal"]:
        criterion: nn.Module = BinaryFocalLoss(float(np.mean(y == 0)), float(params["gamma"]))
    else:
        positive_weight = torch.tensor([np.sum(y == 0) / max(np.sum(y == 1), 1)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"])
    )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(scaled), torch.from_numpy(y.astype(np.float32))),
        batch_size=int(params["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model.train()
    for _ in range(int(params["epochs"])):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x.to(device)), batch_y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    rf = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    ).fit(scaled, y)
    return {"model": model, "rf": rf, "scaler": scaler, "device": device, "selected": selected}


def predict_components(fitted: dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scaled = fitted["scaler"].transform(X).astype(np.float32)
    fitted["model"].eval()
    with torch.no_grad():
        neural = torch.sigmoid(
            fitted["model"](torch.from_numpy(scaled).to(fitted["device"]))
        ).cpu().numpy()
    return neural, fitted["rf"].predict_proba(scaled)[:, 1]


def inner_predictions(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    params: dict[str, Any],
    config: dict[str, bool],
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    splits = valid_inner_splits(
        X,
        y,
        groups,
        args.inner_folds,
        seed,
        args.allow_stratified_inner_fallback,
    )
    neural = np.full(len(y), np.nan)
    rf = np.full(len(y), np.nan)
    for fold, (train, validation) in enumerate(splits):
        fitted = fit_variant(X[train], y[train], params, config, device, seed + fold)
        neural[validation], rf[validation] = predict_components(fitted, X[validation])
    valid = np.isfinite(neural) & np.isfinite(rf)
    return y[valid], neural[valid], rf[valid]


def summarize(path: Path, output_dir: Path) -> None:
    folds = pd.read_csv(path, encoding="utf-8-sig")
    metrics = ["PR_AUC", "ROC_AUC", "TSS", "F1"]
    species = folds.groupby(["Species", "Model"], as_index=False)[metrics].mean()
    species.to_csv(output_dir / "component_ablation_species_results.csv", index=False)
    summary = species.groupby("Model")[metrics].agg(["mean", "std"])
    summary.to_csv(output_dir / "component_ablation_summary.csv")
    rows = []
    for name, config in CONFIGURATIONS.items():
        selected = species[species["Model"] == name]
        row = {
            "Configuration": name,
            "LassoCV": config["lasso"],
            "Conv1D": config["conv"],
            "Transformer": config["transformer"],
            "Focal_Loss": config["focal"],
            "Balanced_Fusion": not config["bounded"],
            "Bounded_Fusion": config["bounded"],
        }
        for metric in metrics:
            row[metric] = selected[metric].mean()
            row[f"{metric}_SD"] = selected[metric].std(ddof=1)
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "component_ablation_manuscript_table.csv", index=False)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "component_ablation_outer_fold_results.csv"
    if args.overwrite and result_path.exists():
        result_path.unlink()
    completed = set()
    if result_path.exists():
        existing = pd.read_csv(result_path, encoding="utf-8-sig")
        completed = set(zip(existing["Species"], existing["Outer_Fold"], existing["Model"]))
    master = load_and_extract_data(args.base_dir, args.cache_path)
    species_names = sorted(master.loc[master["label"] == 1, "species_name"].astype(str).unique())
    if args.species_limit:
        species_names = species_names[: args.species_limit]
    params = fixed_l_conformer_params(args.epochs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for species_index, species in enumerate(species_names):
        data = prepare_species_dataset(
            master, species, args.background_ratio, args.thin_size_km * 1000.0, args.seed
        )
        X = data[BIO_COLS].to_numpy(dtype=np.float32)
        y = data["label"].to_numpy(dtype=int)
        groups = make_spatial_groups(data, args.block_size_km * 1000.0)
        splits = valid_grouped_splits(X, y, groups, args.outer_folds, args.seed)
        for fold, (train, test) in enumerate(splits):
            for name, config in CONFIGURATIONS.items():
                if (species, fold, name) in completed:
                    continue
                run_seed = args.seed + species_index * 1000 + fold * 20
                start = time.perf_counter()
                y_oof, neural_oof, rf_oof = inner_predictions(
                    X[train], y[train], groups[train], params, config, args, device, run_seed
                )
                blend_details: dict[str, Any]
                if config["bounded"]:
                    blend_details = select_learned_blend(
                        y_oof,
                        rf_oof,
                        neural_oof,
                        args.blend_max_weight,
                        args.blend_step,
                    )
                    weight = float(blend_details["weight"])
                else:
                    weight = 0.5
                    equal_metrics = probability_metrics(
                        y_oof, 0.5 * rf_oof + 0.5 * neural_oof
                    )
                    blend_details = {
                        "score": blend_score(equal_metrics),
                        "fallback_to_rf": False,
                        "metrics": equal_metrics,
                    }
                oof_probability = (1.0 - weight) * rf_oof + weight * neural_oof
                threshold = select_threshold(y_oof, oof_probability)
                fitted = fit_variant(X[train], y[train], params, config, device, run_seed)
                neural_test, rf_test = predict_components(fitted, X[test])
                probability = (1.0 - weight) * rf_test + weight * neural_test
                record = asdict(
                    evaluate_test_fold(
                        species,
                        0,
                        fold,
                        name,
                        y[train],
                        y[test],
                        probability,
                        threshold,
                        time.perf_counter() - start,
                        {
                            **params,
                            **config,
                            "blend_weight": weight,
                            "blend_selection_score": float(blend_details["score"]),
                            "blend_fallback_to_rf": bool(blend_details["fallback_to_rf"]),
                            "blend_objective": "equal_mean_pr_auc_roc_auc_tss_f1",
                        },
                    )
                )
                pd.DataFrame([record]).to_csv(
                    result_path,
                    mode="a" if result_path.exists() else "w",
                    header=not result_path.exists(),
                    index=False,
                    encoding="utf-8-sig",
                )
                print(f"Completed {species} fold {fold + 1}/{len(splits)}: {name}")
    summarize(result_path, args.output_dir)
    (args.output_dir / "component_ablation_configuration.json").write_text(
        json.dumps(CONFIGURATIONS, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
