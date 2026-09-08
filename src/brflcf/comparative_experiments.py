"""Comparative experiments for ECOINF-D-26-02418.

This module adds two prespecified workflows without changing the archived
v1.0.0 results:

1. A Bio1--Bio19 main experiment with GAM and conventional three-learner
   ensembles under the original spatial outer-CV protocol.
2. A separate 13-variable Elith benchmark evaluated on independent PA sites.

Every completed outer fold (main experiment) or species (external benchmark)
is written atomically. Re-running the same command resumes from the existing
checkpoints instead of discarding completed work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scipy.stats as stats
import sklearn
import torch
from sklearn.metrics import average_precision_score
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from statsmodels.stats.multitest import multipletests

from brflcf.experiment import (
    BIO_COLS,
    evaluate_test_fold,
    fit_tl,
    load_and_extract_data,
    make_spatial_groups,
    predict_tl_components,
    prepare_species_dataset,
    seed_everything,
    select_threshold,
    valid_grouped_splits,
    valid_inner_splits,
)
from brflcf.residual_experiment import fixed_l_conformer_params


MODEL_RF = "RF"
MODEL_LC = "L-Conformer"
MODEL_BRFLCF = "B-RF-LCF"
MODEL_GAM = "GAM"
MODEL_FULL_EQUAL = "RF-GAM-LC Equal Ensemble"
MODEL_FULL_WEIGHTED = "RF-GAM-LC OOF-Weighted Ensemble"
COMPARISON_MODELS = [
    MODEL_RF,
    MODEL_LC,
    MODEL_BRFLCF,
    MODEL_GAM,
    MODEL_FULL_EQUAL,
    MODEL_FULL_WEIGHTED,
]

ELITH_FEATURES = [
    "age",
    "deficit",
    "dem",
    "hillshade",
    "mas",
    "mat",
    "r2pet",
    "rain",
    "slope",
    "sseas",
    "toxicats",
    "tseas",
    "vpd",
]
ELITH_CATEGORICAL_LEVELS = {
    "age": [0.0, 1.0, 2.0],
    "toxicats": [0.0, 1.0, 2.0, 3.0],
}
ELITH_CATEGORICAL_FEATURES = list(ELITH_CATEGORICAL_LEVELS)
ELITH_CONTINUOUS_FEATURES = [
    feature for feature in ELITH_FEATURES if feature not in ELITH_CATEGORICAL_LEVELS
]
ELITH_TL_FEATURES = [
    *ELITH_CONTINUOUS_FEATURES,
    *(f"age={int(level)}" for level in ELITH_CATEGORICAL_LEVELS["age"]),
    *(f"toxicats={int(level)}" for level in ELITH_CATEGORICAL_LEVELS["toxicats"]),
]

SMOKE_SPECIES = ["nz01", "nz05", "nz19", "nz36", "nz52"]
SUMMARY_METRICS = ["PR_AUC", "ROC_AUC", "TSS", "F1", "Brier_Score", "Log_Loss"]


def _atomic_replace(temp_path: Path, final_path: Path) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp_path, final_path)


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    temp.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    _atomic_replace(temp, path)


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    temp.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(temp, index=False)
    _atomic_replace(temp, path)


def atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    temp.parent.mkdir(parents=True, exist_ok=True)
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _atomic_replace(temp, path)


def protocol_signature(configuration: dict[str, Any]) -> dict[str, Any]:
    """Return fields that must remain identical across resumed species batches."""

    ignored = {"selected_species", "output_dir"}
    return {
        key: value
        for key, value in configuration.items()
        if key not in ignored
    }


def freeze_or_validate_protocol(
    configuration: dict[str, Any], output_dir: Path
) -> None:
    """Prevent checkpoints produced under incompatible protocols from being mixed."""

    protocol_path = output_dir / "protocol_configuration.json"
    current = protocol_signature(configuration)
    if protocol_path.exists():
        frozen = json.loads(protocol_path.read_text(encoding="utf-8"))
    else:
        legacy_path = output_dir / "run_configuration.json"
        if legacy_path.exists():
            legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
            frozen = protocol_signature(legacy)
        else:
            frozen = current
        atomic_write_json(frozen, protocol_path)

    differences = {
        key: {"frozen": frozen.get(key), "requested": current.get(key)}
        for key in sorted(set(frozen) | set(current))
        if frozen.get(key) != current.get(key)
    }
    if differences:
        raise ValueError(
            "Refusing to mix incompatible experiment protocols in the same output "
            f"directory. Differences: {json.dumps(differences, ensure_ascii=False)}"
        )


def stable_identifier(parts: Iterable[Any]) -> str:
    text = "|".join(str(value) for value in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def ensure_sample_identity(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "Master_Row" not in result:
        result["Master_Row"] = np.arange(len(result), dtype=np.int64)
    if "Stable_Sample_ID" not in result:
        identifiers = []
        for row in result.itertuples(index=False):
            site_id = getattr(row, "siteid", "")
            identifiers.append(
                stable_identifier(
                    (
                        getattr(row, "species_name"),
                        int(getattr(row, "label")),
                        site_id,
                        f"{float(getattr(row, 'x')):.6f}",
                        f"{float(getattr(row, 'y')):.6f}",
                    )
                )
            )
        result["Stable_Sample_ID"] = identifiers
    return result


def make_gam(seed: int, c_value: float = 1.0, n_knots: int = 5) -> Pipeline:
    """Penalized logistic GAM: additive B-splines without interactions."""

    return Pipeline(
        [
            (
                "splines",
                SplineTransformer(
                    n_knots=int(n_knots),
                    degree=3,
                    include_bias=False,
                    extrapolation="linear",
                ),
            ),
            ("scale", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    C=float(c_value),
                    penalty="l2",
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=int(seed),
                ),
            ),
        ]
    )


def encode_elith_for_tl(frame: pd.DataFrame) -> np.ndarray:
    """Return the fixed 18-column Elith matrix used by RF and L-Conformer.

    The source metadata define ``age`` and ``toxicats`` as nominal categories.
    Fixed source-documented levels avoid learning an encoder vocabulary from a
    validation or external test set, while retaining an explicit column for a
    level that may be absent from a particular species sample.
    """

    missing = sorted(set(ELITH_FEATURES).difference(frame.columns))
    if missing:
        raise ValueError(f"Elith frame is missing features: {missing}")

    continuous = frame[ELITH_CONTINUOUS_FEATURES].to_numpy(dtype=np.float32)
    encoded_parts = [continuous]
    for feature, levels in ELITH_CATEGORICAL_LEVELS.items():
        values = frame[feature].to_numpy(dtype=np.float32)
        unknown = sorted(set(np.unique(values)).difference(levels))
        if unknown:
            raise ValueError(f"{feature} contains undocumented levels: {unknown}")
        encoded_parts.append(
            np.column_stack([values == level for level in levels]).astype(np.float32)
        )
    encoded = np.column_stack(encoded_parts).astype(np.float32, copy=False)
    if encoded.shape[1] != len(ELITH_TL_FEATURES):
        raise RuntimeError("Unexpected Elith one-hot feature count")
    return encoded


def make_elith_gam(
    seed: int, c_value: float = 1.0, n_knots: int = 5
) -> Pipeline:
    """Elith GAM with splines for continuous predictors and categorical terms."""

    continuous_indices = [ELITH_FEATURES.index(name) for name in ELITH_CONTINUOUS_FEATURES]
    categorical_indices = [ELITH_FEATURES.index(name) for name in ELITH_CATEGORICAL_FEATURES]
    features = ColumnTransformer(
        [
            (
                "continuous_splines",
                SplineTransformer(
                    n_knots=int(n_knots),
                    degree=3,
                    include_bias=False,
                    extrapolation="linear",
                ),
                continuous_indices,
            ),
            (
                "categorical_terms",
                OneHotEncoder(
                    categories=[
                        ELITH_CATEGORICAL_LEVELS[name]
                        for name in ELITH_CATEGORICAL_FEATURES
                    ],
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
                categorical_indices,
            ),
        ],
        sparse_threshold=0.0,
    )
    return Pipeline(
        [
            ("features", features),
            ("scale", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    C=float(c_value),
                    penalty="l2",
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=int(seed),
                ),
            ),
        ]
    )


def predict_positive(model: Pipeline, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(X), dtype=float)[:, 1]


def select_three_model_weights(
    y: np.ndarray,
    rf: np.ndarray,
    lc: np.ndarray,
    gam: np.ndarray,
    step: float = 0.10,
) -> dict[str, float]:
    """Select non-negative weights using training-only OOF PR-AUC."""

    grid = np.arange(0.0, 1.0 + step / 2.0, step)
    best: dict[str, float] | None = None
    for rf_weight in grid:
        for lc_weight in grid:
            gam_weight = 1.0 - rf_weight - lc_weight
            if gam_weight < -1e-12:
                continue
            gam_weight = max(0.0, float(gam_weight))
            probability = rf_weight * rf + lc_weight * lc + gam_weight * gam
            score = float(average_precision_score(y, probability))
            candidate = {
                "rf": float(rf_weight),
                "lc": float(lc_weight),
                "gam": float(gam_weight),
                "oof_pr_auc": score,
            }
            if best is None or score > best["oof_pr_auc"] + 1e-12:
                best = candidate
            elif best is not None and np.isclose(score, best["oof_pr_auc"]):
                candidate_distance = sum(abs(candidate[key] - 1 / 3) for key in ("rf", "lc", "gam"))
                best_distance = sum(abs(best[key] - 1 / 3) for key in ("rf", "lc", "gam"))
                if candidate_distance < best_distance:
                    best = candidate
    if best is None:
        raise RuntimeError("Unable to select ensemble weights")
    return best


def oof_components(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    inner_folds: int,
    neural_params: dict[str, Any],
    device: torch.device,
    seed: int,
    allow_stratified_inner_fallback: bool,
    gam_c: float,
    gam_knots: int,
    X_gam: np.ndarray | None = None,
    gam_factory: Any | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, float],
]:
    if X_gam is None:
        X_gam = X
    if len(X_gam) != len(X):
        raise ValueError("X_gam and X must contain the same samples")
    if gam_factory is None:
        gam_factory = lambda fold_seed: make_gam(fold_seed, gam_c, gam_knots)

    splits = valid_inner_splits(
        X,
        y,
        groups,
        inner_folds,
        seed,
        allow_stratified_inner_fallback,
    )
    rf = np.full(len(y), np.nan, dtype=float)
    lc = np.full(len(y), np.nan, dtype=float)
    gam = np.full(len(y), np.nan, dtype=float)
    fold_ids = np.full(len(y), -1, dtype=int)
    runtime = {"preprocessing": 0.0, "l_conformer": 0.0, "rf": 0.0, "gam": 0.0}
    for fold, (fit_idx, validation_idx) in enumerate(splits):
        fitted_tl = fit_tl(
            X[fit_idx], y[fit_idx], neural_params, device, seed + fold
        )
        lc[validation_idx], rf[validation_idx] = predict_tl_components(
            fitted_tl, X[validation_idx]
        )
        for component in ("preprocessing", "l_conformer", "rf"):
            runtime[component] += fitted_tl["runtime_seconds"][component]
        gam_started = time.perf_counter()
        fitted_gam = gam_factory(seed + fold).fit(X_gam[fit_idx], y[fit_idx])
        runtime["gam"] += time.perf_counter() - gam_started
        gam[validation_idx] = predict_positive(fitted_gam, X_gam[validation_idx])
        fold_ids[validation_idx] = fold
    valid = np.isfinite(rf) & np.isfinite(lc) & np.isfinite(gam) & (fold_ids >= 0)
    positions = np.flatnonzero(valid)
    return (
        y[valid],
        rf[valid],
        lc[valid],
        gam[valid],
        fold_ids[valid],
        positions,
        runtime,
    )


def component_runtime_by_model(
    tl_runtime: dict[str, float],
    gam_runtime: float,
    weight_selection_runtime: float = 0.0,
) -> dict[str, float]:
    """Return end-to-end component-fit costs without double-counting shared preprocessing."""

    preprocessing = float(tl_runtime["preprocessing"])
    rf = preprocessing + float(tl_runtime["rf"])
    lc = preprocessing + float(tl_runtime["l_conformer"])
    brflcf = preprocessing + float(tl_runtime["rf"]) + float(tl_runtime["l_conformer"])
    all_components = brflcf + float(gam_runtime)
    return {
        MODEL_RF: rf,
        MODEL_LC: lc,
        MODEL_BRFLCF: brflcf,
        MODEL_GAM: float(gam_runtime),
        MODEL_FULL_EQUAL: all_components,
        MODEL_FULL_WEIGHTED: all_components + float(weight_selection_runtime),
    }


def model_probabilities(
    rf: np.ndarray,
    lc: np.ndarray,
    gam: np.ndarray,
    weights: dict[str, float],
) -> dict[str, np.ndarray]:
    return {
        MODEL_RF: rf,
        MODEL_LC: lc,
        MODEL_BRFLCF: 0.5 * rf + 0.5 * lc,
        MODEL_GAM: gam,
        MODEL_FULL_EQUAL: (rf + lc + gam) / 3.0,
        MODEL_FULL_WEIGHTED: (
            weights["rf"] * rf + weights["lc"] * lc + weights["gam"] * gam
        ),
    }


def select_species(
    available: list[str],
    species: list[str] | None,
    start_species: str | None,
    end_species: str | None,
) -> list[str]:
    if species:
        unknown = sorted(set(species).difference(available))
        if unknown:
            raise ValueError(f"Unknown species: {unknown}")
        return [name for name in available if name in set(species)]
    start_index = available.index(start_species) if start_species else 0
    end_index = available.index(end_species) + 1 if end_species else len(available)
    if start_index >= end_index:
        raise ValueError("start_species must not occur after end_species")
    return available[start_index:end_index]


def _checkpoint_stem(species: str, repeat: int, fold: int | None = None) -> str:
    stem = f"{species}_r{repeat:02d}"
    return f"{stem}_f{fold:02d}" if fold is not None else stem


def _model_settings(
    neural_params: dict[str, Any],
    weights: dict[str, float],
    gam_c: float,
    gam_knots: int,
) -> dict[str, dict[str, Any]]:
    settings = {
        MODEL_RF: {
            "component": "RF branch",
            "n_estimators": 500,
            "max_features": "sqrt",
            "class_weight": "balanced",
        },
        MODEL_LC: {"component": "L-Conformer branch", **neural_params},
        MODEL_BRFLCF: {
            "weights": {"RF": 0.5, "L-Conformer": 0.5},
            "rf_n_estimators": 500,
            **neural_params,
        },
        MODEL_GAM: {"gam_c": gam_c, "gam_knots": gam_knots, "degree": 3},
        MODEL_FULL_EQUAL: {"weights": {"RF": 1 / 3, "L-Conformer": 1 / 3, "GAM": 1 / 3}},
        MODEL_FULL_WEIGHTED: {"weights": weights, "selection": "training-only OOF PR-AUC"},
    }
    for model_settings in settings.values():
        model_settings["runtime_scope"] = (
            "component preprocessing and fitting across inner OOF plus final fit; "
            "excludes shared I/O and metric calculation"
        )
    return settings


def _write_fold_assignments(
    current: pd.DataFrame,
    groups: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    species: str,
    repeat: int,
    path: Path,
) -> None:
    if path.exists():
        return
    outer_fold = np.full(len(current), -1, dtype=int)
    for fold, (_, test_idx) in enumerate(outer_splits):
        outer_fold[test_idx] = fold
    if np.any(outer_fold < 0):
        raise RuntimeError(f"Incomplete outer-fold assignment for {species}")
    columns = [
        "Stable_Sample_ID",
        "Master_Row",
        "species_name",
        "label",
        "x",
        "y",
        "Longitude",
        "Latitude",
    ]
    available = [column for column in columns if column in current]
    assignment = current[available].copy()
    assignment.insert(0, "Species", species)
    assignment.insert(1, "Background_Repeat", repeat)
    assignment["Spatial_Block_ID"] = groups
    assignment["Outer_Fold"] = outer_fold
    atomic_write_csv(assignment, path)


def _save_training_oof(
    source: pd.DataFrame,
    positions: np.ndarray,
    inner_fold: np.ndarray,
    y: np.ndarray,
    probabilities: dict[str, np.ndarray],
    path: Path,
) -> None:
    identity_columns = [
        column
        for column in [
            "Stable_Sample_ID",
            "Master_Row",
            "siteid",
            "x",
            "y",
            "Longitude",
            "Latitude",
        ]
        if column in source
    ]
    frame = source.iloc[positions][identity_columns].reset_index(drop=True).copy()
    frame["Inner_Fold"] = inner_fold
    frame["Observed"] = y
    for model, probability in probabilities.items():
        frame[model] = probability
    atomic_write_parquet(frame, path)


def run_main_experiment(args: argparse.Namespace) -> None:
    started = time.time()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    master = ensure_sample_identity(load_and_extract_data(args.base_dir, args.cache_path))
    available_species = sorted(
        master.loc[master["label"] == 1, "species_name"].astype(str).unique()
    )
    selected_species = select_species(
        available_species, args.species, args.start_species, args.end_species
    )
    neural_params = fixed_l_conformer_params(args.epochs)

    configuration = {
        "workflow": "main_bioclim_comparative_experiments",
        "cache_path": str(args.cache_path.resolve()),
        "output_dir": str(output_dir),
        "selected_species": selected_species,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "block_size_km": args.block_size_km,
        "thin_size_km": args.thin_size_km,
        "background_ratio": args.background_ratio,
        "background_repeats": args.background_repeats,
        "epochs": args.epochs,
        "seed": args.seed,
        "gam_c": args.gam_c,
        "gam_knots": args.gam_knots,
        "models": COMPARISON_MODELS,
        "device": str(device),
    }
    freeze_or_validate_protocol(configuration, output_dir)
    atomic_write_json(configuration, output_dir / "run_configuration.json")
    command_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{selected_species[0]}_{selected_species[-1]}.json"
    atomic_write_json(configuration, output_dir / "command_history" / command_name)

    metrics_dir = output_dir / "checkpoints" / "metrics"
    prediction_dir = output_dir / "checkpoints" / "predictions"
    oof_dir = output_dir / "checkpoints" / "training_oof"
    assignment_dir = output_dir / "checkpoints" / "fold_assignments"

    for species_index, species_name in enumerate(selected_species, start=1):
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
            outer_splits = valid_grouped_splits(
                X, y, groups, args.outer_folds, repeat_seed
            )
            assignment_path = assignment_dir / f"{_checkpoint_stem(species_name, repeat)}.csv"
            _write_fold_assignments(
                current, groups, outer_splits, species_name, repeat, assignment_path
            )
            print(
                f"[{species_index}/{len(selected_species)}] {species_name}: "
                f"presence={int(np.sum(y == 1))}, background={int(np.sum(y == 0))}, "
                f"folds={len(outer_splits)}"
            )

            for outer_fold, (train_idx, test_idx) in enumerate(outer_splits):
                stem = _checkpoint_stem(species_name, repeat, outer_fold)
                metrics_path = metrics_dir / f"{stem}.csv"
                prediction_path = prediction_dir / f"{stem}.parquet"
                oof_path = oof_dir / f"{stem}.parquet"
                if metrics_path.exists() and prediction_path.exists() and oof_path.exists():
                    print(f"  fold={outer_fold}: checkpoint exists, skipped")
                    continue

                fold_started = time.time()
                X_train, y_train = X[train_idx], y[train_idx]
                X_test, y_test = X[test_idx], y[test_idx]
                (
                    y_oof,
                    rf_oof,
                    lc_oof,
                    gam_oof,
                    inner_fold,
                    oof_positions,
                    oof_runtime,
                ) = oof_components(
                    X_train,
                    y_train,
                    groups[train_idx],
                    args.inner_folds,
                    neural_params,
                    device,
                    repeat_seed + outer_fold * 100,
                    args.allow_stratified_inner_fallback,
                    args.gam_c,
                    args.gam_knots,
                )
                weight_selection_started = time.perf_counter()
                weights = select_three_model_weights(y_oof, rf_oof, lc_oof, gam_oof)
                weight_selection_runtime = time.perf_counter() - weight_selection_started
                oof_probabilities = model_probabilities(
                    rf_oof, lc_oof, gam_oof, weights
                )
                thresholds = {
                    model: select_threshold(y_oof, probability)
                    for model, probability in oof_probabilities.items()
                }

                fitted_tl = fit_tl(
                    X_train,
                    y_train,
                    neural_params,
                    device,
                    repeat_seed + outer_fold,
                )
                lc_test, rf_test = predict_tl_components(fitted_tl, X_test)
                fitted_gam = make_gam(
                    repeat_seed + outer_fold, args.gam_c, args.gam_knots
                )
                gam_started = time.perf_counter()
                fitted_gam.fit(X_train, y_train)
                gam_runtime = oof_runtime["gam"] + (time.perf_counter() - gam_started)
                gam_test = predict_positive(fitted_gam, X_test)
                test_probabilities = model_probabilities(
                    rf_test, lc_test, gam_test, weights
                )
                wall_runtime = time.time() - fold_started
                tl_runtime = {
                    component: oof_runtime[component]
                    + fitted_tl["runtime_seconds"][component]
                    for component in ("preprocessing", "l_conformer", "rf")
                }
                runtimes = component_runtime_by_model(
                    tl_runtime, gam_runtime, weight_selection_runtime
                )
                settings = _model_settings(
                    neural_params, weights, args.gam_c, args.gam_knots
                )

                metric_rows = []
                for model in COMPARISON_MODELS:
                    metric_rows.append(
                        asdict(
                            evaluate_test_fold(
                                species_name,
                                repeat,
                                outer_fold,
                                model,
                                y_train,
                                y_test,
                                test_probabilities[model],
                                thresholds[model],
                                runtimes[model],
                                settings[model],
                            )
                        )
                    )

                test_identity = current.iloc[test_idx].reset_index(drop=True)
                identity_columns = [
                    column
                    for column in [
                        "Stable_Sample_ID",
                        "Master_Row",
                        "x",
                        "y",
                        "Longitude",
                        "Latitude",
                    ]
                    if column in test_identity
                ]
                prediction_frame = test_identity[identity_columns].copy()
                prediction_frame.insert(0, "Species", species_name)
                prediction_frame.insert(1, "Background_Repeat", repeat)
                prediction_frame.insert(2, "Outer_Fold", outer_fold)
                prediction_frame["Spatial_Block_ID"] = groups[test_idx]
                prediction_frame["Observed"] = y_test
                for model, probability in test_probabilities.items():
                    prediction_frame[model] = probability

                _save_training_oof(
                    current.iloc[train_idx].reset_index(drop=True),
                    oof_positions,
                    inner_fold,
                    y_oof,
                    oof_probabilities,
                    oof_path,
                )
                atomic_write_parquet(prediction_frame, prediction_path)
                atomic_write_csv(pd.DataFrame(metric_rows), metrics_path)
                print(
                    f"  fold={outer_fold}: completed in {wall_runtime / 60:.1f} min; "
                    f"weights=({weights['rf']:.1f}, {weights['lc']:.1f}, {weights['gam']:.1f})"
                )
                atomic_write_json(
                    {
                        "last_completed": stem,
                        "elapsed_hours_current_command": (time.time() - started) / 3600,
                    },
                    output_dir / "progress.json",
                )

    aggregate_main(output_dir, args.bootstrap_samples, args.seed)


def _bootstrap_summary(
    species_results: pd.DataFrame, samples: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for model, model_frame in species_results.groupby("Model"):
        for metric in SUMMARY_METRICS:
            values = model_frame[metric].dropna().to_numpy(dtype=float)
            if len(values) == 0:
                continue
            means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
            rows.append(
                {
                    "Model": model,
                    "Metric": metric,
                    "N_Species": len(values),
                    "Mean": float(values.mean()),
                    "SD": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "CI95_Low": float(np.quantile(means, 0.025)),
                    "CI95_High": float(np.quantile(means, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def _paired_statistics(
    species_results: pd.DataFrame, bootstrap_samples: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for metric in SUMMARY_METRICS:
        wide = species_results.pivot(index="Species", columns="Model", values=metric)
        if MODEL_BRFLCF not in wide:
            continue
        p_values = []
        pending = []
        for comparison in wide.columns:
            if comparison == MODEL_BRFLCF:
                continue
            paired = wide[[MODEL_BRFLCF, comparison]].dropna()
            if len(paired) < 2:
                continue
            difference = paired[MODEL_BRFLCF] - paired[comparison]
            difference_values = difference.to_numpy(dtype=float)
            bootstrap_means = difference_values[
                rng.integers(
                    0,
                    len(difference_values),
                    size=(bootstrap_samples, len(difference_values)),
                )
            ].mean(axis=1)
            lower_is_better = metric in {"Brier_Score", "Log_Loss"}
            tolerance = 1e-12
            if lower_is_better:
                wins = int(np.sum(difference_values < -tolerance))
                losses = int(np.sum(difference_values > tolerance))
            else:
                wins = int(np.sum(difference_values > tolerance))
                losses = int(np.sum(difference_values < -tolerance))
            ties = int(len(difference_values) - wins - losses)
            try:
                statistic, p_value = stats.wilcoxon(
                    difference, alternative="two-sided", zero_method="pratt"
                )
            except ValueError:
                statistic, p_value = 0.0, 1.0
            row = {
                "Metric": metric,
                "Comparison": f"{MODEL_BRFLCF} vs {comparison}",
                "Preferred_Direction": "lower" if lower_is_better else "higher",
                "N_Species": len(paired),
                "Mean_Difference": float(difference.mean()),
                "Median_Difference": float(difference.median()),
                "Mean_Difference_CI95_Low": float(np.quantile(bootstrap_means, 0.025)),
                "Mean_Difference_CI95_High": float(np.quantile(bootstrap_means, 0.975)),
                "B_RF_LCF_Wins": wins,
                "Ties": ties,
                "B_RF_LCF_Losses": losses,
                "Wilcoxon_Statistic": float(statistic),
                "P_Unadjusted": float(p_value),
            }
            pending.append(row)
            p_values.append(p_value)
        adjusted = multipletests(p_values, method="holm")[1]
        for row, p_holm in zip(pending, adjusted):
            row["P_Holm"] = float(p_holm)
            records.append(row)
    return pd.DataFrame(records)


def aggregate_main(output_dir: Path, bootstrap_samples: int, seed: int) -> None:
    metrics_files = sorted((output_dir / "checkpoints" / "metrics").glob("*.csv"))
    if not metrics_files:
        return
    folds = pd.concat([pd.read_csv(path) for path in metrics_files], ignore_index=True)
    folds = folds.drop_duplicates(
        ["Species", "Background_Repeat", "Outer_Fold", "Model"], keep="last"
    ).sort_values(["Species", "Background_Repeat", "Outer_Fold", "Model"])
    atomic_write_csv(folds, output_dir / "outer_fold_results.csv")

    metric_columns = [
        "ROC_AUC",
        "COR",
        "Accuracy",
            "PR_AUC",
        "Brier_Score",
        "Log_Loss",
        "TSS",
        "F1",
        "Threshold",
        "Sensitivity",
        "Specificity",
        "Runtime_Seconds",
    ]
    species_results = folds.groupby(["Species", "Model"], as_index=False)[metric_columns].mean()
    atomic_write_csv(species_results, output_dir / "species_level_results.csv")
    atomic_write_csv(
        _bootstrap_summary(species_results, bootstrap_samples, seed),
        output_dir / "model_summary_bootstrap.csv",
    )
    atomic_write_csv(
        _paired_statistics(species_results, bootstrap_samples, seed),
        output_dir / "paired_statistics.csv",
    )

    prediction_files = sorted((output_dir / "checkpoints" / "predictions").glob("*.parquet"))
    if prediction_files:
        predictions = pd.concat([pd.read_parquet(path) for path in prediction_files], ignore_index=True)
        predictions = predictions.drop_duplicates(
            ["Species", "Background_Repeat", "Outer_Fold", "Stable_Sample_ID"],
            keep="last",
        ).sort_values(["Species", "Background_Repeat", "Outer_Fold", "Stable_Sample_ID"])
        atomic_write_parquet(predictions, output_dir / "outer_test_predictions.parquet")

    assignment_files = sorted((output_dir / "checkpoints" / "fold_assignments").glob("*.csv"))
    if assignment_files:
        assignments = pd.concat([pd.read_csv(path) for path in assignment_files], ignore_index=True)
        assignments = assignments.drop_duplicates(
            ["Species", "Background_Repeat", "Stable_Sample_ID"], keep="last"
        ).sort_values(["Species", "Background_Repeat", "Stable_Sample_ID"])
        atomic_write_csv(assignments, output_dir / "fold_assignments.csv")

    completed_folds = (
        folds[["Species", "Background_Repeat", "Outer_Fold"]].drop_duplicates().shape[0]
    )
    atomic_write_json(
        {
            "completed_species": sorted(folds["Species"].unique().tolist()),
            "completed_species_count": int(folds["Species"].nunique()),
            "completed_outer_folds": int(completed_folds),
            "models": sorted(folds["Model"].unique().tolist()),
        },
        output_dir / "completion_summary.json",
    )


def load_elith_data(
    train_po_path: Path,
    train_bg_path: Path,
    test_env_path: Path,
    test_pa_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_po = pd.read_csv(train_po_path)
    train_bg = pd.read_csv(train_bg_path)
    test_env = pd.read_csv(test_env_path)
    test_pa = pd.read_csv(test_pa_path)
    for name, frame in {
        "train_po": train_po,
        "train_bg": train_bg,
        "test_env": test_env,
    }.items():
        missing = sorted(set(ELITH_FEATURES).difference(frame.columns))
        if missing:
            raise ValueError(f"{name} is missing Elith features: {missing}")
    if len(test_env) != len(test_pa):
        raise ValueError("NZtest_env and NZtest_pa row counts differ")
    if not test_env["siteid"].equals(test_pa["siteid"]):
        raise ValueError("NZtest_env and NZtest_pa site order differs")
    if not np.allclose(test_env[["x", "y"]], test_pa[["x", "y"]]):
        raise ValueError("NZtest_env and NZtest_pa coordinates differ")

    po = train_po.rename(columns={"spid": "species_name", "occ": "label"}).copy()
    bg = train_bg.rename(columns={"spid": "species_name", "occ": "label"}).copy()
    po["label"] = 1
    bg["label"] = 0
    master = pd.concat([po, bg], ignore_index=True)
    for column in ["x", "y", *ELITH_FEATURES]:
        master[column] = pd.to_numeric(master[column], errors="coerce")
    master = master.dropna(subset=["x", "y", *ELITH_FEATURES]).reset_index(drop=True)
    master = ensure_sample_identity(master)
    return master, test_env, test_pa


def run_external_experiment(args: argparse.Namespace) -> None:
    started = time.time()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    master, test_env, test_pa = load_elith_data(
        args.train_po, args.train_bg, args.test_env, args.test_pa
    )
    available_species = sorted(
        column for column in test_pa.columns if column.startswith("nz") and column[2:].isdigit()
    )
    selected_species = select_species(
        available_species, args.species, args.start_species, args.end_species
    )
    X_external_raw = test_env[ELITH_FEATURES].to_numpy(dtype=np.float32)
    X_external = encode_elith_for_tl(test_env)
    external_sample_ids = [
        stable_identifier(
            (
                "external_elith13",
                row.siteid,
                f"{float(row.x):.6f}",
                f"{float(row.y):.6f}",
            )
        )
        for row in test_env[["siteid", "x", "y"]].itertuples(index=False)
    ]
    neural_params = fixed_l_conformer_params(args.epochs)
    configuration = {
            "workflow": "supplementary_external_elith13",
            "train_po": str(args.train_po.resolve()),
            "train_bg": str(args.train_bg.resolve()),
            "test_env": str(args.test_env.resolve()),
            "test_pa": str(args.test_pa.resolve()),
            "features": ELITH_FEATURES,
            "continuous_features": ELITH_CONTINUOUS_FEATURES,
            "categorical_features": ELITH_CATEGORICAL_FEATURES,
            "categorical_levels": ELITH_CATEGORICAL_LEVELS,
            "rf_lconformer_encoding": "fixed one-hot encoding for categorical features",
            "rf_lconformer_encoded_features": ELITH_TL_FEATURES,
            "gam_feature_treatment": (
                "B-splines for 11 continuous predictors and one-hot categorical terms "
                "for age and toxicats"
            ),
            "selected_species": selected_species,
            "inner_folds": args.inner_folds,
            "background_ratio": args.background_ratio,
            "thin_size_km": args.thin_size_km,
            "epochs": args.epochs,
            "seed": args.seed,
            "gam_c": args.gam_c,
            "gam_knots": args.gam_knots,
            "models": COMPARISON_MODELS,
            "interpretation": "separate external benchmark; not directly comparable to Bio1-Bio19 main experiment",
            "device": str(device),
        }
    freeze_or_validate_protocol(configuration, output_dir)
    atomic_write_json(configuration, output_dir / "run_configuration.json")
    command_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{selected_species[0]}_{selected_species[-1]}.json"
    atomic_write_json(configuration, output_dir / "command_history" / command_name)

    metrics_dir = output_dir / "checkpoints" / "metrics"
    prediction_dir = output_dir / "checkpoints" / "predictions"
    oof_dir = output_dir / "checkpoints" / "training_oof"

    for species_index, species_name in enumerate(selected_species, start=1):
        metrics_path = metrics_dir / f"{species_name}.csv"
        prediction_path = prediction_dir / f"{species_name}.parquet"
        oof_path = oof_dir / f"{species_name}.parquet"
        if metrics_path.exists() and prediction_path.exists() and oof_path.exists():
            print(f"[{species_index}/{len(selected_species)}] {species_name}: checkpoint exists, skipped")
            continue

        species_started = time.time()
        current = prepare_species_dataset(
            master,
            species_name,
            args.background_ratio,
            args.thin_size_km * 1000,
            args.seed,
        )
        X_train_raw = current[ELITH_FEATURES].to_numpy(dtype=np.float32)
        X_train = encode_elith_for_tl(current)
        y_train = current["label"].to_numpy(dtype=int)
        groups = make_spatial_groups(current, args.block_size_km * 1000)
        (
            y_oof,
            rf_oof,
            lc_oof,
            gam_oof,
            inner_fold,
            oof_positions,
            oof_runtime,
        ) = oof_components(
            X_train,
            y_train,
            groups,
            args.inner_folds,
            neural_params,
            device,
            args.seed,
            args.allow_stratified_inner_fallback,
            args.gam_c,
            args.gam_knots,
            X_gam=X_train_raw,
            gam_factory=lambda fold_seed: make_elith_gam(
                fold_seed, args.gam_c, args.gam_knots
            ),
        )
        weight_selection_started = time.perf_counter()
        weights = select_three_model_weights(y_oof, rf_oof, lc_oof, gam_oof)
        weight_selection_runtime = time.perf_counter() - weight_selection_started
        oof_probabilities = model_probabilities(rf_oof, lc_oof, gam_oof, weights)
        thresholds = {
            model: select_threshold(y_oof, probability)
            for model, probability in oof_probabilities.items()
        }

        fitted_tl = fit_tl(X_train, y_train, neural_params, device, args.seed)
        lc_external, rf_external = predict_tl_components(fitted_tl, X_external)
        fitted_gam = make_elith_gam(args.seed, args.gam_c, args.gam_knots)
        gam_started = time.perf_counter()
        fitted_gam.fit(X_train_raw, y_train)
        gam_runtime = oof_runtime["gam"] + (time.perf_counter() - gam_started)
        gam_external = predict_positive(fitted_gam, X_external_raw)
        external_probabilities = model_probabilities(
            rf_external, lc_external, gam_external, weights
        )
        y_external = test_pa[species_name].to_numpy(dtype=int)
        wall_runtime = time.time() - species_started
        tl_runtime = {
            component: oof_runtime[component]
            + fitted_tl["runtime_seconds"][component]
            for component in ("preprocessing", "l_conformer", "rf")
        }
        runtimes = component_runtime_by_model(
            tl_runtime, gam_runtime, weight_selection_runtime
        )
        settings = _model_settings(neural_params, weights, args.gam_c, args.gam_knots)
        for model in (MODEL_RF, MODEL_LC, MODEL_BRFLCF):
            settings[model]["elith_categorical_encoding"] = (
                "fixed one-hot encoding for age and toxicats"
            )
            settings[model]["encoded_input_features"] = len(ELITH_TL_FEATURES)
        settings[MODEL_GAM]["continuous_terms"] = ELITH_CONTINUOUS_FEATURES
        settings[MODEL_GAM]["categorical_terms"] = ELITH_CATEGORICAL_FEATURES

        metric_rows = []
        for model in COMPARISON_MODELS:
            record = asdict(
                evaluate_test_fold(
                    species_name,
                    0,
                    -1,
                    model,
                    y_train,
                    y_external,
                    external_probabilities[model],
                    thresholds[model],
                    runtimes[model],
                    settings[model],
                )
            )
            record["Evaluation_Set"] = "Independent Elith PA sites"
            record["Test_Prevalence"] = float(np.mean(y_external))
            metric_rows.append(record)

        prediction_frame = test_env[["siteid", "x", "y"]].copy()
        prediction_frame.insert(0, "Species", species_name)
        prediction_frame.insert(1, "Stable_Sample_ID", external_sample_ids)
        prediction_frame["Observed"] = y_external
        for model, probability in external_probabilities.items():
            prediction_frame[model] = probability

        _save_training_oof(
            current.reset_index(drop=True),
            oof_positions,
            inner_fold,
            y_oof,
            oof_probabilities,
            oof_path,
        )
        atomic_write_parquet(prediction_frame, prediction_path)
        atomic_write_csv(pd.DataFrame(metric_rows), metrics_path)
        print(
            f"[{species_index}/{len(selected_species)}] {species_name}: "
            f"completed in {wall_runtime / 60:.1f} min; external prevalence={np.mean(y_external):.4f}"
        )
        atomic_write_json(
            {
                "last_completed": species_name,
                "elapsed_hours_current_command": (time.time() - started) / 3600,
            },
            output_dir / "progress.json",
        )

    aggregate_external(output_dir, args.bootstrap_samples, args.seed)


def aggregate_external(output_dir: Path, bootstrap_samples: int, seed: int) -> None:
    metrics_files = sorted((output_dir / "checkpoints" / "metrics").glob("*.csv"))
    if not metrics_files:
        return
    metrics = pd.concat([pd.read_csv(path) for path in metrics_files], ignore_index=True)
    metrics = metrics.drop_duplicates(["Species", "Model"], keep="last").sort_values(
        ["Species", "Model"]
    )
    atomic_write_csv(metrics, output_dir / "external_species_results.csv")
    atomic_write_csv(
        _bootstrap_summary(metrics, bootstrap_samples, seed),
        output_dir / "external_model_summary_bootstrap.csv",
    )
    atomic_write_csv(
        _paired_statistics(metrics, bootstrap_samples, seed),
        output_dir / "external_paired_statistics.csv",
    )
    atomic_write_json(
        {
            "completed_species": sorted(metrics["Species"].unique().tolist()),
            "completed_species_count": int(metrics["Species"].nunique()),
            "test_sites_per_species": 19120,
            "warning": "Do not pool or directly rank these metrics with the Bio1-Bio19 main experiment.",
        },
        output_dir / "completion_summary.json",
    )


def preflight(args: argparse.Namespace) -> None:
    main = pd.read_parquet(args.cache_path)
    missing_bio = sorted(set(BIO_COLS).difference(main.columns))
    master, test_env, test_pa = load_elith_data(
        args.train_po, args.train_bg, args.test_env, args.test_pa
    )
    species = sorted(
        column for column in test_pa.columns if column.startswith("nz") and column[2:].isdigit()
    )
    payload = {
        "status": "ok" if not missing_bio and len(species) == 52 else "failed",
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "main_rows": len(main),
        "main_species": int(main.loc[main["label"] == 1, "species_name"].nunique()),
        "missing_bioclim_columns": missing_bio,
        "elith_training_rows": len(master),
        "elith_test_rows": len(test_env),
        "elith_test_species": len(species),
        "elith_features": ELITH_FEATURES,
    }
    atomic_write_json(payload, args.output_path)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if payload["status"] != "ok":
        raise SystemExit(2)


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--species", nargs="+", default=None)
    parser.add_argument("--start-species", default=None)
    parser.add_argument("--end-species", default=None)
    parser.add_argument("--inner-folds", type=int, default=2)
    parser.add_argument("--block-size-km", type=float, default=100.0)
    parser.add_argument("--thin-size-km", type=float, default=1.0)
    parser.add_argument("--background-ratio", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--gam-c", type=float, default=1.0)
    parser.add_argument("--gam-knots", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument(
        "--allow-stratified-inner-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    main = subparsers.add_parser("main", help="Run the Bio1-Bio19 comparative experiment")
    add_common_arguments(main)
    main.add_argument("--base-dir", type=Path, default=Path.cwd())
    main.add_argument("--cache-path", type=Path, required=True)
    main.add_argument("--outer-folds", type=int, default=5)
    main.add_argument("--background-repeats", type=int, default=1)

    external = subparsers.add_parser("external", help="Run the separate Elith-13 external benchmark")
    add_common_arguments(external)
    external.add_argument("--train-po", type=Path, required=True)
    external.add_argument("--train-bg", type=Path, required=True)
    external.add_argument("--test-env", type=Path, required=True)
    external.add_argument("--test-pa", type=Path, required=True)

    aggregate = subparsers.add_parser("aggregate", help="Rebuild summaries from checkpoints")
    aggregate.add_argument("--main-dir", type=Path, required=True)
    aggregate.add_argument("--external-dir", type=Path, required=True)
    aggregate.add_argument("--bootstrap-samples", type=int, default=5000)
    aggregate.add_argument("--seed", type=int, default=142)

    check = subparsers.add_parser("preflight", help="Validate files and environment without training")
    check.add_argument("--cache-path", type=Path, required=True)
    check.add_argument("--train-po", type=Path, required=True)
    check.add_argument("--train-bg", type=Path, required=True)
    check.add_argument("--test-env", type=Path, required=True)
    check.add_argument("--test-pa", type=Path, required=True)
    check.add_argument("--output-path", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "main":
        run_main_experiment(args)
    elif args.command == "external":
        run_external_experiment(args)
    elif args.command == "aggregate":
        aggregate_main(args.main_dir, args.bootstrap_samples, args.seed)
        aggregate_external(args.external_dir, args.bootstrap_samples, args.seed)
    elif args.command == "preflight":
        preflight(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
