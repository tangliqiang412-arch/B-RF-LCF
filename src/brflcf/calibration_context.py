"""Supplementary BioClim calibration and forest-context diagnostics.

The workflow deliberately keeps three quantities separate:

1. presence--background scores used by the main experiment;
2. spatially cross-fitted probabilities of *recorded occurrence* at independent
   Elith/NVS presence--absence (PA) survey sites; and
3. LCDB land-cover context, which is a landscape diagnostic rather than a
   taxon-distribution baseline.

PA labels are never used to fit the underlying RF, L-Conformer, GAM, or fusion
weights.  They are used only inside spatially separated post-hoc calibration
folds.  Each completed species is checkpointed atomically.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import rasterio
import scipy.stats as stats
import torch
from pyproj import Transformer
from rasterio.transform import rowcol
from rasterio.windows import Window
from scipy.optimize import minimize
from scipy.special import expit
from shapely import STRtree
from shapely.geometry import Point, shape
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from statsmodels.stats.multitest import multipletests

from brflcf.experiment import (
    BIO_COLS,
    fit_tl,
    load_and_extract_data,
    make_spatial_groups,
    predict_tl_components,
    prepare_species_dataset,
    seed_everything,
    valid_grouped_splits,
)
from brflcf.comparative_experiments import (
    MODEL_BRFLCF,
    MODEL_FULL_EQUAL,
    MODEL_FULL_WEIGHTED,
    MODEL_GAM,
    MODEL_LC,
    MODEL_RF,
    COMPARISON_MODELS,
    _model_settings,
    _save_training_oof,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    component_runtime_by_model,
    ensure_sample_identity,
    freeze_or_validate_protocol,
    make_gam,
    model_probabilities,
    oof_components,
    predict_positive,
    select_species,
    select_three_model_weights,
    stable_identifier,
)
from brflcf.residual_experiment import fixed_l_conformer_params


LCDB_FEATURE_URL = (
    "https://services.arcgis.com/XTtANUDT8Va4DLwI/arcgis/rest/services/"
    "New_Zealand_Land_Cover/FeatureServer/0"
)
LCDB_ITEM_ID = "9f488a22f7894933b37fb0d8566c18e1"
CALIBRATION_METRICS = ["Brier_Score", "Log_Loss", "ECE"]
MODEL_PA_PREVALENCE = "PA spatial prevalence baseline"


def _load_matched_pa_sites(test_env_path: Path, test_pa_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_env = pd.read_csv(test_env_path)
    test_pa = pd.read_csv(test_pa_path)
    required = {"siteid", "x", "y"}
    for name, frame in {"test_env": test_env, "test_pa": test_pa}.items():
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")
    if len(test_env) != len(test_pa):
        raise ValueError("NZtest_env and NZtest_pa row counts differ")
    if not test_env["siteid"].equals(test_pa["siteid"]):
        raise ValueError("NZtest_env and NZtest_pa site order differs")
    if not np.allclose(test_env[["x", "y"]], test_pa[["x", "y"]]):
        raise ValueError("NZtest_env and NZtest_pa coordinates differ")
    return test_env, test_pa


def _sample_raster_window(dataset: rasterio.io.DatasetReader, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample many points by reading one bounding window instead of 1x1 windows."""

    # DatasetReader.index coerces its inputs to scalars in some rasterio
    # releases.  rowcol is the vectorised API and preserves one output pair
    # per PA site.
    rows, cols = rowcol(dataset.transform, x, y)
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    inside = (
        (rows >= 0)
        & (rows < dataset.height)
        & (cols >= 0)
        & (cols < dataset.width)
    )
    values = np.full(len(rows), np.nan, dtype=np.float32)
    if not np.any(inside):
        return values
    selected_rows = rows[inside]
    selected_cols = cols[inside]
    row_min, row_max = int(selected_rows.min()), int(selected_rows.max())
    col_min, col_max = int(selected_cols.min()), int(selected_cols.max())
    window = Window(col_min, row_min, col_max - col_min + 1, row_max - row_min + 1)
    array = dataset.read(1, window=window, masked=True)
    sampled = array[selected_rows - row_min, selected_cols - col_min]
    values[inside] = np.ma.filled(sampled, np.nan).astype(np.float32)
    return values


def extract_bioclim_at_pa_sites(
    test_env_path: Path,
    test_pa_path: Path,
    raster_dir: Path,
    output_path: Path,
    source_crs: str = "EPSG:27200",
) -> pd.DataFrame:
    """Extract the same Bio1--Bio19 rasters used by the main experiment at PA sites."""

    test_env, _ = _load_matched_pa_sites(test_env_path, test_pa_path)
    frame = test_env[["siteid", "x", "y"]].copy()
    frame["Stable_Sample_ID"] = [
        stable_identifier(("external_bioclim19", row.siteid, f"{row.x:.6f}", f"{row.y:.6f}"))
        for row in frame.itertuples(index=False)
    ]
    raster_paths = [raster_dir / name for name in BIO_COLS]
    missing = [str(path) for path in raster_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing BioClim rasters: {missing}")

    target_crs = None
    longitude = latitude = None
    for column, raster_path in zip(BIO_COLS, raster_paths):
        with rasterio.open(raster_path) as dataset:
            if dataset.crs is None:
                raise ValueError(f"Raster has no CRS: {raster_path}")
            if target_crs is None:
                target_crs = dataset.crs
                transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)
                longitude, latitude = transformer.transform(
                    frame["x"].to_numpy(dtype=float), frame["y"].to_numpy(dtype=float)
                )
                frame["Longitude"] = longitude
                frame["Latitude"] = latitude
            elif dataset.crs != target_crs:
                raise ValueError(f"BioClim rasters do not share a CRS: {raster_path}")
            frame[column] = _sample_raster_window(
                dataset, np.asarray(longitude), np.asarray(latitude)
            )

    valid = np.isfinite(frame[BIO_COLS].to_numpy(dtype=float)).all(axis=1)
    frame["BioClim_Valid"] = valid
    atomic_write_parquet(frame, output_path)
    atomic_write_json(
        {
            "source_test_env": str(test_env_path.resolve()),
            "source_test_pa": str(test_pa_path.resolve()),
            "source_crs": source_crs,
            "raster_crs": str(target_crs),
            "raster_directory": str(raster_dir.resolve()),
            "rows_total": int(len(frame)),
            "rows_valid": int(valid.sum()),
            "rows_invalid": int((~valid).sum()),
            "features": BIO_COLS,
        },
        output_path.with_suffix(".metadata.json"),
    )
    return frame


def _logit_feature(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def _fit_monotone_calibrator(
    logit_score: np.ndarray, observed: np.ndarray, c_value: float
) -> tuple[float, float, bool]:
    """Fit logistic recalibration while preventing reversal of score ordering."""

    x = np.asarray(logit_score, dtype=float).reshape(-1)
    y = np.asarray(observed, dtype=float)
    prevalence = float(np.clip(y.mean(), 1e-7, 1 - 1e-7))
    initial = np.array([math.log(prevalence / (1 - prevalence)), 1.0])

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        intercept, slope = parameters
        linear = intercept + slope * x
        # Penalize only the slope, matching the usual unpenalized intercept.
        loss = np.logaddexp(0.0, linear).sum() - np.dot(y, linear)
        loss += 0.5 * slope * slope / float(c_value)
        residual = expit(linear) - y
        gradient = np.array(
            [residual.sum(), np.dot(residual, x) + slope / float(c_value)]
        )
        return float(loss), gradient

    fitted = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None), (0.0, None)],
        options={"maxiter": 2000},
    )
    if not fitted.success:
        raise RuntimeError(f"Monotone calibration failed: {fitted.message}")
    intercept, slope = fitted.x
    return float(intercept), float(slope), bool(slope <= 1e-8)


def spatial_cross_fitted_calibration(
    observed: np.ndarray,
    raw_score: np.ndarray,
    groups: np.ndarray,
    requested_folds: int,
    seed: int,
    c_value: float,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, float]]:
    """Fit logit-score Platt calibration without evaluating on calibration labels."""

    observed = np.asarray(observed, dtype=int)
    raw_score = np.asarray(raw_score, dtype=float)
    X = _logit_feature(raw_score)
    splits = valid_grouped_splits(X, observed, groups, requested_folds, seed)
    calibrated = np.full(len(observed), np.nan, dtype=float)
    fold_ids = np.full(len(observed), -1, dtype=int)
    coefficient_rows = []
    for fold, (fit_idx, test_idx) in enumerate(splits):
        intercept, slope, at_bound = _fit_monotone_calibrator(
            X[fit_idx], observed[fit_idx], c_value
        )
        calibrated[test_idx] = expit(intercept + slope * X[test_idx, 0])
        fold_ids[test_idx] = fold
        coefficient_rows.append(
            {
                "Calibration_Fold": fold,
                "N_Calibration": int(len(fit_idx)),
                "N_Evaluation": int(len(test_idx)),
                "N_Presence_Calibration": int(observed[fit_idx].sum()),
                "N_Presence_Evaluation": int(observed[test_idx].sum()),
                "Intercept": intercept,
                "Slope": slope,
                "Slope_At_Lower_Bound": at_bound,
            }
        )
    if np.isnan(calibrated).any() or np.any(fold_ids < 0):
        raise RuntimeError("Cross-fitted calibration did not predict every PA site")
    final_intercept, final_slope, final_at_bound = _fit_monotone_calibrator(
        X, observed, c_value
    )
    final_parameters = {
        "Intercept": final_intercept,
        "Slope": final_slope,
        "Slope_At_Lower_Bound": final_at_bound,
        "N": int(len(observed)),
        "N_Presence": int(observed.sum()),
        "Use": "deployment mapping only; not used for reported cross-fitted metrics",
    }
    return calibrated, fold_ids, pd.DataFrame(coefficient_rows), final_parameters


def spatial_cross_fitted_prevalence(
    observed: np.ndarray,
    groups: np.ndarray,
    requested_folds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """A no-covariate reference using only training-fold PA prevalence."""

    observed = np.asarray(observed, dtype=int)
    dummy = np.zeros((len(observed), 1), dtype=float)
    splits = valid_grouped_splits(dummy, observed, groups, requested_folds, seed)
    probability = np.full(len(observed), np.nan, dtype=float)
    fold_ids = np.full(len(observed), -1, dtype=int)
    rows = []
    for fold, (fit_idx, test_idx) in enumerate(splits):
        # Jeffreys smoothing prevents exact zero/one probabilities for sparse taxa.
        value = (float(observed[fit_idx].sum()) + 0.5) / (len(fit_idx) + 1.0)
        probability[test_idx] = value
        fold_ids[test_idx] = fold
        rows.append(
            {
                "Calibration_Fold": fold,
                "N_Calibration": int(len(fit_idx)),
                "N_Evaluation": int(len(test_idx)),
                "N_Presence_Calibration": int(observed[fit_idx].sum()),
                "N_Presence_Evaluation": int(observed[test_idx].sum()),
                "Training_Fold_Prevalence_Smoothed": value,
            }
        )
    if np.isnan(probability).any() or np.any(fold_ids < 0):
        raise RuntimeError("Cross-fitted prevalence baseline did not predict every PA site")
    return probability, fold_ids, pd.DataFrame(rows)


def equal_count_calibration_curve(
    observed: np.ndarray, probability: np.ndarray, bins: int = 10
) -> tuple[float, pd.DataFrame]:
    observed = np.asarray(observed, dtype=int)
    probability = np.asarray(probability, dtype=float)
    order = np.argsort(probability, kind="mergesort")
    records = []
    ece = 0.0
    for index, selected in enumerate(np.array_split(order, min(bins, len(order)))):
        if len(selected) == 0:
            continue
        predicted = float(probability[selected].mean())
        empirical = float(observed[selected].mean())
        weight = len(selected) / len(order)
        gap = abs(predicted - empirical)
        ece += weight * gap
        records.append(
            {
                "Bin": index + 1,
                "N": int(len(selected)),
                "Mean_Predicted": predicted,
                "Observed_Rate": empirical,
                "Absolute_Gap": gap,
            }
        )
    return float(ece), pd.DataFrame(records)


def probability_metrics(
    species: str,
    model: str,
    calibration: str,
    observed: np.ndarray,
    probability: np.ndarray,
) -> tuple[dict[str, Any], pd.DataFrame]:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-7, 1 - 1e-7)
    observed = np.asarray(observed, dtype=int)
    ece, curve = equal_count_calibration_curve(observed, probability)
    row = {
        "Species": species,
        "Model": model,
        "Calibration": calibration,
        "N": int(len(observed)),
        "N_Presence": int(observed.sum()),
        "Prevalence": float(observed.mean()),
        "Mean_Predicted": float(probability.mean()),
        "Calibration_In_The_Large_Error": float(probability.mean() - observed.mean()),
        "Brier_Score": float(brier_score_loss(observed, probability)),
        "Log_Loss": float(log_loss(observed, probability, labels=[0, 1])),
        "ECE": ece,
        "PR_AUC": float(average_precision_score(observed, probability)),
        "ROC_AUC": float(roc_auc_score(observed, probability)),
    }
    curve.insert(0, "Calibration", calibration)
    curve.insert(0, "Model", model)
    curve.insert(0, "Species", species)
    return row, curve


def _species_checkpoint_complete(output_dir: Path, species: str) -> bool:
    required = [
        output_dir / "checkpoints" / "raw_predictions" / f"{species}.parquet",
        output_dir / "checkpoints" / "calibrated_predictions" / f"{species}.parquet",
        output_dir / "checkpoints" / "calibration_metrics" / f"{species}.csv",
        output_dir / "checkpoints" / "training_oof" / f"{species}.parquet",
        output_dir / "checkpoints" / "calibration_parameters" / f"{species}.csv",
    ]
    return all(path.exists() for path in required)


def run_bioclim_pa_calibration(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.pa_bioclim_cache.exists():
        external = pd.read_parquet(args.pa_bioclim_cache)
    else:
        external = extract_bioclim_at_pa_sites(
            args.test_env,
            args.test_pa,
            args.raster_dir,
            args.pa_bioclim_cache,
            args.source_crs,
        )
    _, test_pa = _load_matched_pa_sites(args.test_env, args.test_pa)
    if len(external) != len(test_pa):
        raise ValueError("BioClim PA cache and PA labels have different row counts")
    valid_external = external["BioClim_Valid"].to_numpy(dtype=bool)
    excluded_external = external.loc[~valid_external].copy()
    if len(excluded_external):
        excluded_external["Exclusion_Reason"] = "one_or_more_BioClim_values_invalid"
        atomic_write_csv(
            excluded_external[
                [
                    "Stable_Sample_ID",
                    "siteid",
                    "x",
                    "y",
                    "Longitude",
                    "Latitude",
                    "Exclusion_Reason",
                ]
            ],
            output_dir / "excluded_pa_sites.csv",
        )
        print(
            f"Excluding {len(excluded_external)} PA sites with invalid BioClim values; "
            "the same fixed site set is used for every species and model"
        )
    external = external.loc[valid_external].reset_index(drop=True)
    test_pa = test_pa.loc[valid_external].reset_index(drop=True)

    master = ensure_sample_identity(load_and_extract_data(args.base_dir, args.main_cache))
    available = sorted(master.loc[master["label"] == 1, "species_name"].astype(str).unique())
    selected_species = select_species(
        available, args.species, args.start_species, args.end_species
    )
    configuration = {
        "workflow": "external_pa_calibration",
        "main_cache": str(args.main_cache.resolve()),
        "pa_bioclim_cache": str(args.pa_bioclim_cache.resolve()),
        "test_pa": str(args.test_pa.resolve()),
        "raster_dir": str(args.raster_dir.resolve()),
        "selected_species": selected_species,
        "models": COMPARISON_MODELS,
        "training_inner_folds": args.inner_folds,
        "training_block_size_km": args.block_size_km,
        "thin_size_km": args.thin_size_km,
        "background_ratio": args.background_ratio,
        "epochs": args.epochs,
        "seed": args.seed,
        "gam_c": args.gam_c,
        "gam_knots": args.gam_knots,
        "calibration_method": "regularized logistic recalibration of logit score",
        "calibration_monotonicity": "slope constrained to be non-negative",
        "calibration_c": args.calibration_c,
        "calibration_folds": args.calibration_folds,
        "calibration_block_size_km": args.calibration_block_size_km,
        "calibration_class_weight": None,
        "pa_label_use": "post-hoc spatial calibration only; never underlying model fitting",
        "probability_reference": (
            "Jeffreys-smoothed training-fold PA prevalence with identical spatial folds"
        ),
        "probability_estimand": "recorded occurrence at Elith/NVS PA survey sites",
        "pa_sites_total": int(len(valid_external)),
        "pa_sites_evaluated": int(valid_external.sum()),
        "pa_sites_excluded_invalid_bioclim": int((~valid_external).sum()),
        "pa_site_exclusion_rule": (
            "exclude sites with any invalid Bio1-Bio19 value once, identically for "
            "all species and models; do not impute coastal or marine raster cells"
        ),
        "device": str(device),
    }
    freeze_or_validate_protocol(configuration, output_dir)
    atomic_write_json(configuration, output_dir / "run_configuration.json")
    history_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{selected_species[0]}_{selected_species[-1]}.json"
    atomic_write_json(configuration, output_dir / "command_history" / history_name)

    X_external = external[BIO_COLS].to_numpy(dtype=np.float32)
    external_groups = make_spatial_groups(
        external, args.calibration_block_size_km * 1000
    )
    neural_params = fixed_l_conformer_params(args.epochs)

    for index, species in enumerate(selected_species, start=1):
        if _species_checkpoint_complete(output_dir, species):
            print(f"[{index}/{len(selected_species)}] {species}: complete checkpoint exists, skipped")
            continue
        started = time.time()
        current = prepare_species_dataset(
            master,
            species,
            args.background_ratio,
            args.thin_size_km * 1000,
            args.seed,
        )
        X_train = current[BIO_COLS].to_numpy(dtype=np.float32)
        y_train = current["label"].to_numpy(dtype=int)
        train_groups = make_spatial_groups(current, args.block_size_km * 1000)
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
            train_groups,
            args.inner_folds,
            neural_params,
            device,
            args.seed,
            args.allow_stratified_inner_fallback,
            args.gam_c,
            args.gam_knots,
        )
        weights = select_three_model_weights(y_oof, rf_oof, lc_oof, gam_oof)
        oof_probabilities = model_probabilities(rf_oof, lc_oof, gam_oof, weights)

        fitted_tl = fit_tl(X_train, y_train, neural_params, device, args.seed)
        lc_external, rf_external = predict_tl_components(fitted_tl, X_external)
        fitted_gam = make_gam(args.seed, args.gam_c, args.gam_knots)
        gam_started = time.perf_counter()
        fitted_gam.fit(X_train, y_train)
        gam_runtime = oof_runtime["gam"] + (time.perf_counter() - gam_started)
        gam_external = predict_positive(fitted_gam, X_external)
        raw_probabilities = model_probabilities(
            rf_external, lc_external, gam_external, weights
        )
        tl_runtime = {
            component: oof_runtime[component] + fitted_tl["runtime_seconds"][component]
            for component in ("preprocessing", "l_conformer", "rf")
        }
        runtimes = component_runtime_by_model(tl_runtime, gam_runtime)
        settings = _model_settings(neural_params, weights, args.gam_c, args.gam_knots)

        observed = test_pa[species].to_numpy(dtype=int)
        raw_frame = external[
            ["Stable_Sample_ID", "siteid", "x", "y", "Longitude", "Latitude"]
        ].copy()
        raw_frame.insert(0, "Species", species)
        raw_frame["Observed"] = observed
        for model, values in raw_probabilities.items():
            raw_frame[model] = values

        metric_rows: list[dict[str, Any]] = []
        curve_rows: list[pd.DataFrame] = []
        coefficient_rows: list[pd.DataFrame] = []
        final_parameters: list[dict[str, Any]] = []
        calibrated_frame = raw_frame.copy()
        (
            prevalence_probability,
            prevalence_fold_ids,
            prevalence_parameters,
        ) = spatial_cross_fitted_prevalence(
            observed,
            external_groups,
            args.calibration_folds,
            args.seed,
        )
        calibrated_frame[f"{MODEL_PA_PREVALENCE}__Calibrated"] = prevalence_probability
        prevalence_metrics, prevalence_curve = probability_metrics(
            species,
            MODEL_PA_PREVALENCE,
            "Spatially_cross_fitted",
            observed,
            prevalence_probability,
        )
        prevalence_metrics["Runtime_Seconds"] = 0.0
        prevalence_metrics["Parameters_JSON"] = json.dumps(
            {"method": "Jeffreys-smoothed training-fold prevalence"}, sort_keys=True
        )
        metric_rows.append(prevalence_metrics)
        curve_rows.append(prevalence_curve)
        prevalence_parameters.insert(0, "Model", MODEL_PA_PREVALENCE)
        prevalence_parameters.insert(0, "Species", species)
        coefficient_rows.append(prevalence_parameters)
        common_fold_ids = prevalence_fold_ids
        for model, raw_score in raw_probabilities.items():
            calibrated, fold_ids, coefficients, final = spatial_cross_fitted_calibration(
                observed,
                raw_score,
                external_groups,
                args.calibration_folds,
                args.seed,
                args.calibration_c,
            )
            if not np.array_equal(common_fold_ids, fold_ids):
                raise RuntimeError("Models within a species received different calibration folds")
            calibrated_frame[f"{model}__Calibrated"] = calibrated
            raw_metrics, raw_curve = probability_metrics(
                species, model, "Raw_relative_score", observed, raw_score
            )
            calibrated_metrics, calibrated_curve = probability_metrics(
                species, model, "Spatially_cross_fitted", observed, calibrated
            )
            for row in (raw_metrics, calibrated_metrics):
                row["Runtime_Seconds"] = runtimes[model]
                row["Parameters_JSON"] = json.dumps(settings[model], sort_keys=True)
            metric_rows.extend([raw_metrics, calibrated_metrics])
            curve_rows.extend([raw_curve, calibrated_curve])
            coefficients.insert(0, "Model", model)
            coefficients.insert(0, "Species", species)
            coefficient_rows.append(coefficients)
            final_parameters.append({"Species": species, "Model": model, **final})
        calibrated_frame["Calibration_Fold"] = common_fold_ids

        checkpoint = output_dir / "checkpoints"
        _save_training_oof(
            current.reset_index(drop=True),
            oof_positions,
            inner_fold,
            y_oof,
            oof_probabilities,
            checkpoint / "training_oof" / f"{species}.parquet",
        )
        atomic_write_parquet(
            raw_frame, checkpoint / "raw_predictions" / f"{species}.parquet"
        )
        atomic_write_parquet(
            calibrated_frame,
            checkpoint / "calibrated_predictions" / f"{species}.parquet",
        )
        atomic_write_csv(
            pd.DataFrame(metric_rows),
            checkpoint / "calibration_metrics" / f"{species}.csv",
        )
        atomic_write_csv(
            pd.concat(curve_rows, ignore_index=True),
            checkpoint / "calibration_curves" / f"{species}.csv",
        )
        atomic_write_csv(
            pd.concat(coefficient_rows, ignore_index=True),
            checkpoint / "calibration_parameters" / f"{species}.csv",
        )
        atomic_write_csv(
            pd.DataFrame(final_parameters),
            checkpoint / "full_fit_calibrators" / f"{species}.csv",
        )
        print(
            f"[{index}/{len(selected_species)}] {species}: completed in "
            f"{(time.time() - started) / 60:.1f} min; PA prevalence={observed.mean():.4f}"
        )
    aggregate_calibration(output_dir, args.bootstrap_samples, args.seed)


def _bootstrap_model_summary(
    metrics: pd.DataFrame, samples: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (model, calibration), group in metrics.groupby(["Model", "Calibration"]):
        for metric in [*CALIBRATION_METRICS, "PR_AUC", "ROC_AUC"]:
            values = group[metric].dropna().to_numpy(dtype=float)
            indices = rng.integers(0, len(values), size=(samples, len(values)))
            means = values[indices].mean(axis=1)
            rows.append(
                {
                    "Model": model,
                    "Calibration": calibration,
                    "Metric": metric,
                    "N_Species": int(len(values)),
                    "Mean": float(values.mean()),
                    "SD": float(values.std(ddof=1)),
                    "CI95_Low": float(np.quantile(means, 0.025)),
                    "CI95_High": float(np.quantile(means, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def _paired_calibration_tests(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in COMPARISON_MODELS:
        current = metrics[metrics["Model"] == model]
        for metric in CALIBRATION_METRICS:
            wide = current.pivot(index="Species", columns="Calibration", values=metric).dropna()
            raw = wide["Raw_relative_score"]
            calibrated = wide["Spatially_cross_fitted"]
            difference = calibrated - raw
            if np.allclose(difference, 0.0):
                statistic, p_value = 0.0, 1.0
            else:
                statistic, p_value = stats.wilcoxon(
                    calibrated, raw, alternative="two-sided", zero_method="pratt"
                )
            rows.append(
                {
                    "Model": model,
                    "Metric": metric,
                    "Comparison": "Spatially_cross_fitted minus Raw_relative_score",
                    "N_Species": int(len(wide)),
                    "Mean_Difference": float(difference.mean()),
                    "Species_Improved": int((difference < 0).sum()),
                    "Species_Worsened": int((difference > 0).sum()),
                    "Wilcoxon_Statistic": float(statistic),
                    "P_Unadjusted": float(p_value),
                }
            )
    result = pd.DataFrame(rows)
    result["P_Holm"] = multipletests(result["P_Unadjusted"], method="holm")[1]
    return result


def _paired_model_tests(
    metrics: pd.DataFrame, bootstrap_samples: int, seed: int
) -> pd.DataFrame:
    """Compare B-RF-LCF with every comparator at the species level."""

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    metrics_to_compare = [*CALIBRATION_METRICS, "PR_AUC", "ROC_AUC"]
    for calibration in sorted(metrics["Calibration"].unique()):
        current = metrics[metrics["Calibration"] == calibration]
        for metric in metrics_to_compare:
            wide = current.pivot(index="Species", columns="Model", values=metric)
            if MODEL_BRFLCF not in wide:
                continue
            family_rows = []
            family_p_values = []
            lower_is_better = metric in CALIBRATION_METRICS
            for comparator in [*COMPARISON_MODELS, MODEL_PA_PREVALENCE]:
                if comparator == MODEL_BRFLCF or comparator not in wide:
                    continue
                paired = wide[[MODEL_BRFLCF, comparator]].dropna()
                if len(paired) < 2:
                    continue
                differences = (
                    paired[MODEL_BRFLCF] - paired[comparator]
                ).to_numpy(dtype=float)
                means = differences[
                    rng.integers(
                        0,
                        len(differences),
                        size=(bootstrap_samples, len(differences)),
                    )
                ].mean(axis=1)
                tolerance = 1e-12
                if lower_is_better:
                    wins = int((differences < -tolerance).sum())
                    losses = int((differences > tolerance).sum())
                else:
                    wins = int((differences > tolerance).sum())
                    losses = int((differences < -tolerance).sum())
                try:
                    statistic, p_value = stats.wilcoxon(
                        differences, alternative="two-sided", zero_method="pratt"
                    )
                except ValueError:
                    statistic, p_value = 0.0, 1.0
                family_rows.append(
                    {
                        "Calibration": calibration,
                        "Metric": metric,
                        "Comparison": f"{MODEL_BRFLCF} vs {comparator}",
                        "Preferred_Direction": "lower" if lower_is_better else "higher",
                        "N_Species": int(len(differences)),
                        "Mean_Difference": float(differences.mean()),
                        "Median_Difference": float(np.median(differences)),
                        "Mean_Difference_CI95_Low": float(np.quantile(means, 0.025)),
                        "Mean_Difference_CI95_High": float(np.quantile(means, 0.975)),
                        "B_RF_LCF_Wins": wins,
                        "Ties": int(len(differences) - wins - losses),
                        "B_RF_LCF_Losses": losses,
                        "Wilcoxon_Statistic": float(statistic),
                        "P_Unadjusted": float(p_value),
                    }
                )
                family_p_values.append(p_value)
            if family_rows:
                adjusted = multipletests(family_p_values, method="holm")[1]
                for row, p_holm in zip(family_rows, adjusted):
                    row["P_Holm"] = float(p_holm)
                    rows.append(row)
    return pd.DataFrame(rows)


def aggregate_calibration(output_dir: Path, bootstrap_samples: int, seed: int) -> None:
    checkpoint = output_dir / "checkpoints"
    metric_files = sorted((checkpoint / "calibration_metrics").glob("*.csv"))
    if not metric_files:
        return
    metrics = pd.concat([pd.read_csv(path) for path in metric_files], ignore_index=True)
    metrics = metrics.drop_duplicates(["Species", "Model", "Calibration"], keep="last")
    atomic_write_csv(metrics, output_dir / "calibration_species_results.csv")
    atomic_write_csv(
        _bootstrap_model_summary(metrics, bootstrap_samples, seed),
        output_dir / "calibration_model_summary_bootstrap.csv",
    )
    atomic_write_csv(
        _paired_calibration_tests(metrics),
        output_dir / "calibration_paired_tests.csv",
    )
    atomic_write_csv(
        _paired_model_tests(metrics, bootstrap_samples, seed),
        output_dir / "calibration_model_paired_tests.csv",
    )
    for name in [
        "calibration_curves",
        "calibration_parameters",
        "full_fit_calibrators",
    ]:
        files = sorted((checkpoint / name).glob("*.csv"))
        if files:
            atomic_write_csv(
                pd.concat([pd.read_csv(path) for path in files], ignore_index=True),
                output_dir / f"{name}.csv",
            )
    prediction_files = sorted((checkpoint / "calibrated_predictions").glob("*.parquet"))
    if prediction_files:
        atomic_write_parquet(
            pd.concat([pd.read_parquet(path) for path in prediction_files], ignore_index=True),
            output_dir / "pa_predictions_raw_and_calibrated.parquet",
        )
    atomic_write_json(
        {
            "completed_species": sorted(metrics["Species"].unique().tolist()),
            "completed_species_count": int(metrics["Species"].nunique()),
            "expected_species_count": 52,
            "complete": int(metrics["Species"].nunique()) == 52,
            "probability_wording": (
                "spatially cross-fitted probability of recorded occurrence at "
                "Elith/NVS PA survey sites; not latent occupancy probability"
            ),
        },
        output_dir / "completion_summary.json",
    )


def _post_json(url: str, parameters: dict[str, str], attempts: int = 4) -> dict[str, Any]:
    body = urllib.parse.urlencode(parameters).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, data=body, method="POST")
            request.add_header("User-Agent", "B-RF-LCF-calibration-context/1.0")
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"LCDB request failed after {attempts} attempts") from last_error


def _lcdb_context(name: str | None) -> str:
    if not name or pd.isna(name):
        return "Unclassified"
    if name in {"Indigenous Forest", "Broadleaved Indigenous Hardwoods"}:
        return "Indigenous forest"
    if name == "Exotic Forest":
        return "Exotic forest"
    if name == "Forest - Harvested":
        return "Harvested forest"
    woody_terms = ("Shrubland", "Scrub", "Fernland", "Manuka", "Kanuka", "Gorse", "Broom", "Hardwoods", "Mangrove")
    if any(term.lower() in name.lower() for term in woody_terms):
        return "Other woody cover"
    if name in {"Not land", "Lake or Pond", "River", "Estuarine Open Water"}:
        return "Aquatic or not land"
    return "Other terrestrial cover"


def fetch_lcdb_context(
    sites: pd.DataFrame,
    output_path: Path,
    batch_size: int = 500,
) -> pd.DataFrame:
    """Query public LCDB v6 polygons only at the independent PA site locations."""

    required = {"Stable_Sample_ID", "siteid", "x", "y"}
    missing = sorted(required.difference(sites.columns))
    if missing:
        raise ValueError(f"Sites are missing columns: {missing}")
    unique_sites = sites[list(required)].drop_duplicates("Stable_Sample_ID").reset_index(drop=True)
    transformer = Transformer.from_crs("EPSG:27200", "EPSG:2193", always_xy=True)
    nz_x, nz_y = transformer.transform(
        unique_sites["x"].to_numpy(dtype=float), unique_sites["y"].to_numpy(dtype=float)
    )
    unique_sites["NZTM_X"] = nz_x
    unique_sites["NZTM_Y"] = nz_y
    batch_dir = output_path.parent / "lcdb_query_checkpoints"
    result_batches = []
    query_url = f"{LCDB_FEATURE_URL}/query"
    for batch_index, start in enumerate(range(0, len(unique_sites), batch_size)):
        stop = min(start + batch_size, len(unique_sites))
        checkpoint_path = batch_dir / f"batch_{batch_index:04d}.csv"
        if checkpoint_path.exists():
            result_batches.append(pd.read_csv(checkpoint_path))
            continue
        batch = unique_sites.iloc[start:stop].copy()
        geometry = json.dumps(
            {
                "points": batch[["NZTM_X", "NZTM_Y"]].to_numpy(dtype=float).tolist(),
                "spatialReference": {"wkid": 2193},
            }
        )
        response = _post_json(
            query_url,
            {
                "where": "1=1",
                "geometry": geometry,
                "geometryType": "esriGeometryMultipoint",
                "inSR": "2193",
                "spatialRel": "esriSpatialRelIntersects",
                "outFields": "OBJECTID,Name_2023,Class_2023",
                "returnGeometry": "true",
                "outSR": "2193",
                "f": "geojson",
            },
        )
        features = response.get("features", [])
        geometries = [shape(feature["geometry"]) for feature in features]
        properties = [feature["properties"] for feature in features]
        names: list[str | None] = [None] * len(batch)
        classes: list[float] = [math.nan] * len(batch)
        object_ids: list[float] = [math.nan] * len(batch)
        if geometries:
            points = [Point(x, y) for x, y in batch[["NZTM_X", "NZTM_Y"]].to_numpy()]
            pairs = STRtree(geometries).query(points, predicate="intersects")
            for point_index, geometry_index in np.asarray(pairs).T:
                current_oid = object_ids[int(point_index)]
                candidate_oid = float(properties[int(geometry_index)]["OBJECTID"])
                if math.isnan(current_oid) or candidate_oid < current_oid:
                    item = properties[int(geometry_index)]
                    object_ids[int(point_index)] = candidate_oid
                    names[int(point_index)] = item.get("Name_2023")
                    classes[int(point_index)] = float(item.get("Class_2023"))
        batch["LCDB_OBJECTID"] = object_ids
        batch["LCDB_Class_2023"] = classes
        batch["LCDB_Name_2023"] = names
        batch["LCDB_Context"] = [_lcdb_context(name) for name in names]
        atomic_write_csv(batch, checkpoint_path)
        result_batches.append(batch)
        print(f"LCDB sites {start + 1}-{stop}/{len(unique_sites)} complete")
    result = pd.concat(result_batches, ignore_index=True).sort_values("siteid")
    atomic_write_csv(result, output_path)
    atomic_write_json(
        {
            "source_feature_service": LCDB_FEATURE_URL,
            "source_item_id": LCDB_ITEM_ID,
            "source_product": "New Zealand Land Cover Database v6.0",
            "source_release": "October 2025; 2023/24 nominal land cover",
            "service_note": "Public Living Atlas derivative; simplified with 15 m tolerance",
            "license": "Source data CC BY 4.0; service terms also apply",
            "rows": int(len(result)),
            "unclassified": int((result["LCDB_Context"] == "Unclassified").sum()),
        },
        output_path.with_suffix(".metadata.json"),
    )
    return result


def forest_context_report(
    prediction_path: Path,
    lcdb_path: Path,
    output_dir: Path,
) -> None:
    predictions = pd.read_parquet(prediction_path)
    if lcdb_path.exists():
        lcdb = pd.read_csv(lcdb_path)
    else:
        lcdb = fetch_lcdb_context(predictions, lcdb_path)
    merged = predictions.merge(
        lcdb[["Stable_Sample_ID", "LCDB_Class_2023", "LCDB_Name_2023", "LCDB_Context"]],
        on="Stable_Sample_ID",
        how="left",
        validate="many_to_one",
    )
    rows = []
    for (species, context), frame in merged.groupby(["Species", "LCDB_Context"], dropna=False):
        observed = frame["Observed"].to_numpy(dtype=int)
        report_models = list(COMPARISON_MODELS)
        if f"{MODEL_PA_PREVALENCE}__Calibrated" in frame:
            report_models.append(MODEL_PA_PREVALENCE)
        for model in report_models:
            states = [("Spatially_cross_fitted", f"{model}__Calibrated")]
            if model != MODEL_PA_PREVALENCE:
                states.insert(0, ("Raw_relative_score", model))
            for calibration, column in states:
                probability = np.clip(frame[column].to_numpy(dtype=float), 1e-7, 1 - 1e-7)
                ece, _ = equal_count_calibration_curve(observed, probability)
                both_classes = len(np.unique(observed)) == 2
                rows.append(
                    {
                        "Species": species,
                        "LCDB_Context": context,
                        "Model": model,
                        "Calibration": calibration,
                        "N": int(len(frame)),
                        "N_Presence": int(observed.sum()),
                        "Prevalence": float(observed.mean()),
                        "Brier_Score": float(brier_score_loss(observed, probability)),
                        "Log_Loss": float(log_loss(observed, probability, labels=[0, 1])),
                        "ECE": ece,
                        "PR_AUC": (
                            float(average_precision_score(observed, probability))
                            if both_classes
                            else math.nan
                        ),
                        "ROC_AUC": (
                            float(roc_auc_score(observed, probability))
                            if both_classes
                            else math.nan
                        ),
                    }
                )
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(pd.DataFrame(rows), output_dir / "forest_context_species_results.csv")
    atomic_write_csv(
        merged[
            [
                "Species",
                "Stable_Sample_ID",
                "siteid",
                "Observed",
                "LCDB_Class_2023",
                "LCDB_Name_2023",
                "LCDB_Context",
            ]
        ],
        output_dir / "forest_context_assignments.csv",
    )
    atomic_write_json(
        {
            "interpretation": (
                "LCDB is landscape context, not a taxon-distribution baseline. "
                "Anonymous taxa prevent species-specific forestry prescriptions."
            ),
            "temporal_limitation": (
                "LCDB 2023/24 land cover may not match the collection year of every "
                "historical occurrence or PA record."
            ),
            "prediction_path": str(prediction_path.resolve()),
            "lcdb_path": str(lcdb_path.resolve()),
        },
        output_dir / "forest_context_protocol.json",
    )


def preflight(args: argparse.Namespace) -> None:
    test_env, test_pa = _load_matched_pa_sites(args.test_env, args.test_pa)
    main = pd.read_parquet(args.main_cache)
    missing_rasters = [name for name in BIO_COLS if not (args.raster_dir / name).exists()]
    species = [column for column in test_pa.columns if column.startswith("nz")]
    payload = {
        "status": "ok" if not missing_rasters and len(species) == 52 else "failed",
        "main_rows": int(len(main)),
        "main_missing_bioclim": sorted(set(BIO_COLS).difference(main.columns)),
        "pa_sites": int(len(test_env)),
        "pa_species": int(len(species)),
        "missing_rasters": missing_rasters,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "planned_estimand": "recorded occurrence at independent PA survey sites",
    }
    atomic_write_json(payload, args.output_path)
    print(json.dumps(payload, indent=2))
    if payload["status"] != "ok" or payload["main_missing_bioclim"]:
        raise SystemExit(2)


def _add_calibration_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--main-cache", type=Path, required=True)
    parser.add_argument("--test-env", type=Path, required=True)
    parser.add_argument("--test-pa", type=Path, required=True)
    parser.add_argument("--raster-dir", type=Path, required=True)
    parser.add_argument("--pa-bioclim-cache", type=Path, required=True)
    parser.add_argument("--source-crs", default="EPSG:27200")
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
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
    parser.add_argument("--calibration-c", type=float, default=1.0)
    parser.add_argument("--calibration-folds", type=int, default=5)
    parser.add_argument("--calibration-block-size-km", type=float, default=100.0)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument(
        "--allow-stratified-inner-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check = subparsers.add_parser("preflight")
    check.add_argument("--main-cache", type=Path, required=True)
    check.add_argument("--test-env", type=Path, required=True)
    check.add_argument("--test-pa", type=Path, required=True)
    check.add_argument("--raster-dir", type=Path, required=True)
    check.add_argument("--output-path", type=Path, required=True)
    prepare = subparsers.add_parser("prepare-bioclim")
    prepare.add_argument("--test-env", type=Path, required=True)
    prepare.add_argument("--test-pa", type=Path, required=True)
    prepare.add_argument("--raster-dir", type=Path, required=True)
    prepare.add_argument("--output-path", type=Path, required=True)
    prepare.add_argument("--source-crs", default="EPSG:27200")
    calibration = subparsers.add_parser("calibrate")
    _add_calibration_arguments(calibration)
    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--output-dir", type=Path, required=True)
    aggregate.add_argument("--bootstrap-samples", type=int, default=5000)
    aggregate.add_argument("--seed", type=int, default=142)
    lcdb = subparsers.add_parser("lcdb")
    lcdb.add_argument("--prediction-path", type=Path, required=True)
    lcdb.add_argument("--output-path", type=Path, required=True)
    forest = subparsers.add_parser("forest-report")
    forest.add_argument("--prediction-path", type=Path, required=True)
    forest.add_argument("--lcdb-path", type=Path, required=True)
    forest.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "preflight":
        preflight(args)
    elif args.command == "prepare-bioclim":
        extract_bioclim_at_pa_sites(
            args.test_env,
            args.test_pa,
            args.raster_dir,
            args.output_path,
            args.source_crs,
        )
    elif args.command == "calibrate":
        run_bioclim_pa_calibration(args)
    elif args.command == "aggregate":
        aggregate_calibration(args.output_dir, args.bootstrap_samples, args.seed)
    elif args.command == "lcdb":
        predictions = pd.read_parquet(args.prediction_path)
        fetch_lcdb_context(predictions, args.output_path)
    elif args.command == "forest-report":
        forest_context_report(args.prediction_path, args.lcdb_path, args.output_dir)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
