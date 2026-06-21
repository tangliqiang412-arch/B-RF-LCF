"""B-RF-LCF spatial cross-validation experiment.

The experiment fits one Random Forest and one L-Conformer branch per inner and
outer fold. The reported final model, B-RF-LCF, uses fixed 0.5/0.5 late fusion.
Classification thresholds are selected from outer-training out-of-fold
predictions only.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

from brflcf.experiment import (
    BIO_COLS,
    append_record,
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


MODEL_RF = "RF"
MODEL_LC = "L-Conformer"
MODEL_FINAL = "B-RF-LCF"
MODEL_BOUNDED_BLEND = "Bounded RF-LCF"
MODEL_RESIDUAL = "RF-Residual-L-Conformer"
MODELS = [MODEL_RF, MODEL_LC, MODEL_FINAL, MODEL_BOUNDED_BLEND, MODEL_RESIDUAL]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("output_b_rf_lcf"))
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=2)
    parser.add_argument("--block-size-km", type=float, default=100.0)
    parser.add_argument("--thin-size-km", type=float, default=1.0)
    parser.add_argument("--background-ratio", type=int, default=10)
    parser.add_argument("--background-repeats", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--species-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save outer-test probabilities for calibration and error analysis.",
    )
    parser.add_argument(
        "--allow-stratified-inner-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def resolve_settings(args: argparse.Namespace) -> argparse.Namespace:
    if args.quick:
        args.outer_folds = min(args.outer_folds, 3)
        args.inner_folds = min(args.inner_folds, 2)
        args.epochs = min(args.epochs, 3)
        args.species_limit = args.species_limit or 2
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


def fixed_l_conformer_params(epochs: int) -> dict[str, Any]:
    """Prespecified lightweight configuration; no outer-test-guided tuning."""

    return {
        "embed_dim": 32,
        "nhead": 4,
        "num_layers": 1,
        "dropout": 0.30,
        "gamma": 2.0,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "batch_size": 64,
        "epochs": int(epochs),
    }


def uncertainty_gate(rf_probability: np.ndarray, exponent: float) -> np.ndarray:
    """Return a deterministic gate that is highest near the RF decision boundary."""

    uncertainty = 1.0 - 2.0 * np.abs(np.asarray(rf_probability) - 0.5)
    return np.clip(uncertainty, 0.0, 1.0) ** float(exponent)


def residual_probability(
    rf_probability: np.ndarray,
    l_conformer_probability: np.ndarray,
    correction_weight: float,
    gate_exponent: float,
) -> np.ndarray:
    """Apply a bounded L-Conformer correction to the RF probability."""

    rf_probability = np.asarray(rf_probability, dtype=float)
    l_conformer_probability = np.asarray(l_conformer_probability, dtype=float)
    gate = uncertainty_gate(rf_probability, gate_exponent)
    correction = correction_weight * gate * (l_conformer_probability - rf_probability)
    return np.clip(rf_probability + correction, 0.0, 1.0)


def probability_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    threshold = select_threshold(y, probability)
    predictions = probability >= threshold
    positives = y == 1
    negatives = y == 0
    sensitivity = float(np.mean(predictions[positives])) if np.any(positives) else 0.0
    specificity = float(np.mean(~predictions[negatives])) if np.any(negatives) else 0.0
    return {
        "PR_AUC": float(average_precision_score(y, probability)),
        "ROC_AUC": float(roc_auc_score(y, probability)),
        "TSS": sensitivity + specificity - 1.0,
        "F1": float(f1_score(y, predictions, zero_division=0)),
        "Threshold": threshold,
    }


def composite_score(metrics: dict[str, float]) -> float:
    return (
        0.50 * metrics["PR_AUC"]
        + 0.30 * metrics["ROC_AUC"]
        + 0.10 * metrics["TSS"]
        + 0.10 * metrics["F1"]
    )


def satisfies_noninferiority(
    candidate: dict[str, float],
    reference: dict[str, float],
    auc_margin: float = 0.002,
    tss_margin: float = 0.01,
) -> bool:
    return (
        candidate["PR_AUC"] >= reference["PR_AUC"] - auc_margin
        and candidate["ROC_AUC"] >= reference["ROC_AUC"] - auc_margin
        and candidate["TSS"] >= reference["TSS"] - tss_margin
    )


def select_residual_configuration(
    y: np.ndarray,
    rf_probability: np.ndarray,
    l_conformer_probability: np.ndarray,
    minimum_gain: float = 0.001,
) -> dict[str, Any]:
    """Choose the residual correction using training-only OOF predictions."""

    rf_metrics = probability_metrics(y, rf_probability)
    rf_score = composite_score(rf_metrics)
    best = {
        "correction_weight": 0.0,
        "gate_exponent": 1.0,
        "metrics": rf_metrics,
        "score": rf_score,
        "fallback_to_rf": True,
    }
    for gate_exponent in (0.5, 1.0, 2.0):
        for correction_weight in np.linspace(0.05, 0.50, 10):
            probability = residual_probability(
                rf_probability,
                l_conformer_probability,
                float(correction_weight),
                gate_exponent,
            )
            metrics = probability_metrics(y, probability)
            score = composite_score(metrics)
            if satisfies_noninferiority(metrics, rf_metrics) and score > best["score"]:
                best = {
                    "correction_weight": float(correction_weight),
                    "gate_exponent": float(gate_exponent),
                    "metrics": metrics,
                    "score": score,
                    "fallback_to_rf": False,
                }
    if best["score"] < rf_score + minimum_gain:
        best = {
            "correction_weight": 0.0,
            "gate_exponent": 1.0,
            "metrics": rf_metrics,
            "score": rf_score,
            "fallback_to_rf": True,
        }
    return best


def select_bounded_blend(
    y: np.ndarray,
    rf_probability: np.ndarray,
    l_conformer_probability: np.ndarray,
) -> dict[str, Any]:
    """Select a conservative global blend for the no-gate ablation."""

    rf_metrics = probability_metrics(y, rf_probability)
    best_weight = 0.0
    best_metrics = rf_metrics
    best_score = composite_score(rf_metrics)
    for weight in np.linspace(0.05, 0.30, 6):
        probability = (1.0 - weight) * rf_probability + weight * l_conformer_probability
        metrics = probability_metrics(y, probability)
        score = composite_score(metrics)
        if satisfies_noninferiority(metrics, rf_metrics) and score > best_score:
            best_weight = float(weight)
            best_metrics = metrics
            best_score = score
    return {"weight": best_weight, "metrics": best_metrics, "score": best_score}


def equal_weight_blend(
    rf_probability: np.ndarray, l_conformer_probability: np.ndarray
) -> np.ndarray:
    """Return the fixed B-RF-LCF probability used as the final model."""

    return 0.5 * np.asarray(rf_probability) + 0.5 * np.asarray(l_conformer_probability)


def component_oof_probabilities(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    inner_folds: int,
    params: dict[str, Any],
    device: torch.device,
    seed: int,
    allow_stratified_fallback: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    splits = valid_inner_splits(
        X, y, groups, inner_folds, seed, allow_stratified_fallback
    )
    neural = np.full(len(y), np.nan, dtype=float)
    rf = np.full(len(y), np.nan, dtype=float)
    for fold, (train_idx, val_idx) in enumerate(splits):
        fitted = fit_tl(X[train_idx], y[train_idx], params, device, seed + fold)
        neural[val_idx], rf[val_idx] = predict_tl_components(fitted, X[val_idx])
    valid = np.isfinite(neural) & np.isfinite(rf)
    return y[valid], neural[valid], rf[valid]


def summarize_results(fold_csv: Path, output_dir: Path) -> None:
    folds = pd.read_csv(fold_csv, encoding="utf-8-sig")
    metrics = [
        "ROC_AUC",
        "COR",
        "Accuracy",
        "PR_AUC",
        "TSS",
        "F1",
        "Threshold",
        "Sensitivity",
        "Specificity",
        "Runtime_Seconds",
    ]
    species = folds.groupby(["Species", "Model"], as_index=False)[metrics].mean()
    species.to_csv(
        output_dir / "species_level_results.csv", index=False, encoding="utf-8-sig"
    )
    species.groupby("Model")[metrics].agg(["mean", "std"]).to_csv(
        output_dir / "model_summary.csv", encoding="utf-8-sig"
    )

    records: list[dict[str, Any]] = []
    for metric in ["PR_AUC", "ROC_AUC", "TSS", "F1"]:
        wide = species.pivot(index="Species", columns="Model", values=metric).dropna()
        if len(wide) < 2 or MODEL_FINAL not in wide:
            continue
        if wide.shape[1] >= 3:
            statistic, p_value = stats.friedmanchisquare(
                *(wide[column].to_numpy() for column in wide.columns)
            )
            records.append(
                {
                    "Metric": metric,
                    "Test": "Friedman",
                    "Comparison": "All variants",
                    "N_Species": len(wide),
                    "Statistic": statistic,
                    "P_Unadjusted": p_value,
                    "P_Holm": np.nan,
                    "Mean_Difference": np.nan,
                }
            )
        pairs = []
        for comparison in wide.columns:
            if comparison == MODEL_FINAL:
                continue
            try:
                statistic, p_value = stats.wilcoxon(
                    wide[MODEL_FINAL],
                    wide[comparison],
                    alternative="greater",
                    zero_method="pratt",
                )
            except ValueError:
                statistic, p_value = 0.0, 1.0
            pairs.append(
                {
                    "Metric": metric,
                    "Test": "Paired Wilcoxon (final > comparison)",
                    "Comparison": f"{MODEL_FINAL} vs {comparison}",
                    "N_Species": len(wide),
                    "Statistic": statistic,
                    "P_Unadjusted": p_value,
                    "Mean_Difference": float(
                        (wide[MODEL_FINAL] - wide[comparison]).mean()
                    ),
                }
            )
        adjusted = multipletests(
            [record["P_Unadjusted"] for record in pairs], method="holm"
        )[1]
        for record, p_holm in zip(pairs, adjusted):
            record["P_Holm"] = p_holm
            records.append(record)
    pd.DataFrame(records).to_csv(
        output_dir / "paired_statistics.csv", index=False, encoding="utf-8-sig"
    )


def run_experiment(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    cache_path = args.cache_path or args.output_dir / "environmental_samples.parquet"
    master = load_and_extract_data(args.base_dir, cache_path)
    species_names = sorted(
        master.loc[master["label"] == 1, "species_name"].astype(str).unique()
    )
    if args.species_limit:
        species_names = species_names[: args.species_limit]

    fold_csv = args.output_dir / "outer_fold_results.csv"
    prediction_csv = args.output_dir / "outer_test_predictions.csv"
    if args.overwrite and fold_csv.exists():
        fold_csv.unlink()
    if args.overwrite and prediction_csv.exists():
        prediction_csv.unlink()
    completed: set[tuple[str, int, int, str]] = set()
    if fold_csv.exists():
        existing = pd.read_csv(fold_csv, encoding="utf-8-sig")
        completed = set(
            zip(
                existing["Species"],
                existing["Background_Repeat"],
                existing["Outer_Fold"],
                existing["Model"],
            )
        )

    params = fixed_l_conformer_params(args.epochs)
    for species_index, species_name in enumerate(species_names, start=1):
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
                outer_splits = valid_grouped_splits(
                    X, y, groups, args.outer_folds, repeat_seed
                )
            except ValueError as exc:
                warnings.warn(f"{species_name} repeat {repeat}: {exc}")
                continue
            print(
                f"[{species_index}/{len(species_names)}] {species_name}, "
                f"presence={np.sum(y == 1)}, background={np.sum(y == 0)}, "
                f"folds={len(outer_splits)}"
            )

            for outer_fold, (train_idx, test_idx) in enumerate(outer_splits):
                if all(
                    (species_name, repeat, outer_fold, model) in completed
                    for model in MODELS
                ):
                    continue
                start = time.time()
                X_train, y_train = X[train_idx], y[train_idx]
                X_test, y_test = X[test_idx], y[test_idx]
                try:
                    y_oof, lc_oof, rf_oof = component_oof_probabilities(
                        X_train,
                        y_train,
                        groups[train_idx],
                        args.inner_folds,
                        params,
                        device,
                        repeat_seed + outer_fold * 100,
                        args.allow_stratified_inner_fallback,
                    )
                    balanced_oof = equal_weight_blend(rf_oof, lc_oof)
                    balanced_metrics = probability_metrics(y_oof, balanced_oof)
                    blend = select_bounded_blend(y_oof, rf_oof, lc_oof)
                    residual = select_residual_configuration(y_oof, rf_oof, lc_oof)

                    fitted = fit_tl(
                        X_train, y_train, params, device, repeat_seed + outer_fold
                    )
                    lc_test, rf_test = predict_tl_components(fitted, X_test)
                    balanced_test = equal_weight_blend(rf_test, lc_test)
                    bounded_blend_test = (
                        (1.0 - blend["weight"]) * rf_test
                        + blend["weight"] * lc_test
                    )
                    residual_test = residual_probability(
                        rf_test,
                        lc_test,
                        residual["correction_weight"],
                        residual["gate_exponent"],
                    )
                    probabilities = {
                        MODEL_RF: rf_test,
                        MODEL_LC: lc_test,
                        MODEL_FINAL: balanced_test,
                        MODEL_BOUNDED_BLEND: bounded_blend_test,
                        MODEL_RESIDUAL: residual_test,
                    }
                    thresholds = {
                        MODEL_RF: select_threshold(y_oof, rf_oof),
                        MODEL_LC: select_threshold(y_oof, lc_oof),
                        MODEL_FINAL: balanced_metrics["Threshold"],
                        MODEL_BOUNDED_BLEND: blend["metrics"]["Threshold"],
                        MODEL_RESIDUAL: residual["metrics"]["Threshold"],
                    }
                    settings = {
                        MODEL_RF: {"branch": "RF", **params},
                        MODEL_LC: {"branch": "L-Conformer", **params},
                        MODEL_FINAL: {
                            "blend_weight": 0.5,
                            "fusion_rule": "fixed_equal_weight",
                            **params,
                        },
                        MODEL_BOUNDED_BLEND: {"blend_weight": blend["weight"], **params},
                        MODEL_RESIDUAL: {
                            "correction_weight": residual["correction_weight"],
                            "gate_exponent": residual["gate_exponent"],
                            "fallback_to_rf": residual["fallback_to_rf"],
                            "selection_score": residual["score"],
                            **params,
                        },
                    }
                    runtime = time.time() - start
                    for model in MODELS:
                        key = (species_name, repeat, outer_fold, model)
                        if key in completed:
                            continue
                        metrics = evaluate_test_fold(
                            species_name,
                            repeat,
                            outer_fold,
                            model,
                            y_train,
                            y_test,
                            probabilities[model],
                            thresholds[model],
                            runtime,
                            settings[model],
                        )
                        append_record(fold_csv, asdict(metrics))
                        completed.add(key)
                    if args.save_predictions:
                        prediction_frame = pd.DataFrame(
                            {
                                "Species": species_name,
                                "Background_Repeat": repeat,
                                "Outer_Fold": outer_fold,
                                "Sample_Index": test_idx,
                                "Observed": y_test,
                                MODEL_RF: rf_test,
                                MODEL_LC: lc_test,
                                MODEL_FINAL: balanced_test,
                                MODEL_BOUNDED_BLEND: bounded_blend_test,
                                MODEL_RESIDUAL: residual_test,
                            }
                        )
                        prediction_frame.to_csv(
                            prediction_csv,
                            mode="a" if prediction_csv.exists() else "w",
                            header=not prediction_csv.exists(),
                            index=False,
                            encoding="utf-8-sig",
                        )
                    print(
                        f"  fold={outer_fold} B-RF-LCF PR-AUC="
                        f"{average_precision_score(y_test, balanced_test):.3f}, "
                        f"bounded_weight={blend['weight']:.2f}, "
                        f"runtime={runtime:.1f}s"
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Failed: species={species_name}, repeat={repeat}, "
                        f"fold={outer_fold}: {exc}"
                    )
    return fold_csv


def main() -> None:
    args = resolve_settings(parse_args())
    with open(args.output_dir / "run_configuration.json", "w", encoding="utf-8") as file:
        json.dump(vars(args), file, default=str, ensure_ascii=False, indent=2)
    fold_csv = run_experiment(args)
    if fold_csv.exists():
        summarize_results(fold_csv, args.output_dir)
        print(f"Completed. Results: {args.output_dir}")


if __name__ == "__main__":
    main()
