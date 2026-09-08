"""Recalculate and integrity-check the Elith-13 benchmark outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

from brflcf.comparative_experiments import (
    MODEL_BRFLCF,
    MODEL_FULL_EQUAL,
    MODEL_FULL_WEIGHTED,
    MODEL_GAM,
    MODEL_LC,
    MODEL_RF,
    COMPARISON_MODELS,
)


def maximum_absolute_error(actual: float, expected: float) -> float:
    return float(abs(float(actual) - float(expected)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--test-env", type=Path, required=True)
    parser.add_argument("--test-pa", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    metrics_dir = args.result_dir / "checkpoints" / "metrics"
    predictions_dir = args.result_dir / "checkpoints" / "predictions"
    oof_dir = args.result_dir / "checkpoints" / "training_oof"
    metric_files = sorted(metrics_dir.glob("*.csv"))
    prediction_files = sorted(predictions_dir.glob("*.parquet"))
    oof_files = sorted(oof_dir.glob("*.parquet"))
    stems = {
        "metrics": {path.stem for path in metric_files},
        "predictions": {path.stem for path in prediction_files},
        "training_oof": {path.stem for path in oof_files},
    }

    test_env = pd.read_csv(args.test_env)
    test_pa = pd.read_csv(args.test_pa)
    max_errors = {
        "brflcf_formula": 0.0,
        "equal_formula": 0.0,
        "weighted_formula": 0.0,
        "pr_auc": 0.0,
        "roc_auc": 0.0,
        "brier": 0.0,
        "log_loss": 0.0,
        "tss": 0.0,
        "f1": 0.0,
    }
    duplicate_prediction_keys = 0
    duplicate_oof_keys = 0
    nonfinite_probabilities = 0
    out_of_range_probabilities = 0
    site_order_mismatches = 0
    coordinate_mismatches = 0
    label_mismatches = 0
    oof_formula_mismatches = 0
    rows_checked = 0
    oof_rows_checked = 0

    for metrics_path in metric_files:
        species = metrics_path.stem
        metrics = pd.read_csv(metrics_path).set_index("Model")
        predictions = pd.read_parquet(predictions_dir / f"{species}.parquet")
        oof = pd.read_parquet(oof_dir / f"{species}.parquet")
        rows_checked += len(predictions)
        oof_rows_checked += len(oof)

        duplicate_prediction_keys += int(
            predictions.duplicated(["Species", "Stable_Sample_ID"]).sum()
        )
        duplicate_oof_keys += int(oof.duplicated(["Stable_Sample_ID", "Inner_Fold"]).sum())
        site_order_mismatches += int(
            not predictions["siteid"].reset_index(drop=True).equals(
                test_env["siteid"].reset_index(drop=True)
            )
        )
        coordinate_mismatches += int(
            not np.allclose(predictions[["x", "y"]], test_env[["x", "y"]])
        )
        label_mismatches += int(
            not np.array_equal(
                predictions["Observed"].to_numpy(dtype=int),
                test_pa[species].to_numpy(dtype=int),
            )
        )

        for frame in (predictions, oof):
            values = frame[COMPARISON_MODELS].to_numpy(dtype=float)
            nonfinite_probabilities += int((~np.isfinite(values)).sum())
            out_of_range_probabilities += int(((values < 0) | (values > 1)).sum())

        for frame in (predictions, oof):
            rf = frame[MODEL_RF].to_numpy(dtype=float)
            lc = frame[MODEL_LC].to_numpy(dtype=float)
            gam = frame[MODEL_GAM].to_numpy(dtype=float)
            max_errors["brflcf_formula"] = max(
                max_errors["brflcf_formula"],
                float(np.max(np.abs(frame[MODEL_BRFLCF] - (rf + lc) / 2))),
            )
            max_errors["equal_formula"] = max(
                max_errors["equal_formula"],
                float(np.max(np.abs(frame[MODEL_FULL_EQUAL] - (rf + lc + gam) / 3))),
            )

        weighted_settings = json.loads(metrics.loc[MODEL_FULL_WEIGHTED, "Parameters_JSON"])
        weights = weighted_settings["weights"]
        for frame in (predictions, oof):
            expected_weighted = (
                weights["rf"] * frame[MODEL_RF]
                + weights["lc"] * frame[MODEL_LC]
                + weights["gam"] * frame[MODEL_GAM]
            )
            weighted_error = float(
                np.max(np.abs(frame[MODEL_FULL_WEIGHTED] - expected_weighted))
            )
            max_errors["weighted_formula"] = max(
                max_errors["weighted_formula"], weighted_error
            )
            oof_formula_mismatches += int(weighted_error > 1e-12)

        observed = predictions["Observed"].to_numpy(dtype=int)
        for model in COMPARISON_MODELS:
            probability = predictions[model].to_numpy(dtype=float)
            threshold = float(metrics.loc[model, "Threshold"])
            predicted = (probability >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(observed, predicted, labels=[0, 1]).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
            specificity = tn / (tn + fp) if (tn + fp) else 0.0
            recalculated = {
                "pr_auc": average_precision_score(observed, probability),
                "roc_auc": roc_auc_score(observed, probability),
                "brier": brier_score_loss(observed, probability),
                "log_loss": log_loss(
                    observed, np.clip(probability, 1e-7, 1 - 1e-7), labels=[0, 1]
                ),
                "tss": sensitivity + specificity - 1,
                "f1": f1_score(observed, predicted, zero_division=0),
            }
            stored = {
                "pr_auc": metrics.loc[model, "PR_AUC"],
                "roc_auc": metrics.loc[model, "ROC_AUC"],
                "brier": metrics.loc[model, "Brier_Score"],
                "log_loss": metrics.loc[model, "Log_Loss"],
                "tss": metrics.loc[model, "TSS"],
                "f1": metrics.loc[model, "F1"],
            }
            for name in recalculated:
                max_errors[name] = max(
                    max_errors[name],
                    maximum_absolute_error(recalculated[name], stored[name]),
                )

    species_results = pd.read_csv(args.result_dir / "external_species_results.csv")
    checkpoint_metrics = pd.concat(
        [pd.read_csv(path) for path in metric_files], ignore_index=True
    ).sort_values(["Species", "Model"]).reset_index(drop=True)
    species_results_sorted = species_results.sort_values(["Species", "Model"]).reset_index(
        drop=True
    )
    aggregate_metric_columns = [
        "PR_AUC",
        "ROC_AUC",
        "TSS",
        "F1",
        "Brier_Score",
        "Log_Loss",
    ]
    aggregate_max_error = float(
        np.max(
            np.abs(
                checkpoint_metrics[aggregate_metric_columns].to_numpy(dtype=float)
                - species_results_sorted[aggregate_metric_columns].to_numpy(dtype=float)
            )
        )
    )

    payload = {
        "status": "pass",
        "checkpoint_counts": {name: len(values) for name, values in stems.items()},
        "checkpoint_stems_identical": bool(
            stems["metrics"] == stems["predictions"] == stems["training_oof"]
        ),
        "species_count": int(len(metric_files)),
        "prediction_rows_checked": int(rows_checked),
        "training_oof_rows_checked": int(oof_rows_checked),
        "duplicate_prediction_keys": int(duplicate_prediction_keys),
        "duplicate_oof_keys": int(duplicate_oof_keys),
        "nonfinite_probabilities": int(nonfinite_probabilities),
        "out_of_range_probabilities": int(out_of_range_probabilities),
        "site_order_mismatches": int(site_order_mismatches),
        "coordinate_mismatches": int(coordinate_mismatches),
        "label_mismatches": int(label_mismatches),
        "oof_formula_mismatches": int(oof_formula_mismatches),
        "maximum_absolute_errors": max_errors,
        "aggregate_checkpoint_max_error": aggregate_max_error,
    }
    failure_checks = [
        not payload["checkpoint_stems_identical"],
        payload["species_count"] != 52,
        duplicate_prediction_keys > 0,
        duplicate_oof_keys > 0,
        nonfinite_probabilities > 0,
        out_of_range_probabilities > 0,
        site_order_mismatches > 0,
        coordinate_mismatches > 0,
        label_mismatches > 0,
        oof_formula_mismatches > 0,
        max(max_errors.values()) > 1e-7,
        aggregate_max_error > 1e-12,
    ]
    if any(failure_checks):
        payload["status"] = "fail"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
