"""Calibration and protocol-sensitivity reports for the final fusion model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests
from scipy import stats

FINAL_MODEL = "B-RF-LCF"
RF_MODEL = "RF"
METRICS = ["PR_AUC", "ROC_AUC", "TSS", "F1"]
PRACTICAL_EQUIVALENCE_MARGINS = {
    "PR_AUC": 0.02,
    "ROC_AUC": 0.02,
    "TSS": 0.03,
    "F1": 0.03,
}


def expected_calibration_error(
    observed: np.ndarray, probability: np.ndarray, bins: int = 10
) -> tuple[float, pd.DataFrame]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    records = []
    ece = 0.0
    for index in range(bins):
        selected = indices == index
        if not np.any(selected):
            continue
        mean_probability = float(np.mean(probability[selected]))
        observed_rate = float(np.mean(observed[selected]))
        fraction = float(np.mean(selected))
        ece += fraction * abs(mean_probability - observed_rate)
        records.append(
            {
                "Bin": index + 1,
                "N": int(np.sum(selected)),
                "Mean_Probability": mean_probability,
                "Observed_Rate": observed_rate,
                "Absolute_Gap": abs(mean_probability - observed_rate),
            }
        )
    return ece, pd.DataFrame(records)


def calibration_report(prediction_csv: Path, output_dir: Path, bins: int = 10) -> None:
    predictions = pd.read_csv(prediction_csv, encoding="utf-8-sig")
    models = [model for model in [RF_MODEL, FINAL_MODEL] if model in predictions]
    if len(models) != 2:
        raise ValueError(f"Prediction file must contain {RF_MODEL} and {FINAL_MODEL}.")
    species_rows = []
    curve_rows = []
    for (species, model), frame in (
        predictions.melt(
            id_vars=["Species", "Background_Repeat", "Outer_Fold", "Sample_Index", "Observed"],
            value_vars=models,
            var_name="Model",
            value_name="Probability",
        ).groupby(["Species", "Model"])
    ):
        observed = frame["Observed"].to_numpy(dtype=int)
        probability = np.clip(frame["Probability"].to_numpy(dtype=float), 1e-7, 1 - 1e-7)
        ece, curve = expected_calibration_error(observed, probability, bins)
        species_rows.append(
            {
                "Species": species,
                "Model": model,
                "N": len(frame),
                "Brier": brier_score_loss(observed, probability),
                "Log_Loss": log_loss(observed, probability, labels=[0, 1]),
                "ECE": ece,
            }
        )
        curve.insert(0, "Model", model)
        curve.insert(0, "Species", species)
        curve_rows.append(curve)
    species_frame = pd.DataFrame(species_rows)
    species_frame.to_csv(
        output_dir / "calibration_species_results.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(curve_rows, ignore_index=True).to_csv(
        output_dir / "calibration_curves.csv", index=False, encoding="utf-8-sig"
    )
    summary = species_frame.groupby("Model")[["Brier", "Log_Loss", "ECE"]].agg(
        ["mean", "std"]
    )
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary.reset_index().to_csv(
        output_dir / "calibration_summary.csv", index=False, encoding="utf-8-sig"
    )
    paired = []
    for metric in ["Brier", "Log_Loss", "ECE"]:
        wide = species_frame.pivot(index="Species", columns="Model", values=metric).dropna()
        difference = wide[FINAL_MODEL] - wide[RF_MODEL]
        if np.allclose(difference, 0.0):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = stats.wilcoxon(
                wide[FINAL_MODEL], wide[RF_MODEL], alternative="less", zero_method="pratt"
            )
            if not np.isfinite(p_value):
                p_value = 1.0
        paired.append(
            {
                "Metric": metric,
                "Comparison": f"{FINAL_MODEL} < {RF_MODEL}",
                "N_Species": len(wide),
                "Mean_Difference": float((wide[FINAL_MODEL] - wide[RF_MODEL]).mean()),
                "Statistic": statistic,
                "P_Unadjusted": p_value,
            }
        )
    adjusted = multipletests([row["P_Unadjusted"] for row in paired], method="holm")[1]
    for row, value in zip(paired, adjusted):
        row["P_Holm"] = value
    pd.DataFrame(paired).to_csv(
        output_dir / "calibration_paired_statistics.csv", index=False, encoding="utf-8-sig"
    )

    weight_rows = []
    for species, frame in predictions.groupby("Species"):
        observed = frame["Observed"].to_numpy(dtype=int)
        rf = frame[RF_MODEL].to_numpy(dtype=float)
        lc = frame["L-Conformer"].to_numpy(dtype=float)
        for weight in np.linspace(0.0, 1.0, 11):
            probability = (1.0 - weight) * rf + weight * lc
            weight_rows.append(
                {
                    "Species": species,
                    "L_Conformer_Weight": weight,
                    "PR_AUC": average_precision_score(observed, probability),
                    "ROC_AUC": roc_auc_score(observed, probability),
                }
            )
    weight_frame = pd.DataFrame(weight_rows)
    weight_frame.to_csv(
        output_dir / "fixed_weight_species_results.csv", index=False, encoding="utf-8-sig"
    )
    weight_summary = weight_frame.groupby("L_Conformer_Weight")[["PR_AUC", "ROC_AUC"]].agg(
        ["mean", "std"]
    )
    weight_summary.columns = [
        f"{metric}_{statistic}" for metric, statistic in weight_summary.columns
    ]
    weight_summary.reset_index().to_csv(
        output_dir / "fixed_weight_sensitivity.csv", index=False, encoding="utf-8-sig"
    )


def sensitivity_report(
    reference_dir: Path,
    variants: list[tuple[str, Path]],
    output_dir: Path,
    bootstrap_resamples: int = 10_000,
    seed: int = 142,
) -> None:
    runs = [("reference_100km_ratio10", reference_dir), *variants]
    rows = []
    species_results: dict[str, pd.DataFrame] = {}
    for label, directory in runs:
        path = directory / "species_level_results.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, encoding="utf-8-sig")
        final = frame[frame["Model"] == FINAL_MODEL]
        species_results[label] = final.set_index("Species")
        for metric in METRICS:
            changed_prevalence = "background_ratio" in label
            rows.append(
                {
                    "Protocol": label,
                    "Metric": metric,
                    "N_Species": final["Species"].nunique(),
                    "Mean": final[metric].mean(),
                    "SD": final[metric].std(ddof=1),
                    "Interpretation": (
                        "Descriptive only; PR-AUC and F1 change with prevalence."
                        if changed_prevalence and metric in {"PR_AUC", "F1"}
                        else "Directly comparable with reference."
                    ),
                }
            )
    result = pd.DataFrame(rows)
    reference = result[result["Protocol"] == "reference_100km_ratio10"][
        ["Metric", "Mean"]
    ].rename(columns={"Mean": "Reference_Mean"})
    result = result.merge(reference, on="Metric")
    result["Difference_From_Reference"] = result["Mean"] - result["Reference_Mean"]
    result.to_csv(
        output_dir / "protocol_sensitivity_summary.csv", index=False, encoding="utf-8-sig"
    )

    reference = species_results["reference_100km_ratio10"]
    paired_rows = []
    rng = np.random.default_rng(seed)
    for label, _ in variants:
        variant = species_results[label]
        changed_prevalence = "background_ratio" in label
        for metric in METRICS:
            paired = pd.concat(
                [reference[metric].rename("Reference"), variant[metric].rename("Variant")],
                axis=1,
                join="inner",
            ).dropna()
            difference = (paired["Variant"] - paired["Reference"]).to_numpy()
            indices = rng.integers(
                0, len(difference), size=(bootstrap_resamples, len(difference))
            )
            bootstrap_means = difference[indices].mean(axis=1)
            ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])
            margin = PRACTICAL_EQUIVALENCE_MARGINS[metric]
            prevalence_dependent = changed_prevalence and metric in {"PR_AUC", "F1"}
            if prevalence_dependent:
                assessment = "descriptive_prevalence_dependent"
            elif ci_low >= -margin and ci_high <= margin:
                assessment = "equivalent_within_prespecified_margin"
            elif ci_low >= -margin:
                assessment = "non_inferior_but_not_equivalent"
            else:
                assessment = "robustness_not_demonstrated"
            paired_rows.append(
                {
                    "Protocol": label,
                    "Metric": metric,
                    "N_Species": len(paired),
                    "Reference_Mean": paired["Reference"].mean(),
                    "Variant_Mean": paired["Variant"].mean(),
                    "Mean_Difference": difference.mean(),
                    "Bootstrap_CI95_Low": ci_low,
                    "Bootstrap_CI95_High": ci_high,
                    "Practical_Equivalence_Margin": margin,
                    "Assessment": assessment,
                }
            )
    pd.DataFrame(paired_rows).to_csv(
        output_dir / "protocol_sensitivity_paired_bootstrap.csv",
        index=False,
        encoding="utf-8-sig",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    calibration = subparsers.add_parser("calibration")
    calibration.add_argument("--prediction-csv", type=Path, required=True)
    calibration.add_argument("--output-dir", type=Path, required=True)
    calibration.add_argument("--bins", type=int, default=10)
    sensitivity = subparsers.add_parser("sensitivity")
    sensitivity.add_argument("--reference-dir", type=Path, required=True)
    sensitivity.add_argument("--variant", nargs=2, action="append", default=[], metavar=("LABEL", "DIR"))
    sensitivity.add_argument("--output-dir", type=Path, required=True)
    sensitivity.add_argument("--bootstrap-resamples", type=int, default=10_000)
    sensitivity.add_argument("--seed", type=int, default=142)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "calibration":
        calibration_report(args.prediction_csv, args.output_dir, args.bins)
    else:
        sensitivity_report(
            args.reference_dir,
            [(label, Path(directory)) for label, directory in args.variant],
            args.output_dir,
            args.bootstrap_resamples,
            args.seed,
        )
    print(f"Extended validation report written to: {args.output_dir}")


if __name__ == "__main__":
    main()
