"""Build submission-ready tables from comparable experiment outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests

FINAL_MODEL = "B-RF-LCF"
PRIMARY_METRICS = ["PR_AUC", "ROC_AUC", "TSS", "F1"]
REPORT_METRICS = [*PRIMARY_METRICS, "COR", "Accuracy", "Sensitivity", "Specificity"]
KEYS = ["Species", "Background_Repeat", "Outer_Fold"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--robustness-dirs", nargs="*", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def read_folds(directory: Path) -> pd.DataFrame:
    path = directory / "outer_fold_results.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    folds = pd.read_csv(path, encoding="utf-8-sig")
    required = {*KEYS, "Model", *REPORT_METRICS, "Runtime_Seconds"}
    missing = required.difference(folds.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return folds


def comparable_rows(reference: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    """Keep only candidate folds that exactly match reference fold identifiers."""

    reference_keys = reference[KEYS].drop_duplicates()
    matched = candidate.merge(reference_keys, on=KEYS, how="inner")
    model_counts = matched.groupby("Model")[KEYS].size()
    expected = len(reference_keys)
    incomplete = model_counts[model_counts != expected]
    if not incomplete.empty:
        details = ", ".join(f"{model}={count}/{expected}" for model, count in incomplete.items())
        raise ValueError(f"Baseline folds do not fully match the core experiment: {details}")
    return matched


def species_level(folds: pd.DataFrame) -> pd.DataFrame:
    return folds.groupby(["Species", "Model"], as_index=False)[REPORT_METRICS].mean()


def bootstrap_mean_ci(
    values: np.ndarray, samples: int, rng: np.random.Generator
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]).tolist())


def performance_summary(
    species: pd.DataFrame, bootstrap_samples: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for model, frame in species.groupby("Model", sort=True):
        for metric in REPORT_METRICS:
            low, high = bootstrap_mean_ci(frame[metric].to_numpy(), bootstrap_samples, rng)
            records.append(
                {
                    "Model": model,
                    "Metric": metric,
                    "N_Species": frame["Species"].nunique(),
                    "Mean": frame[metric].mean(),
                    "SD": frame[metric].std(ddof=1),
                    "CI95_Low": low,
                    "CI95_High": high,
                }
            )
    return pd.DataFrame(records)


def paired_statistics(species: pd.DataFrame, final_model: str = FINAL_MODEL) -> pd.DataFrame:
    records = []
    for metric in PRIMARY_METRICS:
        wide = species.pivot(index="Species", columns="Model", values=metric).dropna()
        if final_model not in wide or len(wide) < 2:
            continue
        if wide.shape[1] >= 3:
            statistic, p_value = stats.friedmanchisquare(
                *(wide[column].to_numpy() for column in wide.columns)
            )
            records.append(
                {
                    "Metric": metric,
                    "Test": "Friedman",
                    "Comparison": "All models",
                    "N_Species": len(wide),
                    "Statistic": statistic,
                    "P_Unadjusted": p_value,
                    "P_Holm": np.nan,
                    "Mean_Difference": np.nan,
                    "Wins": np.nan,
                    "Ties": np.nan,
                    "Losses": np.nan,
                }
            )
        pairs = []
        for comparison in wide.columns:
            if comparison == final_model:
                continue
            difference = wide[final_model] - wide[comparison]
            try:
                statistic, p_value = stats.wilcoxon(
                    wide[final_model],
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
                    "Comparison": f"{final_model} vs {comparison}",
                    "N_Species": len(wide),
                    "Statistic": statistic,
                    "P_Unadjusted": p_value,
                    "Mean_Difference": difference.mean(),
                    "Wins": int((difference > 1e-12).sum()),
                    "Ties": int((difference.abs() <= 1e-12).sum()),
                    "Losses": int((difference < -1e-12).sum()),
                }
            )
        adjusted = multipletests([row["P_Unadjusted"] for row in pairs], method="holm")[1]
        for row, p_holm in zip(pairs, adjusted):
            row["P_Holm"] = p_holm
            records.append(row)
    return pd.DataFrame(records)


def runtime_summary(folds: pd.DataFrame) -> pd.DataFrame:
    return (
        folds.groupby("Model")["Runtime_Seconds"]
        .agg(Folds="count", Mean_Seconds="mean", SD_Seconds="std", Total_Hours=lambda x: x.sum() / 3600)
        .reset_index()
    )


def fusion_weight_summary(core: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = core[core["Model"] == FINAL_MODEL].copy()
    if "Parameters_JSON" not in selected:
        raise ValueError("Core results do not contain Parameters_JSON for fusion weights.")
    selected["Blend_Weight"] = selected["Parameters_JSON"].map(
        lambda value: float(json.loads(value)["blend_weight"])
    )
    distribution = (
        selected.groupby("Blend_Weight")
        .size()
        .rename("Selected_Folds")
        .reset_index()
        .sort_values("Blend_Weight")
    )
    summary = pd.DataFrame(
        [
            {
                "Folds": len(selected),
                "Mean_Blend_Weight": selected["Blend_Weight"].mean(),
                "SD_Blend_Weight": selected["Blend_Weight"].std(ddof=1),
                "Median_Blend_Weight": selected["Blend_Weight"].median(),
                "Min_Blend_Weight": selected["Blend_Weight"].min(),
                "Max_Blend_Weight": selected["Blend_Weight"].max(),
                "Equal_Weight_Folds": int((selected["Blend_Weight"] == 0.5).sum()),
                "RF_Only_Folds": int((selected["Blend_Weight"] == 0).sum()),
            }
        ]
    )
    return distribution, summary


def failure_cases(species: pd.DataFrame) -> pd.DataFrame:
    wide = species.pivot(index="Species", columns="Model", values=PRIMARY_METRICS)
    if FINAL_MODEL not in wide.columns.get_level_values("Model") or "RF" not in wide.columns.get_level_values("Model"):
        raise ValueError("Failure-case analysis requires both final model and RF.")
    records = pd.DataFrame(index=wide.index)
    for metric in PRIMARY_METRICS:
        records[f"{metric}_Difference_vs_RF"] = wide[(metric, FINAL_MODEL)] - wide[(metric, "RF")]
    records["Metrics_Won"] = (records > 1e-12).sum(axis=1)
    records["Metrics_Tied"] = (records.abs() <= 1e-12).sum(axis=1)
    records["Metrics_Lost"] = (records < -1e-12).sum(axis=1)
    return records.reset_index().sort_values(
        ["Metrics_Lost", "PR_AUC_Difference_vs_RF"], ascending=[False, True]
    )


def robustness_summary(
    core: pd.DataFrame, robustness_frames: Iterable[pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = [core, *robustness_frames]
    records = []
    per_run = []
    for run_index, frame in enumerate(runs):
        final = frame[frame["Model"] == FINAL_MODEL]
        if final.empty:
            raise ValueError(f"Run {run_index} does not contain {FINAL_MODEL}")
        by_species = final.groupby("Species", as_index=False)[PRIMARY_METRICS].mean()
        for metric in PRIMARY_METRICS:
            per_run.append(
                {
                    "Run": run_index,
                    "Metric": metric,
                    "N_Species": by_species["Species"].nunique(),
                    "Mean": by_species[metric].mean(),
                }
            )
    per_run_frame = pd.DataFrame(per_run)
    for metric, frame in per_run_frame.groupby("Metric"):
        records.append(
            {
                "Metric": metric,
                "N_Runs": len(frame),
                "Mean_Across_Runs": frame["Mean"].mean(),
                "SD_Across_Runs": frame["Mean"].std(ddof=1),
                "Min_Run_Mean": frame["Mean"].min(),
                "Max_Run_Mean": frame["Mean"].max(),
            }
        )
    return per_run_frame, pd.DataFrame(records)


def write_claim_evidence(output_dir: Path, robustness_runs: int) -> None:
    robustness_evidence = (
        f"`robustness_summary.csv` ({robustness_runs} prespecified runs)"
        if robustness_runs >= 3
        else f"Not yet supported: only {robustness_runs} run(s) are available"
    )
    text = f"""# ESWA submission experiment evidence map

## Supported by generated tables

| Claim | Evidence |
|---|---|
| The final fusion improves over relevant baselines | `main_paired_statistics.csv` and `main_performance_summary.csv` |
| The L-Conformer branch contributes useful information | `ablation_paired_statistics.csv` |
| Conclusions are stable across random seeds | {robustness_evidence} |
| Computational requirements are reported | `runtime_summary.csv` |
| Uncertainty is reported | Species-level 95% bootstrap confidence intervals |
| Fusion-weight behavior is transparent | `fusion_weight_summary.csv` and `fusion_weight_distribution.csv` |
| Failure cases are reported | `failure_cases_vs_rf.csv` |

## Complete through the final interpretation stage before submission

- Generate final-fused permutation importance and SHAP outputs.
- Generate response curves using the final fused predictor.
- Generate a representative-species spatial prediction map when rasters are available.

## Reporting constraints

- Treat PR-AUC as the primary metric and report all other metrics without hiding non-significant results.
- Report the exact outer spatial folds, inner calibration procedure, 1 km thinning, and seed list.
- Do not claim that every metric or every species improves unless the generated tables demonstrate it.
"""
    (output_dir / "CLAIM_EVIDENCE_MAP.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    core = read_folds(args.core_dir)
    baselines = comparable_rows(core, read_folds(args.baseline_dir))
    selected_core = core[core["Model"].isin([FINAL_MODEL, "RF", "L-Conformer"])]
    main_folds = pd.concat([selected_core, baselines], ignore_index=True)
    main_folds.to_csv(
        args.output_dir / "main_comparable_fold_results.csv", index=False, encoding="utf-8-sig"
    )

    main_species = species_level(main_folds)
    main_species.to_csv(
        args.output_dir / "main_species_results.csv", index=False, encoding="utf-8-sig"
    )
    performance_summary(main_species, args.bootstrap_samples, args.seed).to_csv(
        args.output_dir / "main_performance_summary.csv", index=False, encoding="utf-8-sig"
    )
    paired_statistics(main_species).to_csv(
        args.output_dir / "main_paired_statistics.csv", index=False, encoding="utf-8-sig"
    )

    ablation_species = species_level(core)
    paired_statistics(ablation_species).to_csv(
        args.output_dir / "ablation_paired_statistics.csv", index=False, encoding="utf-8-sig"
    )
    weight_distribution, weight_summary = fusion_weight_summary(core)
    weight_distribution.to_csv(
        args.output_dir / "fusion_weight_distribution.csv", index=False, encoding="utf-8-sig"
    )
    weight_summary.to_csv(
        args.output_dir / "fusion_weight_summary.csv", index=False, encoding="utf-8-sig"
    )
    failure_cases(main_species).to_csv(
        args.output_dir / "failure_cases_vs_rf.csv", index=False, encoding="utf-8-sig"
    )
    runtime_summary(main_folds).to_csv(
        args.output_dir / "runtime_summary.csv", index=False, encoding="utf-8-sig"
    )

    robustness_frames = [read_folds(directory) for directory in args.robustness_dirs]
    per_run, robustness = robustness_summary(core, robustness_frames)
    per_run.to_csv(
        args.output_dir / "robustness_per_run.csv", index=False, encoding="utf-8-sig"
    )
    robustness.to_csv(
        args.output_dir / "robustness_summary.csv", index=False, encoding="utf-8-sig"
    )
    write_claim_evidence(args.output_dir, 1 + len(robustness_frames))
    configuration = {
        "core_dir": str(args.core_dir),
        "baseline_dir": str(args.baseline_dir),
        "robustness_dirs": [str(path) for path in args.robustness_dirs],
        "final_model": FINAL_MODEL,
        "primary_metric": "PR_AUC",
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
    }
    (args.output_dir / "report_configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Submission tables written to: {args.output_dir}")


if __name__ == "__main__":
    main()
