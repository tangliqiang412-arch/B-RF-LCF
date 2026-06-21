import numpy as np
import pandas as pd
import pytest

from brflcf.submission_reporting import (
    FINAL_MODEL,
    comparable_rows,
    failure_cases,
    paired_statistics,
    performance_summary,
)


def _rows(model, values):
    return pd.DataFrame(
        {
            "Species": ["a", "b"],
            "Background_Repeat": [0, 0],
            "Outer_Fold": [0, 0],
            "Model": model,
            "PR_AUC": values,
            "ROC_AUC": values,
            "TSS": values,
            "F1": values,
            "COR": values,
            "Accuracy": values,
            "Sensitivity": values,
            "Specificity": values,
            "Runtime_Seconds": [1.0, 1.0],
        }
    )


def test_comparable_rows_rejects_incomplete_baseline_folds():
    reference = _rows(FINAL_MODEL, [0.6, 0.7])
    candidate = _rows("XGB", [0.5, 0.6]).iloc[:1]
    with pytest.raises(ValueError, match="do not fully match"):
        comparable_rows(reference, candidate)


def test_performance_summary_reports_bootstrap_interval():
    species = pd.concat([_rows(FINAL_MODEL, [0.6, 0.8])], ignore_index=True)
    summary = performance_summary(species, bootstrap_samples=100, seed=42)
    row = summary[summary["Metric"] == "PR_AUC"].iloc[0]
    assert row["Mean"] == pytest.approx(0.7)
    assert row["CI95_Low"] <= row["Mean"] <= row["CI95_High"]


def test_paired_statistics_reports_wins_and_mean_difference():
    final = _rows(FINAL_MODEL, [0.8, 0.9])
    baseline = _rows("RF", [0.5, 0.6])
    species = pd.concat([final, baseline], ignore_index=True)
    result = paired_statistics(species)
    row = result[(result["Metric"] == "PR_AUC") & result["Comparison"].str.endswith("vs RF")].iloc[0]
    assert row["Wins"] == 2
    assert row["Mean_Difference"] == pytest.approx(0.3)
    assert np.isfinite(row["P_Holm"])


def test_failure_cases_count_metrics_lost_to_rf():
    final = _rows(FINAL_MODEL, [0.4, 0.9])
    baseline = _rows("RF", [0.5, 0.6])
    cases = failure_cases(pd.concat([final, baseline], ignore_index=True))
    species_a = cases[cases["Species"] == "a"].iloc[0]
    assert species_a["Metrics_Lost"] == 4
    assert species_a["Metrics_Won"] == 0
