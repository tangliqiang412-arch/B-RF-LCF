import numpy as np
import pandas as pd

from brflcf.extended_validation import (
    calibration_report,
    expected_calibration_error,
    sensitivity_report,
)


def test_expected_calibration_error_is_zero_for_perfect_bins():
    observed = np.array([0, 0, 1, 1])
    probability = np.array([0.0, 0.0, 1.0, 1.0])
    ece, curve = expected_calibration_error(observed, probability, bins=2)
    assert ece == 0.0
    assert curve["N"].sum() == 4


def test_expected_calibration_error_detects_miscalibration():
    observed = np.array([0, 0, 1, 1])
    probability = np.full(4, 0.9)
    ece, _ = expected_calibration_error(observed, probability, bins=10)
    assert ece == 0.4


def test_calibration_report_writes_flat_summary_and_weight_sensitivity(tmp_path):
    predictions = pd.DataFrame(
        {
            "Species": ["a"] * 4,
            "Background_Repeat": [0] * 4,
            "Outer_Fold": [0] * 4,
            "Sample_Index": range(4),
            "Observed": [0, 0, 1, 1],
            "RF": [0.1, 0.2, 0.8, 0.9],
            "L-Conformer": [0.2, 0.3, 0.7, 0.8],
            "B-RF-LCF": [0.15, 0.25, 0.75, 0.85],
        }
    )
    path = tmp_path / "predictions.csv"
    predictions.to_csv(path, index=False)
    calibration_report(path, tmp_path)
    summary = pd.read_csv(tmp_path / "calibration_summary.csv", encoding="utf-8-sig")
    weights = pd.read_csv(tmp_path / "fixed_weight_sensitivity.csv", encoding="utf-8-sig")
    assert "Brier_mean" in summary
    assert "PR_AUC_mean" in weights


def test_sensitivity_report_writes_paired_equivalence_evidence(tmp_path):
    reference_dir = tmp_path / "reference"
    variant_dir = tmp_path / "variant"
    output_dir = tmp_path / "reports"
    reference_dir.mkdir()
    variant_dir.mkdir()
    output_dir.mkdir()
    reference = pd.DataFrame(
        {
            "Species": ["a", "b", "c"],
            "Model": ["B-RF-LCF"] * 3,
            "PR_AUC": [0.4, 0.5, 0.6],
            "ROC_AUC": [0.7, 0.8, 0.9],
            "TSS": [0.3, 0.4, 0.5],
            "F1": [0.2, 0.3, 0.4],
        }
    )
    variant = reference.copy()
    variant[["PR_AUC", "ROC_AUC", "TSS", "F1"]] += 0.005
    reference.to_csv(reference_dir / "species_level_results.csv", index=False)
    variant.to_csv(variant_dir / "species_level_results.csv", index=False)

    sensitivity_report(
        reference_dir,
        [("block_50km", variant_dir)],
        output_dir,
        bootstrap_resamples=100,
    )

    paired = pd.read_csv(
        output_dir / "protocol_sensitivity_paired_bootstrap.csv",
        encoding="utf-8-sig",
    )
    assert len(paired) == 4
    assert set(paired["Assessment"]) == {"equivalent_within_prespecified_margin"}
