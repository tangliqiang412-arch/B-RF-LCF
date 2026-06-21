import numpy as np

from brflcf.residual_experiment import (
    probability_metrics,
    residual_probability,
    select_residual_configuration,
    uncertainty_gate,
)


def test_uncertainty_gate_is_highest_at_rf_boundary():
    gate = uncertainty_gate(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), exponent=1.0)
    np.testing.assert_allclose(gate, [0.0, 0.5, 1.0, 0.5, 0.0])


def test_residual_correction_is_bounded_and_leaves_confident_rf_unchanged():
    rf = np.array([0.0, 0.5, 1.0])
    lc = np.array([1.0, 1.0, 0.0])
    corrected = residual_probability(rf, lc, correction_weight=0.5, gate_exponent=1.0)
    np.testing.assert_allclose(corrected, [0.0, 0.75, 1.0])
    assert np.all((corrected >= 0.0) & (corrected <= 1.0))


def test_selector_falls_back_when_l_conformer_is_harmful():
    y = np.array([0, 0, 0, 1, 1, 1])
    rf = np.array([0.05, 0.10, 0.20, 0.80, 0.90, 0.95])
    lc = 1.0 - rf
    selected = select_residual_configuration(y, rf, lc)
    assert selected["fallback_to_rf"]
    assert selected["correction_weight"] == 0.0


def test_probability_metrics_are_complete():
    metrics = probability_metrics(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    )
    assert metrics["PR_AUC"] == 1.0
    assert metrics["ROC_AUC"] == 1.0
    assert metrics["TSS"] == 1.0
    assert metrics["F1"] == 1.0
