import numpy as np
import pandas as pd
import pytest
import torch

from brflcf.experiment import fit_tl, predict_tl_components
from brflcf.comparative_experiments import (
    MODEL_BRFLCF,
    MODEL_FULL_EQUAL,
    MODEL_FULL_WEIGHTED,
    MODEL_GAM,
    MODEL_LC,
    MODEL_RF,
    _paired_statistics,
    component_runtime_by_model,
    encode_elith_for_tl,
    ensure_sample_identity,
    make_elith_gam,
    make_gam,
    model_probabilities,
    freeze_or_validate_protocol,
    select_three_model_weights,
)


def test_gam_is_additive_spline_logistic_model():
    X = np.linspace(-2, 2, 80).reshape(20, 4)
    y = np.array([0] * 10 + [1] * 10)
    fitted = make_gam(seed=142, c_value=1.0, n_knots=4).fit(X, y)
    probability = fitted.predict_proba(X)[:, 1]
    assert probability.shape == (20,)
    assert np.all((probability >= 0) & (probability <= 1))
    assert fitted.named_steps["splines"].n_features_in_ == 4


def test_three_model_weights_use_simplex_and_training_signal():
    y = np.array([0, 0, 0, 1, 1, 1])
    rf = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    lc = 1.0 - rf
    gam = np.array([0.2, 0.3, 0.4, 0.6, 0.7, 0.8])
    weights = select_three_model_weights(y, rf, lc, gam, step=0.1)
    assert np.isclose(weights["rf"] + weights["lc"] + weights["gam"], 1.0)
    assert weights["oof_pr_auc"] == 1.0
    assert weights["lc"] <= max(weights["rf"], weights["gam"])


def test_equal_and_weighted_ensembles_are_distinct_outputs():
    rf = np.array([0.1, 0.9])
    lc = np.array([0.3, 0.7])
    gam = np.array([0.5, 0.5])
    weights = {"rf": 0.8, "lc": 0.1, "gam": 0.1, "oof_pr_auc": 0.9}
    probabilities = model_probabilities(rf, lc, gam, weights)
    np.testing.assert_allclose(probabilities[MODEL_FULL_EQUAL], [0.3, 0.7])
    np.testing.assert_allclose(probabilities[MODEL_FULL_WEIGHTED], [0.16, 0.84])


def test_sample_identity_is_stable_and_coordinate_based():
    frame = pd.DataFrame(
        {
            "species_name": ["nz01", "pseudo1"],
            "label": [1, 0],
            "x": [1000.0, 2000.0],
            "y": [3000.0, 4000.0],
        }
    )
    first = ensure_sample_identity(frame)
    second = ensure_sample_identity(frame)
    assert first["Stable_Sample_ID"].tolist() == second["Stable_Sample_ID"].tolist()
    assert first["Stable_Sample_ID"].nunique() == 2


def test_l_conformer_supports_elith_thirteen_feature_input():
    rng = np.random.default_rng(142)
    X = rng.normal(size=(24, 13)).astype(np.float32)
    y = np.array([0] * 16 + [1] * 8)
    params = {
        "embed_dim": 8,
        "nhead": 2,
        "num_layers": 1,
        "dropout": 0.1,
        "gamma": 2.0,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 8,
        "epochs": 1,
    }
    fitted = fit_tl(X, y, params, torch.device("cpu"), seed=142)
    lc, rf = predict_tl_components(fitted, X[:5])
    assert lc.shape == (5,)
    assert rf.shape == (5,)
    assert set(fitted["runtime_seconds"]) == {
        "preprocessing",
        "l_conformer",
        "rf",
    }


def test_elith_categories_are_fixed_one_hot_for_rf_and_l_conformer():
    frame = pd.DataFrame(
        {
            "age": [0, 2],
            "deficit": [1.0, 2.0],
            "dem": [1.0, 2.0],
            "hillshade": [1.0, 2.0],
            "mas": [1.0, 2.0],
            "mat": [1.0, 2.0],
            "r2pet": [1.0, 2.0],
            "rain": [1.0, 2.0],
            "slope": [1.0, 2.0],
            "sseas": [1.0, 2.0],
            "toxicats": [1, 3],
            "tseas": [1.0, 2.0],
            "vpd": [1.0, 2.0],
        }
    )
    encoded = encode_elith_for_tl(frame)
    assert encoded.shape == (2, 18)
    np.testing.assert_array_equal(encoded[:, 11:14], [[1, 0, 0], [0, 0, 1]])
    np.testing.assert_array_equal(encoded[:, 14:18], [[0, 1, 0, 0], [0, 0, 0, 1]])


def test_elith_gam_separates_continuous_splines_from_categorical_terms():
    rng = np.random.default_rng(142)
    X = rng.normal(size=(40, 13)).astype(np.float32)
    X[:, 0] = np.resize([0, 1, 2], 40)
    X[:, 10] = np.resize([0, 1, 2, 3], 40)
    y = np.array([0] * 20 + [1] * 20)
    fitted = make_elith_gam(seed=142, c_value=1.0, n_knots=4).fit(X, y)
    probability = fitted.predict_proba(X)[:, 1]
    transformer = fitted.named_steps["features"]
    categorical = transformer.named_transformers_["categorical_terms"]
    assert probability.shape == (40,)
    assert transformer.transformers_[0][2] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]
    assert [len(values) for values in categorical.categories_] == [3, 4]


def test_component_runtime_does_not_double_count_shared_preprocessing():
    runtime = component_runtime_by_model(
        {"preprocessing": 2.0, "l_conformer": 7.0, "rf": 3.0},
        gam_runtime=5.0,
        weight_selection_runtime=0.5,
    )
    assert runtime[MODEL_RF] == 5.0
    assert runtime[MODEL_LC] == 9.0
    assert runtime[MODEL_BRFLCF] == 12.0
    assert runtime[MODEL_GAM] == 5.0
    assert runtime[MODEL_FULL_EQUAL] == 17.0
    assert runtime[MODEL_FULL_WEIGHTED] == 17.5


def test_paired_statistics_reports_ci_win_loss_and_loss_metric_direction():
    rows = []
    for index, species in enumerate(["nz01", "nz02", "nz03", "nz04"]):
        rows.extend(
            [
                {
                    "Species": species,
                    "Model": MODEL_BRFLCF,
                    "PR_AUC": 0.8 + index * 0.01,
                    "ROC_AUC": 0.8,
                    "TSS": 0.5,
                    "F1": 0.6,
                    "Brier_Score": 0.10,
                    "Log_Loss": 0.30,
                },
                {
                    "Species": species,
                    "Model": MODEL_RF,
                    "PR_AUC": 0.7,
                    "ROC_AUC": 0.7,
                    "TSS": 0.4,
                    "F1": 0.5,
                    "Brier_Score": 0.20,
                    "Log_Loss": 0.40,
                },
            ]
        )
    result = _paired_statistics(pd.DataFrame(rows), bootstrap_samples=100, seed=142)
    pr = result[(result["Metric"] == "PR_AUC")].iloc[0]
    brier = result[(result["Metric"] == "Brier_Score")].iloc[0]
    assert pr["Preferred_Direction"] == "higher"
    assert pr["B_RF_LCF_Wins"] == 4
    assert pr["Mean_Difference_CI95_Low"] > 0
    assert brier["Preferred_Direction"] == "lower"
    assert brier["B_RF_LCF_Wins"] == 4


def test_resume_protocol_allows_new_species_batch_but_rejects_changed_epochs(tmp_path):
    first = {
        "workflow": "main_bioclim_comparative_experiments",
        "output_dir": str(tmp_path),
        "selected_species": ["nz01", "nz02"],
        "epochs": 60,
        "seed": 142,
        "outer_folds": 5,
    }
    freeze_or_validate_protocol(first, tmp_path)

    next_batch = {**first, "selected_species": ["nz03", "nz04"]}
    freeze_or_validate_protocol(next_batch, tmp_path)

    incompatible = {**next_batch, "epochs": 80}
    with pytest.raises(ValueError, match="incompatible experiment protocols"):
        freeze_or_validate_protocol(incompatible, tmp_path)
