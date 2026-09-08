import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from brflcf.experiment import BIO_COLS
from brflcf.calibration_context import (
    _paired_model_tests,
    _lcdb_context,
    equal_count_calibration_curve,
    extract_bioclim_at_pa_sites,
    spatial_cross_fitted_calibration,
    spatial_cross_fitted_prevalence,
)


def test_spatial_calibration_never_splits_a_spatial_group():
    groups = np.repeat(np.arange(20), 10)
    observed = np.tile([0, 0, 0, 0, 0, 1, 0, 1, 0, 1], 20)
    raw = np.where(observed == 1, 0.65, 0.35)
    calibrated, folds, coefficients, final = spatial_cross_fitted_calibration(
        observed,
        raw,
        groups,
        requested_folds=5,
        seed=142,
        c_value=1.0,
    )
    assert np.isfinite(calibrated).all()
    assert np.all((calibrated > 0) & (calibrated < 1))
    assert len(coefficients) == 5
    assert (coefficients["Slope"] >= 0).all()
    assert final["Use"].startswith("deployment mapping only")
    for group in np.unique(groups):
        assert len(np.unique(folds[groups == group])) == 1


def test_monotone_calibration_does_not_invert_an_anti_predictive_score():
    groups = np.repeat(np.arange(20), 10)
    observed = np.tile([0, 0, 0, 0, 0, 1, 0, 1, 0, 1], 20)
    anti_predictive = np.where(observed == 1, 0.2, 0.8)
    _, _, coefficients, final = spatial_cross_fitted_calibration(
        observed,
        anti_predictive,
        groups,
        requested_folds=5,
        seed=142,
        c_value=1.0,
    )
    assert (coefficients["Slope"] >= 0).all()
    assert final["Slope"] >= 0


def test_prevalence_reference_is_cross_fitted_by_spatial_group():
    groups = np.repeat(np.arange(20), 10)
    observed = np.tile([0, 0, 0, 0, 0, 1, 0, 1, 0, 1], 20)
    probability, folds, parameters = spatial_cross_fitted_prevalence(
        observed, groups, requested_folds=5, seed=142
    )
    assert np.isfinite(probability).all()
    assert np.all((probability > 0) & (probability < 1))
    assert len(parameters) == 5
    for group in np.unique(groups):
        assert len(np.unique(folds[groups == group])) == 1


def test_equal_count_curve_accounts_for_every_sample():
    observed = np.array([0, 0, 0, 1, 1, 1])
    probability = np.array([0.05, 0.1, 0.2, 0.7, 0.8, 0.9])
    ece, curve = equal_count_calibration_curve(observed, probability, bins=4)
    assert curve["N"].sum() == len(observed)
    assert 0 <= ece <= 1


def test_paired_model_tests_use_metric_specific_preference_direction():
    rows = []
    for species_index in range(4):
        for model, brier, pr_auc in [
            ("B-RF-LCF", 0.10 + species_index / 1000, 0.70),
            ("RF", 0.20 + species_index / 1000, 0.60),
        ]:
            rows.append(
                {
                    "Species": f"nz{species_index + 1:02d}",
                    "Model": model,
                    "Calibration": "Spatially_cross_fitted",
                    "Brier_Score": brier,
                    "Log_Loss": brier,
                    "ECE": brier,
                    "PR_AUC": pr_auc,
                    "ROC_AUC": pr_auc,
                }
            )
    result = _paired_model_tests(pd.DataFrame(rows), bootstrap_samples=50, seed=142)
    brier = result[result["Metric"] == "Brier_Score"].iloc[0]
    pr_auc = result[result["Metric"] == "PR_AUC"].iloc[0]
    assert brier["Preferred_Direction"] == "lower"
    assert pr_auc["Preferred_Direction"] == "higher"
    assert brier["B_RF_LCF_Wins"] == 4
    assert pr_auc["B_RF_LCF_Wins"] == 4


def test_lcdb_context_keeps_forest_types_separate():
    assert _lcdb_context("Indigenous Forest") == "Indigenous forest"
    assert _lcdb_context("Broadleaved Indigenous Hardwoods") == "Indigenous forest"
    assert _lcdb_context("Exotic Forest") == "Exotic forest"
    assert _lcdb_context("Forest - Harvested") == "Harvested forest"
    assert _lcdb_context("Manuka and/or Kanuka") == "Other woody cover"
    assert _lcdb_context("High Producing Exotic Grassland") == "Other terrestrial cover"


def test_bioclim_extraction_preserves_pa_site_order(tmp_path):
    test_env = pd.DataFrame(
        {
            "siteid": [1, 2],
            "x": [0.5, 1.5],
            "y": [1.5, 0.5],
        }
    )
    test_pa = test_env.copy()
    test_pa["nz01"] = [1, 0]
    env_path = tmp_path / "env.csv"
    pa_path = tmp_path / "pa.csv"
    raster_dir = tmp_path / "rasters"
    raster_dir.mkdir()
    test_env.to_csv(env_path, index=False)
    test_pa.to_csv(pa_path, index=False)
    transform = from_origin(0, 2, 1, 1)
    for index, name in enumerate(BIO_COLS, start=1):
        with rasterio.open(
            raster_dir / name,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
        ) as dataset:
            dataset.write(np.full((2, 2), index, dtype=np.float32), 1)
    output = tmp_path / "bioclim.parquet"
    result = extract_bioclim_at_pa_sites(
        env_path,
        pa_path,
        raster_dir,
        output,
        source_crs="EPSG:4326",
    )
    assert result["siteid"].tolist() == [1, 2]
    assert result["BioClim_Valid"].all()
    assert result[BIO_COLS].iloc[0].tolist() == list(range(1, 20))
    assert output.exists()
    assert output.with_suffix(".metadata.json").exists()
