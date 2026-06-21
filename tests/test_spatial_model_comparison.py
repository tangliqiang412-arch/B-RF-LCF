from brflcf.spatial_model_comparison import BASELINE_NAMES, MODEL_ORDER


def test_spatial_comparison_contains_all_paper_models():
    assert MODEL_ORDER == [
        "B-RF-LCF",
        "Random Forest",
        "L-Conformer",
        "XGBoost",
        "BRT",
        "MaxEnt",
        "Lasso",
    ]
    assert set(BASELINE_NAMES) == {"XGBoost", "BRT", "MaxEnt", "Lasso"}
