import numpy as np
import optuna
import pandas as pd

from brflcf.experiment import (
    BIO_COLS,
    evaluate_test_fold,
    prepare_species_dataset,
    suggest_tl_params,
)


def test_species_preparation_uses_binary_labels_not_name_patterns():
    rows = []
    for index in range(3):
        rows.append(
            {
                "species_name": "species-a",
                "x": 1000.0 * index,
                "y": 1000.0 * index,
                "label": 1,
            }
        )
    for index in range(30):
        rows.append(
            {
                "species_name": "available-environment",
                "x": 10_000.0 + 1000.0 * index,
                "y": 10_000.0 + 1000.0 * index,
                "label": 0,
            }
        )
    frame = pd.DataFrame(rows)
    for column in BIO_COLS:
        frame[column] = np.arange(len(frame), dtype=float)
    prepared = prepare_species_dataset(frame, "species-a", 10, 1000.0, 42)
    assert prepared["label"].value_counts().to_dict() == {0: 30, 1: 3}


def test_fold_evaluation_includes_complete_manuscript_metrics():
    metrics = evaluate_test_fold(
        species="species-a",
        repeat=0,
        outer_fold=0,
        model_name="TL",
        y_train=np.array([0, 1]),
        y_test=np.array([0, 0, 1, 1]),
        p_test=np.array([0.1, 0.2, 0.8, 0.9]),
        threshold=0.5,
        runtime=1.0,
        params={},
    )
    assert metrics.Accuracy == 1.0
    assert metrics.COR > 0.9
    assert metrics.ROC_AUC == 1.0
    assert metrics.PR_AUC == 1.0
    assert metrics.TSS == 1.0
    assert metrics.F1 == 1.0


def test_l_conformer_search_space_is_small_sample_appropriate():
    study = optuna.create_study(direction="maximize")

    def objective(trial):
        params = suggest_tl_params(trial, epochs=10)
        assert params["embed_dim"] in {32, 64}
        assert params["nhead"] in {2, 4}
        assert params["num_layers"] in {1, 2}
        assert 0.2 <= params["dropout"] <= 0.5
        return 0.0

    study.optimize(objective, n_trials=8)
