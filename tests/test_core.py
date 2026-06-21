import numpy as np
import pandas as pd
import torch

from brflcf.core import (
    BinaryFocalLoss,
    FeatureTokenConformer,
    evaluate_at_frozen_threshold,
    make_spatial_blocks,
    paired_model_comparison,
    positive_alpha_from_labels,
    select_fusion_weight,
    select_tss_threshold,
)


def test_model_preserves_feature_tokens_and_returns_one_logit_per_sample():
    model = FeatureTokenConformer([0, 2, 4, 6], total_features=19, embed_dim=32)
    logits = model(torch.randn(8, 19))
    assert logits.shape == (8,)


def test_focal_loss_uses_valid_imbalance_alpha():
    y = np.array([1] * 10 + [0] * 100)
    alpha = positive_alpha_from_labels(y)
    assert np.isclose(alpha, 100 / 110)
    loss = BinaryFocalLoss(alpha)(torch.zeros(110), torch.tensor(y).float())
    assert torch.isfinite(loss)


def test_fusion_weight_is_selected_from_calibration_predictions():
    y = np.array([0, 0, 1, 1])
    neural = np.array([0.1, 0.2, 0.8, 0.9])
    tree = 1.0 - neural
    weight, score = select_fusion_weight(y, neural, tree)
    assert weight > 0.5
    assert score == 1.0


def test_threshold_is_frozen_before_test_evaluation():
    threshold = select_tss_threshold(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.4, 0.6, 0.9]),
    )
    metrics = evaluate_at_frozen_threshold(
        np.array([0, 0, 1, 1]),
        np.array([0.2, 0.3, 0.7, 0.8]),
        threshold,
    )
    assert metrics.threshold == threshold
    assert metrics.tss == 1.0


def test_spatial_blocks_group_nearby_coordinates():
    groups = make_spatial_blocks(
        np.array([10, 20, 150, 170]),
        np.array([10, 20, 150, 170]),
        block_size=100,
    )
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]


def test_paired_comparison_merges_by_species():
    rows = []
    for species, ours, rf, maxent in [
        ("nz01", 0.8, 0.5, 0.6),
        ("nz02", 0.7, 0.4, 0.5),
        ("nz03", 0.9, 0.6, 0.7),
        ("nz04", 0.8, 0.5, 0.6),
        ("nz05", 0.7, 0.4, 0.5),
    ]:
        rows.extend(
            [
                {"Species": species, "Model": "T-L-Conformer", "TSS": ours},
                {"Species": species, "Model": "RF", "TSS": rf},
                {"Species": species, "Model": "MaxEnt", "TSS": maxent},
            ]
        )
    omnibus, comparisons = paired_model_comparison(
        pd.DataFrame(rows), "T-L-Conformer"
    )
    assert omnibus["N_Species"] == 5
    assert comparisons.loc[0, "Mean_Difference"] > 0
