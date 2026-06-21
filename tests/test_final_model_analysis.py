import numpy as np

from brflcf.final_model_analysis import (
    batched_fused_probability,
    fused_probability,
    inference_benchmark,
)


def test_fused_probability_uses_blend_weight(monkeypatch):
    monkeypatch.setattr(
        "brflcf.final_model_analysis.predict_tl_components",
        lambda fitted, X: (np.full(len(X), 0.8), np.full(len(X), 0.2)),
    )
    probability = fused_probability({}, np.zeros((3, 2)), blend_weight=0.25)
    np.testing.assert_allclose(probability, 0.35)


def test_batched_fused_probability_limits_batch_size(monkeypatch):
    batch_lengths = []

    def fake_probability(fitted, values, blend_weight):
        batch_lengths.append(len(values))
        return values[:, 0]

    monkeypatch.setattr(
        "brflcf.final_model_analysis.fused_probability", fake_probability
    )
    values = np.arange(17, dtype=np.float32).reshape(-1, 1)

    probability = batched_fused_probability({}, values, 0.5, batch_size=6)

    assert batch_lengths == [6, 6, 5]
    np.testing.assert_array_equal(probability, values[:, 0])


def test_inference_benchmark_reports_all_branches(monkeypatch):
    class FakeModel:
        def eval(self):
            return self

        def __call__(self, tensor):
            import torch

            return torch.zeros(len(tensor))

        def parameters(self):
            return []

    class FakeTree:
        def predict_proba(self, values):
            return np.column_stack([np.full(len(values), 0.8), np.full(len(values), 0.2)])

    class FakeScaler:
        def transform(self, values):
            return values

    monkeypatch.setattr(
        "brflcf.final_model_analysis.fused_probability",
        lambda fitted, X, weight: np.full(len(X), 0.2),
    )
    fitted = {
        "model": FakeModel(),
        "tree_model": FakeTree(),
        "scaler": FakeScaler(),
        "device": __import__("torch").device("cpu"),
    }
    result = inference_benchmark(fitted, np.zeros((8, 2), dtype=np.float32), 0.2, 2)
    assert set(result["Model"]) == {"RF", "L-Conformer", "B-RF-LCF"}
