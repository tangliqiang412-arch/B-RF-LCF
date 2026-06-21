"""Interpret and map the final B-RF-LCF predictor."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio as rio
import torch
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds
from sklearn.metrics import average_precision_score

from brflcf.experiment import (
    BIO_COLS,
    fit_tl,
    load_and_extract_data,
    predict_tl_components,
    prepare_species_dataset,
    seed_everything,
)
from brflcf.residual_experiment import (
    fixed_l_conformer_params,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--species", default="nz05")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--inner-folds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--permutation-repeats", type=int, default=20)
    parser.add_argument("--response-points", type=int, default=50)
    parser.add_argument("--run-shap", action="store_true")
    parser.add_argument("--shap-background", type=int, default=40)
    parser.add_argument("--shap-samples", type=int, default=60)
    parser.add_argument("--shap-prediction-batch-size", type=int, default=2048)
    parser.add_argument("--raster-dir", type=Path, default=None)
    parser.add_argument("--map-batch-size", type=int, default=8192)
    parser.add_argument("--benchmark-repeats", type=int, default=30)
    return parser.parse_args()


def fused_probability(
    fitted: dict[str, Any], X: np.ndarray, blend_weight: float
) -> np.ndarray:
    neural, rf = predict_tl_components(fitted, X)
    return (1.0 - blend_weight) * rf + blend_weight * neural


def batched_fused_probability(
    fitted: dict[str, Any],
    X: np.ndarray,
    blend_weight: float,
    batch_size: int,
) -> np.ndarray:
    """Bound accelerator memory use for explainers that create large batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    values = np.asarray(X, dtype=np.float32)
    return np.concatenate(
        [
            fused_probability(fitted, values[start : start + batch_size], blend_weight)
            for start in range(0, len(values), batch_size)
        ]
    )


def fit_final_predictor(args: argparse.Namespace):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    master = load_and_extract_data(args.base_dir, args.cache_path)
    data = prepare_species_dataset(master, args.species, 10, 1000.0, args.seed)
    X = data[BIO_COLS].to_numpy(dtype=np.float32)
    y = data["label"].to_numpy(dtype=int)
    params = fixed_l_conformer_params(args.epochs)
    fitted = fit_tl(X, y, params, device, args.seed)
    return data, X, y, fitted, 0.5, params


def permutation_importance(
    fitted: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    blend_weight: float,
    repeats: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    baseline = average_precision_score(y, fused_probability(fitted, X, blend_weight))
    records = []
    for feature_index, feature in enumerate(BIO_COLS):
        drops = []
        for _ in range(repeats):
            permuted = X.copy()
            permuted[:, feature_index] = rng.permutation(permuted[:, feature_index])
            score = average_precision_score(
                y, fused_probability(fitted, permuted, blend_weight)
            )
            drops.append(baseline - score)
        records.append(
            {
                "Feature": feature,
                "Baseline_PR_AUC": baseline,
                "Mean_PR_AUC_Drop": np.mean(drops),
                "SD_PR_AUC_Drop": np.std(drops, ddof=1),
            }
        )
    return pd.DataFrame(records).sort_values("Mean_PR_AUC_Drop", ascending=False)


def response_curves(
    fitted: dict[str, Any], X: np.ndarray, blend_weight: float, points: int
) -> pd.DataFrame:
    reference = np.median(X, axis=0)
    records = []
    for feature_index, feature in enumerate(BIO_COLS):
        values = np.linspace(
            np.quantile(X[:, feature_index], 0.02),
            np.quantile(X[:, feature_index], 0.98),
            points,
        )
        scenarios = np.repeat(reference[None, :], points, axis=0).astype(np.float32)
        scenarios[:, feature_index] = values
        probability = fused_probability(fitted, scenarios, blend_weight)
        records.extend(
            {
                "Feature": feature,
                "Feature_Value": value,
                "Fused_Probability": prediction,
            }
            for value, prediction in zip(values, probability)
        )
    return pd.DataFrame(records)


def inference_benchmark(
    fitted: dict[str, Any],
    X: np.ndarray,
    blend_weight: float,
    repeats: int,
) -> pd.DataFrame:
    sample = X[: min(2048, len(X))]
    scaled = fitted["scaler"].transform(sample).astype(np.float32)
    tensor = torch.from_numpy(scaled).to(fitted["device"])
    fitted["model"].eval()

    def synchronize() -> None:
        if fitted["device"].type == "cuda":
            torch.cuda.synchronize()

    records = []
    for name, function in [
        (
            "RF",
            lambda: fitted["tree_model"].predict_proba(scaled)[:, 1],
        ),
        (
            "L-Conformer",
            lambda: _neural_probability(fitted["model"], tensor),
        ),
        (
            "B-RF-LCF",
            lambda: fused_probability(fitted, sample, blend_weight),
        ),
    ]:
        function()
        synchronize()
        durations = []
        for _ in range(repeats):
            start = time.perf_counter()
            function()
            synchronize()
            durations.append(time.perf_counter() - start)
        mean_seconds = float(np.mean(durations))
        records.append(
            {
                "Model": name,
                "Samples": len(sample),
                "Repeats": repeats,
                "Mean_Seconds": mean_seconds,
                "SD_Seconds": float(np.std(durations, ddof=1)),
                "Samples_Per_Second": len(sample) / mean_seconds,
                "Trainable_Parameters": (
                    sum(parameter.numel() for parameter in fitted["model"].parameters())
                    if name in {"L-Conformer", "B-RF-LCF"}
                    else 0
                ),
            }
        )
    return pd.DataFrame(records)


def _neural_probability(model: torch.nn.Module, tensor: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(tensor)).cpu().numpy()


def run_shap_analysis(
    fitted: dict[str, Any],
    X: np.ndarray,
    blend_weight: float,
    output_dir: Path,
    background_size: int,
    sample_size: int,
    prediction_batch_size: int,
    seed: int,
) -> None:
    import shap

    rng = np.random.default_rng(seed)
    background_index = rng.choice(len(X), size=min(background_size, len(X)), replace=False)
    sample_index = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    explainer = shap.KernelExplainer(
        lambda values: batched_fused_probability(
            fitted,
            np.asarray(values, dtype=np.float32),
            blend_weight,
            prediction_batch_size,
        ),
        X[background_index],
    )
    values = np.asarray(explainer.shap_values(X[sample_index], nsamples="auto"))
    np.savez_compressed(
        output_dir / "b_rf_lcf_shap_values.npz",
        shap_values=values,
        explained_values=X[sample_index],
        feature_names=np.asarray(BIO_COLS),
    )
    pd.DataFrame(
        {
            "Feature": BIO_COLS,
            "Mean_Absolute_SHAP": np.mean(np.abs(values), axis=0),
        }
    ).sort_values("Mean_Absolute_SHAP", ascending=False).to_csv(
        output_dir / "b_rf_lcf_shap_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )


def spatial_map(
    fitted: dict[str, Any],
    data: pd.DataFrame,
    raster_dir: Path,
    blend_weight: float,
    output_dir: Path,
    batch_size: int,
) -> None:
    paths = [raster_dir / f"bio{i}.tif" for i in range(1, 20)]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing environmental rasters: {missing}")
    margin = 1.0
    focus_bounds = (
        float(data["Longitude"].min() - margin),
        float(data["Latitude"].min() - margin),
        float(data["Longitude"].max() + margin),
        float(data["Latitude"].max() + margin),
    )
    sources = [rio.open(path) for path in paths]
    try:
        reference = sources[0]
        focus = from_bounds(*focus_bounds, transform=reference.transform)
        focus = focus.round_offsets().round_lengths()
        focus = focus.intersection(Window(0, 0, reference.width, reference.height))
        width, height = int(focus.width), int(focus.height)
        transform = reference.window_transform(focus)
        profile = reference.profile.copy()
        profile.update(
            width=width,
            height=height,
            transform=transform,
            dtype="float32",
            count=1,
            nodata=np.nan,
            compress="deflate",
            tiled=True,
        )
        output_path = output_dir / "b_rf_lcf_suitability.tif"
        with rio.open(output_path, "w", **profile) as destination:
            for row_offset in range(0, height, 128):
                rows = min(128, height - row_offset)
                relative_window = Window(0, row_offset, width, rows)
                source_window = Window(
                    focus.col_off,
                    focus.row_off + row_offset,
                    width,
                    rows,
                )
                layers = []
                valid = np.ones((rows, width), dtype=bool)
                for source in sources:
                    if source.shape != reference.shape or source.transform != reference.transform:
                        raise ValueError(f"Raster grid does not match bio1.tif: {source.name}")
                    layer = source.read(1, window=source_window).astype(np.float32)
                    layer_valid = np.isfinite(layer)
                    if source.nodata is not None:
                        layer_valid &= ~np.isclose(layer, source.nodata)
                    layers.append(layer)
                    valid &= layer_valid
                chunk = np.full((rows, width), np.nan, dtype=np.float32)
                matrix = np.stack(layers, axis=-1)[valid]
                predictions = []
                for start in range(0, len(matrix), batch_size):
                    predictions.append(
                        fused_probability(
                            fitted, matrix[start : start + batch_size], blend_weight
                        ).astype(np.float32)
                    )
                if predictions:
                    chunk[valid] = np.concatenate(predictions)
                destination.write(chunk, 1, window=relative_window)
    finally:
        for source in sources:
            source.close()

    with rio.open(output_path) as mapped:
        scale = max(1.0, mapped.width / 2000, mapped.height / 2000)
        preview_width = max(1, int(mapped.width / scale))
        preview_height = max(1, int(mapped.height / scale))
        predictions = mapped.read(
            1,
            out_shape=(preview_height, preview_width),
            resampling=Resampling.average,
        )
        bounds = mapped.bounds
        extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    plt.figure(figsize=(8, 8))
    plt.imshow(predictions, cmap="viridis", vmin=0, vmax=1, extent=extent)
    plt.colorbar(label="Predicted suitability")
    plt.title("B-RF-LCF suitability")
    plt.tight_layout()
    plt.savefig(output_dir / "b_rf_lcf_suitability.png", dpi=300)
    plt.close()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, X, y, fitted, blend_weight, params = fit_final_predictor(args)
    permutation_importance(
        fitted, X, y, blend_weight, args.permutation_repeats, args.seed
    ).to_csv(
        args.output_dir / "b_rf_lcf_permutation_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    response_curves(fitted, X, blend_weight, args.response_points).to_csv(
        args.output_dir / "b_rf_lcf_response_curves.csv",
        index=False,
        encoding="utf-8-sig",
    )
    inference_benchmark(fitted, X, blend_weight, args.benchmark_repeats).to_csv(
        args.output_dir / "b_rf_lcf_inference_benchmark.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "species": args.species,
        "n_samples": len(data),
        "n_presence": int(np.sum(y == 1)),
        "blend_weight": blend_weight,
        "weight_selected_from": "prespecified balanced late fusion",
        "interpretation_scope": "descriptive; not used as performance evidence",
        "parameters": params,
    }
    (args.output_dir / "b_rf_lcf_analysis_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.run_shap:
        run_shap_analysis(
            fitted,
            X,
            blend_weight,
            args.output_dir,
            args.shap_background,
            args.shap_samples,
            args.shap_prediction_batch_size,
            args.seed,
        )
    if args.raster_dir:
        spatial_map(
            fitted,
            data,
            args.raster_dir,
            blend_weight,
            args.output_dir,
            args.map_batch_size,
        )
    print(f"Final-model analysis written to: {args.output_dir}")


if __name__ == "__main__":
    main()
