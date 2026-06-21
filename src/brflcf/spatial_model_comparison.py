"""Generate directly comparable full-data spatial predictions for all paper models."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio as rio
import torch
from matplotlib.colors import LinearSegmentedColormap
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds

from brflcf.experiment import (
    BIO_COLS,
    fit_baseline,
    load_and_extract_data,
    make_spatial_groups,
    predict_baseline,
    predict_tl_components,
    prepare_species_dataset,
    seed_everything,
)
from brflcf.final_model_analysis import fit_final_predictor


MODEL_ORDER = ["B-RF-LCF", "Random Forest", "L-Conformer", "XGBoost", "BRT", "MaxEnt", "Lasso"]
BASELINE_NAMES = {
    "XGBoost": "XGB",
    "BRT": "BRT",
    "MaxEnt": "MAXENT",
    "Lasso": "LASSO",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--raster-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--species", default="nz05")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--inner-folds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--background-ratio", type=int, default=10)
    parser.add_argument("--thin-size-km", type=float, default=1.0)
    parser.add_argument("--block-size-km", type=float, default=100.0)
    parser.add_argument("--margin-degrees", type=float, default=1.0)
    parser.add_argument("--map-batch-size", type=int, default=8192)
    parser.add_argument("--window-rows", type=int, default=128)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def neural_probability(fitted: dict[str, Any], values: np.ndarray) -> np.ndarray:
    scaled = fitted["scaler"].transform(values).astype(np.float32)
    fitted["model"].eval()
    with torch.no_grad():
        tensor = torch.from_numpy(scaled).to(fitted["device"])
        return torch.sigmoid(fitted["model"](tensor)).cpu().numpy()


def rf_probability(fitted: dict[str, Any], values: np.ndarray) -> np.ndarray:
    scaled = fitted["scaler"].transform(values).astype(np.float32)
    return fitted["tree_model"].predict_proba(scaled)[:, 1]


def fused_probability(
    fitted: dict[str, Any], values: np.ndarray, blend_weight: float
) -> np.ndarray:
    neural, rf = predict_tl_components(fitted, values)
    return (1.0 - blend_weight) * rf + blend_weight * neural


def fit_predictors(args: argparse.Namespace):
    seed_everything(args.seed)
    master = load_and_extract_data(args.base_dir, args.cache_path)
    data = prepare_species_dataset(
        master,
        args.species,
        args.background_ratio,
        args.thin_size_km * 1000.0,
        args.seed,
    )
    X = data[BIO_COLS].to_numpy(dtype=np.float32)
    y = data["label"].to_numpy(dtype=int)

    final_args = argparse.Namespace(
        base_dir=args.base_dir,
        cache_path=args.cache_path,
        species=args.species,
        epochs=args.epochs,
        inner_folds=args.inner_folds,
        seed=args.seed,
    )
    _, _, _, fitted, blend_weight, params = fit_final_predictor(final_args)

    predictors: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "B-RF-LCF": lambda values: fused_probability(fitted, values, blend_weight),
        "Random Forest": lambda values: rf_probability(fitted, values),
        "L-Conformer": lambda values: neural_probability(fitted, values),
    }
    baseline_metadata = {}
    for display_name, model_name in BASELINE_NAMES.items():
        baseline = fit_baseline(model_name, X, y, args.seed)
        predictors[display_name] = lambda values, current=baseline: predict_baseline(current, values)
        baseline_metadata[display_name] = model_name
    metadata = {
        "species": args.species,
        "n_samples": len(data),
        "n_presence": int(np.sum(y == 1)),
        "n_background": int(np.sum(y == 0)),
        "b_rf_lcf_weight": blend_weight,
        "b_rf_lcf_parameters": params,
        "baseline_implementations": baseline_metadata,
        "scope": (
            "Illustrative full-data spatial comparison. These maps are not independent "
            "performance evidence and do not replace outer-fold evaluation."
        ),
    }
    return data, predictors, metadata


def focus_window(data, source: rio.DatasetReader, margin_degrees: float) -> Window:
    bounds = (
        float(data["Longitude"].min() - margin_degrees),
        float(data["Latitude"].min() - margin_degrees),
        float(data["Longitude"].max() + margin_degrees),
        float(data["Latitude"].max() + margin_degrees),
    )
    window = from_bounds(*bounds, transform=source.transform).round_offsets().round_lengths()
    return window.intersection(Window(0, 0, source.width, source.height))


def predict_maps(args: argparse.Namespace, data, predictors) -> dict[str, Path]:
    paths = [args.raster_dir / f"bio{i}.tif" for i in range(1, 20)]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing environmental rasters: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    map_paths = {
        model: args.output_dir / f"{model.lower().replace(' ', '_').replace('-', '_')}_suitability.tif"
        for model in MODEL_ORDER
    }
    difference_path = args.output_dir / "b_rf_lcf_minus_random_forest.tif"

    with ExitStack() as stack:
        sources = [stack.enter_context(rio.open(path)) for path in paths]
        reference = sources[0]
        for source in sources[1:]:
            if source.shape != reference.shape or source.transform != reference.transform:
                raise ValueError(f"Raster grid does not match bio1.tif: {source.name}")
        focus = focus_window(data, reference, args.margin_degrees)
        width, height = int(focus.width), int(focus.height)
        profile = reference.profile.copy()
        profile.update(
            width=width,
            height=height,
            transform=reference.window_transform(focus),
            dtype="float32",
            count=1,
            nodata=np.nan,
            compress="deflate",
            tiled=True,
        )
        outputs = {
            model: stack.enter_context(rio.open(path, "w", **profile))
            for model, path in map_paths.items()
        }
        difference_output = stack.enter_context(rio.open(difference_path, "w", **profile))

        for row_offset in range(0, height, args.window_rows):
            rows = min(args.window_rows, height - row_offset)
            relative_window = Window(0, row_offset, width, rows)
            source_window = Window(focus.col_off, focus.row_off + row_offset, width, rows)
            layers = []
            valid = np.ones((rows, width), dtype=bool)
            for source in sources:
                layer = source.read(1, window=source_window).astype(np.float32)
                layer_valid = np.isfinite(layer)
                if source.nodata is not None:
                    layer_valid &= ~np.isclose(layer, source.nodata)
                layers.append(layer)
                valid &= layer_valid
            matrix = np.stack(layers, axis=-1)[valid]
            chunks = {model: np.full((rows, width), np.nan, dtype=np.float32) for model in MODEL_ORDER}
            for model, predictor in predictors.items():
                parts = [
                    predictor(matrix[start : start + args.map_batch_size]).astype(np.float32)
                    for start in range(0, len(matrix), args.map_batch_size)
                ]
                if parts:
                    chunks[model][valid] = np.concatenate(parts)
                outputs[model].write(chunks[model], 1, window=relative_window)
            difference_output.write(
                chunks["B-RF-LCF"] - chunks["Random Forest"], 1, window=relative_window
            )
            print(f"Completed raster rows {row_offset + rows:,} / {height:,}")
    map_paths["B-RF-LCF minus Random Forest"] = difference_path
    return map_paths


def preview(path: Path, max_pixels: int = 1600):
    with rio.open(path) as source:
        scale = max(1.0, source.width / max_pixels, source.height / max_pixels)
        width = max(1, int(source.width / scale))
        height = max(1, int(source.height / scale))
        values = source.read(1, out_shape=(height, width), resampling=Resampling.average)
        return values, source.bounds


def plot_comparison(map_paths: dict[str, Path], output_dir: Path, dpi: int) -> None:
    cmap = LinearSegmentedColormap.from_list(
        "suitability", ["#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"]
    )
    cmap.set_bad("white")
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.7), constrained_layout=True)
    image = None
    for index, model in enumerate(MODEL_ORDER):
        ax = axes.flat[index]
        values, bounds = preview(map_paths[model])
        extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
        image = ax.imshow(values, cmap=cmap, vmin=0, vmax=1, extent=extent, interpolation="nearest")
        ax.set_title(f"{chr(65 + index)}  {model}", loc="left", fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.55)
            spine.set_color("#4B5563")
    difference_ax = axes.flat[-1]
    difference, bounds = preview(map_paths["B-RF-LCF minus Random Forest"])
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    difference_limit = max(
        abs(np.nanpercentile(difference, 2)),
        abs(np.nanpercentile(difference, 98)),
        1e-6,
    )
    difference_image = difference_ax.imshow(
        difference,
        cmap="RdBu",
        vmin=-difference_limit,
        vmax=difference_limit,
        extent=extent,
        interpolation="nearest",
    )
    difference_ax.set_title("H  B-RF-LCF minus RF", loc="left", fontsize=9, fontweight="bold")
    difference_ax.set_xticks([])
    difference_ax.set_yticks([])
    fig.colorbar(image, ax=axes[:, :3].ravel().tolist(), shrink=0.72, label="Suitability score")
    fig.colorbar(difference_image, ax=difference_ax, shrink=0.72, label="Suitability difference")
    fig.savefig(output_dir / "b-rf-lcf-all-model-spatial-comparison.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(output_dir / "b-rf-lcf-all-model-spatial-comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data, predictors, metadata = fit_predictors(args)
    metadata["spatial_groups"] = int(
        len(np.unique(make_spatial_groups(data, args.block_size_km * 1000.0)))
    )
    map_paths = predict_maps(args, data, predictors)
    plot_comparison(map_paths, args.output_dir, args.dpi)
    metadata["outputs"] = {model: str(path) for model, path in map_paths.items()}
    (args.output_dir / "spatial_comparison_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Spatial comparison written to: {args.output_dir}")


if __name__ == "__main__":
    main()
