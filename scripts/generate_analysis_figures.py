"""Generate analysis figures with species-level bootstrap 95% confidence intervals."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = ["PR_AUC", "ROC_AUC", "TSS", "F1"]
METRIC_LABELS = {
    "PR_AUC": "PR-AUC",
    "ROC_AUC": "ROC-AUC",
    "TSS": "TSS",
    "F1": "F1",
}
MODELS = [
    "B-RF-LCF",
    "RF-GAM-LC Equal Ensemble",
    "RF-GAM-LC OOF-Weighted Ensemble",
    "RF",
    "L-Conformer",
    "GAM",
]
MODEL_LABELS = {
    "B-RF-LCF": "B-RF-LCF",
    "RF-GAM-LC Equal Ensemble": "RF-GAM-LC\nequal",
    "RF-GAM-LC OOF-Weighted Ensemble": "RF-GAM-LC\nOOF-weighted",
    "RF": "RF",
    "L-Conformer": "L-Conformer",
    "GAM": "GAM",
}
COLORS = {
    "B-RF-LCF": "#6A3D9A",
    "RF-GAM-LC Equal Ensemble": "#1F78B4",
    "RF-GAM-LC OOF-Weighted Ensemble": "#33A02C",
    "RF": "#E31A1C",
    "L-Conformer": "#FF7F00",
    "GAM": "#6B6B6B",
}


def bootstrap_mean(values: np.ndarray, seed: int, samples: int = 5000) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    estimates = np.empty(samples, dtype=float)
    for index in range(samples):
        estimates[index] = np.mean(rng.choice(values, size=len(values), replace=True))
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(np.mean(values)), float(low), float(high)


def style_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def generate_main_figure(main_dir: Path, output_dir: Path) -> None:
    species = pd.read_csv(main_dir / "species_level_results.csv")
    summary = pd.read_csv(main_dir / "model_summary_bootstrap.csv")
    summary = summary[summary["Metric"].isin(METRICS)].set_index(["Model", "Metric"])
    rng = np.random.default_rng(142)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), constrained_layout=True)
    for panel, (ax, metric) in enumerate(zip(axes.flat, METRICS), start=1):
        for y, model in enumerate(MODELS):
            values = species.loc[species["Model"] == model, metric].to_numpy(dtype=float)
            jitter = rng.uniform(-0.14, 0.14, size=len(values))
            ax.scatter(
                values,
                np.full(len(values), y) + jitter,
                color=COLORS[model],
                alpha=0.20,
                s=12,
                linewidths=0,
            )
            row = summary.loc[(model, metric)]
            mean = float(row["Mean"])
            low = float(row["CI95_Low"])
            high = float(row["CI95_High"])
            ax.errorbar(
                mean,
                y,
                xerr=[[mean - low], [high - mean]],
                fmt="o",
                color=COLORS[model],
                ecolor=COLORS[model],
                elinewidth=2.0,
                capsize=3,
                markersize=6,
                zorder=4,
            )
        if metric == "PR_AUC":
            ax.axvline(1 / 11, color="#333333", linestyle="--", linewidth=1.0)
        elif metric == "ROC_AUC":
            ax.axvline(0.5, color="#333333", linestyle="--", linewidth=1.0)
        elif metric == "TSS":
            ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
        ax.set_yticks(range(len(MODELS)), [MODEL_LABELS[model] for model in MODELS])
        ax.invert_yaxis()
        ax.set_xlabel(METRIC_LABELS[metric])
        ax.set_title(f"({chr(64 + panel)}) {METRIC_LABELS[metric]}", loc="left", fontweight="bold")
        style_axes(ax)
    fig.suptitle(
        "Main Bio1-Bio19 comparison: species values, means, and bootstrap 95% CIs",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(output_dir / "Figure_4_Model_Performance.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "Figure_4_Model_Performance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def protocol_sources(archive_dir: Path, main_dir: Path) -> list[tuple[str, Path]]:
    return [
        ("50 km\n1:10", archive_dir / "protocol_sensitivity" / "block_50km_ratio10" / "species_level_results.csv"),
        ("100 km\n1:10", main_dir / "species_level_results.csv"),
        ("150 km\n1:10", archive_dir / "protocol_sensitivity" / "block_150km_ratio10" / "species_level_results.csv"),
        ("100 km\n1:5", archive_dir / "protocol_sensitivity" / "block_100km_ratio5" / "species_level_results.csv"),
        ("100 km\n1:20", archive_dir / "protocol_sensitivity" / "block_100km_ratio20" / "species_level_results.csv"),
    ]


def generate_protocol_figure(archive_dir: Path, main_dir: Path, output_dir: Path) -> None:
    rows = []
    for protocol_index, (label, path) in enumerate(protocol_sources(archive_dir, main_dir)):
        frame = pd.read_csv(path)
        frame = frame[frame["Model"] == "B-RF-LCF"]
        for metric_index, metric in enumerate(METRICS):
            mean, low, high = bootstrap_mean(
                frame[metric].to_numpy(dtype=float), seed=142 + protocol_index * 10 + metric_index
            )
            rows.append({"Protocol": label.replace("\n", " "), "Metric": metric, "Mean": mean, "CI95_Low": low, "CI95_High": high})
    source = pd.DataFrame(rows)
    source.to_csv(output_dir / "Figure_6_Protocol_Sensitivity_source.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)
    labels = [label for label, _ in protocol_sources(archive_dir, main_dir)]
    x = np.arange(len(labels))
    for panel, (ax, metric) in enumerate(zip(axes.flat, METRICS), start=1):
        current = source[source["Metric"] == metric].reset_index(drop=True)
        mean = current["Mean"].to_numpy()
        low = current["CI95_Low"].to_numpy()
        high = current["CI95_High"].to_numpy()
        colors = ["#6A3D9A" if index == 1 else "#4C78A8" for index in range(len(x))]
        ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="none", ecolor="#333333", capsize=4, elinewidth=1.6)
        ax.scatter(x, mean, c=colors, s=54, zorder=3)
        ax.set_xticks(x, labels)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(f"({chr(64 + panel)}) {METRIC_LABELS[metric]}", loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("Protocol sensitivity: means and species-level bootstrap 95% CIs", fontsize=13, fontweight="bold")
    fig.savefig(output_dir / "Figure_6_Protocol_Sensitivity.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "Figure_6_Protocol_Sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_seed_figure(archive_dir: Path, main_dir: Path, output_dir: Path) -> None:
    sources = [
        (142, main_dir / "species_level_results.csv"),
        (242, archive_dir / "robustness_seed_242" / "species_level_results.csv"),
        (342, archive_dir / "robustness_seed_342" / "species_level_results.csv"),
    ]
    rows = []
    for seed_index, (seed, path) in enumerate(sources):
        frame = pd.read_csv(path)
        frame = frame[frame["Model"] == "B-RF-LCF"]
        for metric_index, metric in enumerate(METRICS):
            mean, low, high = bootstrap_mean(
                frame[metric].to_numpy(dtype=float), seed=1420 + seed_index * 10 + metric_index
            )
            rows.append({"Seed": seed, "Metric": metric, "Mean": mean, "CI95_Low": low, "CI95_High": high})
    source = pd.DataFrame(rows)
    source.to_csv(output_dir / "Figure_12_Seed_Robustness_source.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.3), constrained_layout=True)
    x = np.arange(len(sources))
    labels = [str(seed) for seed, _ in sources]
    for panel, (ax, metric) in enumerate(zip(axes.flat, METRICS), start=1):
        current = source[source["Metric"] == metric].reset_index(drop=True)
        mean = current["Mean"].to_numpy()
        low = current["CI95_Low"].to_numpy()
        high = current["CI95_High"].to_numpy()
        ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="none", ecolor="#333333", capsize=4, elinewidth=1.8)
        ax.scatter(x, mean, color="#6A3D9A", s=60, zorder=3)
        ax.set_xticks(x, labels)
        ax.set_xlabel("Random seed")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(f"({chr(64 + panel)}) {METRIC_LABELS[metric]}", loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("Seed robustness: means and species-level bootstrap 95% CIs", fontsize=13, fontweight="bold")
    fig.savefig(output_dir / "Figure_12_Seed_Robustness.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "Figure_12_Seed_Robustness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlepad": 7})
    generate_main_figure(args.main_dir, args.output_dir)
    generate_protocol_figure(args.archive_dir, args.main_dir, args.output_dir)
    generate_seed_figure(args.archive_dir, args.main_dir, args.output_dir)


if __name__ == "__main__":
    main()
