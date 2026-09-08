"""Check whether Liblinear warnings change selected Elith features.

This diagnostic repeats only the deterministic L1 feature-selection step used
by RF/L-Conformer preprocessing. It compares the frozen 3,000-iteration result
with a 10,000-iteration sensitivity fit for every final and inner-OOF training
unit in the Elith-13 benchmark. It does not train or overwrite any
experiment model.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

from brflcf.experiment import (
    make_spatial_groups,
    prepare_species_dataset,
    valid_inner_splits,
)
from brflcf.comparative_experiments import encode_elith_for_tl, load_elith_data


def fit_selector(
    X: np.ndarray, y: np.ndarray, seed: int, max_iter: int
) -> tuple[np.ndarray, float, int]:
    scaled = StandardScaler().fit_transform(X)
    minority_count = int(np.bincount(y.astype(int), minlength=2).min())
    if minority_count < 2:
        return np.arange(X.shape[1]), float("nan"), 0
    selector = LogisticRegressionCV(
        Cs=10,
        cv=min(3, minority_count),
        penalty="l1",
        solver="liblinear",
        class_weight="balanced",
        scoring="average_precision",
        max_iter=max_iter,
        random_state=seed,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        selector.fit(scaled, y)
    selected = np.flatnonzero(selector.coef_.ravel() != 0)
    if not len(selected):
        selected = np.arange(X.shape[1])
    warning_count = sum(
        issubclass(item.category, ConvergenceWarning) for item in caught
    )
    return selected, float(selector.C_[0]), int(warning_count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-po", type=Path, required=True)
    parser.add_argument("--train-bg", type=Path, required=True)
    parser.add_argument("--test-env", type=Path, required=True)
    parser.add_argument("--test-pa", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=142)
    args = parser.parse_args()

    master, _, test_pa = load_elith_data(
        args.train_po, args.train_bg, args.test_env, args.test_pa
    )
    species_names = sorted(
        column
        for column in test_pa.columns
        if column.startswith("nz") and column[2:].isdigit()
    )
    rows: list[dict[str, object]] = []
    for species_name in species_names:
        current = prepare_species_dataset(
            master,
            species_name,
            background_ratio=10,
            thin_size_m=1000,
            repeat_seed=args.seed,
        )
        X = encode_elith_for_tl(current)
        y = current["label"].to_numpy(dtype=int)
        groups = make_spatial_groups(current, 100_000)
        splits = valid_inner_splits(
            X,
            y,
            groups,
            requested_splits=2,
            seed=args.seed,
            allow_stratified_fallback=True,
        )
        units = [("final", np.arange(len(y), dtype=int), args.seed)]
        units.extend(
            (f"inner_{fold}", fit_idx, args.seed + fold)
            for fold, (fit_idx, _) in enumerate(splits)
        )
        for unit, indices, unit_seed in units:
            selected_3000, c_3000, warnings_3000 = fit_selector(
                X[indices], y[indices], unit_seed, 3000
            )
            selected_10000, c_10000, warnings_10000 = fit_selector(
                X[indices], y[indices], unit_seed, 10000
            )
            set_3000 = set(selected_3000.tolist())
            set_10000 = set(selected_10000.tolist())
            union = set_3000 | set_10000
            rows.append(
                {
                    "Species": species_name,
                    "Unit": unit,
                    "N_Train": int(len(indices)),
                    "Selected_3000": "|".join(map(str, selected_3000.tolist())),
                    "Selected_10000": "|".join(map(str, selected_10000.tolist())),
                    "N_Selected_3000": int(len(selected_3000)),
                    "N_Selected_10000": int(len(selected_10000)),
                    "Selection_Identical": bool(set_3000 == set_10000),
                    "Selection_Jaccard": float(len(set_3000 & set_10000) / len(union)),
                    "C_3000": c_3000,
                    "C_10000": c_10000,
                    "C_Identical": bool(np.isclose(c_3000, c_10000)),
                    "Warnings_3000": warnings_3000,
                    "Warnings_10000": warnings_10000,
                }
            )
        print(f"{species_name}: checked final + {len(splits)} inner units")

    frame = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    summary = {
        "units_checked": int(len(frame)),
        "units_with_3000_warning": int((frame["Warnings_3000"] > 0).sum()),
        "units_with_10000_warning": int((frame["Warnings_10000"] > 0).sum()),
        "identical_selection_units": int(frame["Selection_Identical"].sum()),
        "different_selection_units": int((~frame["Selection_Identical"]).sum()),
        "identical_c_units": int(frame["C_Identical"].sum()),
        "minimum_selection_jaccard": float(frame["Selection_Jaccard"].min()),
        "mean_selection_jaccard": float(frame["Selection_Jaccard"].mean()),
        "conclusion": (
            "stable" if frame["Selection_Identical"].all() else "sensitivity_detected"
        ),
    }
    args.output_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
