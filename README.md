# B-RF-LCF

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20785573.svg)](https://doi.org/10.5281/zenodo.20785573)

Balanced RF-anchored L-Conformer Fusion (B-RF-LCF) is a species distribution
model that combines a Random Forest anchor with an L-Conformer complementary
branch through fixed equal-weight probability fusion. The repository contains
the implementation, processed New Zealand benchmark table, spatial validation
workflow, component ablation, baseline comparisons, robustness analyses, and
interpretability utilities used for the associated manuscript.

## Method at a glance

- Random Forest anchor fitted to all 19 BioClim covariates.
- LassoCV feature selection followed by feature-token embedding, Conv1D local
  smoothing, and a Transformer encoder.
- Class-weighted focal loss for the neural branch.
- Fixed balanced late fusion: `0.5 * P_RF + 0.5 * P_LC`.
- One-record-per-1-km-cell thinning and outer spatial-block cross-validation.
- Hyperparameter and threshold selection restricted to outer-training data.

## Repository layout

```text
data/new_zealand_case/  Processed benchmark feature table and provenance notes
scripts/                Reproduction entry points
src/brflcf/             Model and experiment implementation
tests/                  Unit and workflow tests
.github/workflows/      Continuous-integration tests
```

## Installation

Python 3.11 is recommended. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,baselines,analysis]"
python -m pytest -q
```

CUDA is optional. PyTorch uses the installed CPU or CUDA build automatically.
MaxEnt comparisons require the optional `elapid` dependency.

## Reproduce the manuscript experiments

Run the six-stage workflow from the repository root:

```powershell
.\scripts\run_b_rf_lcf_submission_experiments.cmd `
  -OutputDir ".\B-RF-LCF-Submission" `
  -TargetSpecies nz05
```

The stages are `core`, `ablation`, `baselines`, `robustness`, `summary`, and
`interpretation`. The default protocol uses up to five 100-km outer spatial
folds, two inner folds, 60 neural epochs, seed 142, and eight Optuna trials for
the tuned baselines.

To resume after an interruption, start at the first unfinished stage while
keeping the same output directory:

```powershell
.\scripts\run_b_rf_lcf_submission_experiments.cmd `
  -OutputDir ".\B-RF-LCF-Submission" `
  -StartStage baselines
```

To execute only a range of stages, also pass `-StopAfterStage`, for example:

```powershell
.\scripts\run_b_rf_lcf_submission_experiments.cmd `
  -OutputDir ".\B-RF-LCF-Submission" `
  -StartStage summary `
  -StopAfterStage interpretation
```

## Protocol sensitivity

After the reference `core` stage is complete, reproduce the 50-km and 150-km
spatial-block analyses and the 1:5 and 1:20 background-ratio analyses:

```powershell
.\scripts\run_b_rf_lcf_protocol_sensitivity.cmd `
  -SubmissionDir ".\B-RF-LCF-Submission"
```

Use `-StartVariant` to resume at `block50`, `block150`, `ratio5`, `ratio20`, or
`report`. `-Quick` runs a two-species smoke test and must not be used for paper
results.

## Optional national prediction maps

Raw Bio1-Bio19 GeoTIFF files are not redistributed. When they are available
locally, generate the multi-model spatial comparison with:

```powershell
python .\scripts\run_spatial_model_comparison.py `
  --cache-path .\data\new_zealand_case\environmental_samples.parquet `
  --raster-dir "D:\path\to\bioclim_rasters" `
  --output-dir .\B-RF-LCF-Submission\spatial_comparison `
  --species nz05 `
  --dpi 600
```

## Data and reproducibility

The bundled Parquet file contains the processed 52-species New Zealand
benchmark used by the scripts. It combines occurrence records from the NCEAS
SDM benchmark described by Elith et al. (2006), generated background points,
projected and geographic coordinates, and extracted WorldClim 2 Bio1-Bio19
values. See [`data/new_zealand_case/README.md`](data/new_zealand_case/README.md)
for provenance and limitations.

All output directories are ignored by Git. Random seeds and evaluation rules
are explicit in the scripts. Exact results can still vary slightly across
hardware, BLAS, CUDA, PyTorch, and tree-library versions; the tested package
versions are recorded in `requirements-lock.txt`.

## Citation

Please cite the archived `v1.0.0` software release using
[https://doi.org/10.5281/zenodo.20785573](https://doi.org/10.5281/zenodo.20785573).
Complete citation metadata are provided in `CITATION.cff`.
