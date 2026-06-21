param(
    [string]$CoreDir = "",
    [string]$OutputDir = ".\B-RF-LCF-Submission",
    [string]$CachePath = ".\data\new_zealand_case\environmental_samples.parquet",
    [string]$RawRasterDir = "",
    [string]$TargetSpecies = "nz05",
    [ValidateSet("core", "ablation", "baselines", "robustness", "summary", "interpretation")]
    [string]$StartStage = "core",
    [ValidateSet("core", "ablation", "baselines", "robustness", "summary", "interpretation")]
    [string]$StopAfterStage = "interpretation",
    [int]$BaselineTrials = 8,
    [int]$Epochs = 60
)

$ErrorActionPreference = "Stop"

$stages = @("core", "ablation", "baselines", "robustness", "summary", "interpretation")
$startIndex = $stages.IndexOf($StartStage)
$stopIndex = $stages.IndexOf($StopAfterStage)
if ($startIndex -gt $stopIndex) {
    throw "StartStage must not occur after StopAfterStage."
}

function Test-Stage([string]$Name) {
    $index = $stages.IndexOf($Name)
    return $index -ge $startIndex -and $index -le $stopIndex
}

function Invoke-Python([string[]]$Arguments) {
    & python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed: python $($Arguments -join ' ')"
    }
}

if (-not $CoreDir) {
    $CoreDir = Join-Path $OutputDir "core_b_rf_lcf"
}

$baselineDir = Join-Path $OutputDir "same_split_baselines"
$componentAblationDir = Join-Path $OutputDir "component_ablation"
$robustness242 = Join-Path $OutputDir "robustness_seed_242"
$robustness342 = Join-Path $OutputDir "robustness_seed_342"
$tablesDir = Join-Path $OutputDir "submission_tables"
$interpretationDir = Join-Path $OutputDir "b_rf_lcf_interpretation"
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

if (Test-Stage "core") {
    Write-Host "Stage 1/6: B-RF-LCF spatial outer-CV core experiment"
    Invoke-Python @(
        ".\scripts\run_residual_experiment.py",
        "--cache-path", $CachePath,
        "--output-dir", $CoreDir,
        "--outer-folds", "5",
        "--inner-folds", "2",
        "--background-repeats", "1",
        "--epochs", "$Epochs",
        "--seed", "142",
        "--save-predictions"
    )
}

if (Test-Stage "ablation") {
    Write-Host "Stage 2/6: full B-RF-LCF component ablation"
    Invoke-Python @(
        ".\scripts\run_component_ablation.py",
        "--cache-path", $CachePath,
        "--output-dir", $componentAblationDir,
        "--outer-folds", "5",
        "--inner-folds", "2",
        "--epochs", "$Epochs",
        "--seed", "142"
    )
}

if (Test-Stage "baselines") {
    Write-Host "Stage 3/6: same-split competitive baselines"
    Invoke-Python @(
        ".\scripts\run_experiment.py",
        "--cache-path", $CachePath,
        "--output-dir", $baselineDir,
        "--models", "XGB", "BRT", "LASSO", "MAXENT",
        "--outer-protocol", "spatial",
        "--outer-folds", "5",
        "--inner-folds", "2",
        "--background-repeats", "1",
        "--baseline-optuna-trials", "$BaselineTrials",
        "--seed", "142"
    )
}

if (Test-Stage "robustness") {
    Write-Host "Stage 4/6: two additional prespecified random seeds"
    foreach ($run in @(
        @{ Seed = "242"; Directory = $robustness242 },
        @{ Seed = "342"; Directory = $robustness342 }
    )) {
        Invoke-Python @(
            ".\scripts\run_residual_experiment.py",
            "--cache-path", $CachePath,
            "--output-dir", $run.Directory,
            "--outer-folds", "5",
            "--inner-folds", "2",
            "--background-repeats", "1",
            "--epochs", "$Epochs",
            "--seed", $run.Seed
        )
    }
}

if (Test-Stage "summary") {
    Write-Host "Stage 5/6: submission tables, confidence intervals, and paired statistics"
    Invoke-Python @(
        ".\scripts\build_submission_tables.py",
        "--core-dir", $CoreDir,
        "--baseline-dir", $baselineDir,
        "--robustness-dirs", $robustness242, $robustness342,
        "--output-dir", $tablesDir
    )
}

if (Test-Stage "interpretation") {
    Write-Host "Stage 6/6: B-RF-LCF interpretation and optional map"
    $arguments = @(
        ".\scripts\run_final_model_analysis.py",
        "--cache-path", $CachePath,
        "--output-dir", $interpretationDir,
        "--species", $TargetSpecies,
        "--epochs", "$Epochs",
        "--seed", "142",
        "--run-shap"
    )
    if ($RawRasterDir) {
        $arguments += @("--raster-dir", $RawRasterDir)
    }
    Invoke-Python $arguments
}

Write-Host "Completed: $OutputDir"
