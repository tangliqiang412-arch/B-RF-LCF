param(
    [string]$SubmissionDir = ".\B-RF-LCF-Submission",
    [string]$CachePath = ".\data\new_zealand_case\environmental_samples.parquet",
    [string]$ReferenceDir = "",
    [ValidateSet("block50", "block150", "ratio5", "ratio20", "report")]
    [string]$StartVariant = "block50",
    [ValidateSet("block50", "block150", "ratio5", "ratio20", "report")]
    [string]$StopAfterVariant = "report",
    [int]$Epochs = 60,
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
$variants = @("block50", "block150", "ratio5", "ratio20", "report")
$startIndex = $variants.IndexOf($StartVariant)
$stopIndex = $variants.IndexOf($StopAfterVariant)
if ($startIndex -gt $stopIndex) {
    throw "StartVariant must not occur after StopAfterVariant."
}

function Test-Variant([string]$Name) {
    $index = $variants.IndexOf($Name)
    return $index -ge $startIndex -and $index -le $stopIndex
}

function Invoke-Python([string[]]$Arguments) {
    & python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed: python $($Arguments -join ' ')"
    }
}

if (-not $ReferenceDir) {
    $ReferenceDir = Join-Path $SubmissionDir "core_b_rf_lcf"
}
$referenceResults = Join-Path $ReferenceDir "species_level_results.csv"
if (-not (Test-Path -LiteralPath $referenceResults)) {
    throw "Reference results not found: $referenceResults"
}

$root = Join-Path $SubmissionDir "protocol_sensitivity"
$block50 = Join-Path $root "block_50km_ratio10"
$block150 = Join-Path $root "block_150km_ratio10"
$ratio5 = Join-Path $root "block_100km_ratio5"
$ratio20 = Join-Path $root "block_100km_ratio20"
$reports = Join-Path $root "reports"
New-Item -ItemType Directory -Force -Path $root | Out-Null

$common = @(
    "--cache-path", $CachePath,
    "--outer-folds", "5",
    "--inner-folds", "2",
    "--background-repeats", "1",
    "--epochs", "$Epochs",
    "--seed", "142"
)
if ($Quick) {
    $common += @("--quick", "--species-limit", "2")
}

if (Test-Variant "block50") {
    Write-Host "Protocol 1/4: 50 km blocks, background ratio 1:10"
    Invoke-Python (@(".\scripts\run_residual_experiment.py", "--output-dir", $block50, "--block-size-km", "50", "--background-ratio", "10") + $common)
}
if (Test-Variant "block150") {
    Write-Host "Protocol 2/4: 150 km blocks, background ratio 1:10"
    Invoke-Python (@(".\scripts\run_residual_experiment.py", "--output-dir", $block150, "--block-size-km", "150", "--background-ratio", "10") + $common)
}
if (Test-Variant "ratio5") {
    Write-Host "Protocol 3/4: 100 km blocks, background ratio 1:5"
    Invoke-Python (@(".\scripts\run_residual_experiment.py", "--output-dir", $ratio5, "--block-size-km", "100", "--background-ratio", "5") + $common)
}
if (Test-Variant "ratio20") {
    Write-Host "Protocol 4/4: 100 km blocks, background ratio 1:20"
    Invoke-Python (@(".\scripts\run_residual_experiment.py", "--output-dir", $ratio20, "--block-size-km", "100", "--background-ratio", "20") + $common)
}
if (Test-Variant "report") {
    Write-Host "Building paired protocol-sensitivity report"
    Invoke-Python @(
        ".\scripts\run_extended_validation.py", "sensitivity",
        "--reference-dir", $ReferenceDir,
        "--variant", "block_50km", $block50,
        "--variant", "block_150km", $block150,
        "--variant", "background_ratio_5", $ratio5,
        "--variant", "background_ratio_20", $ratio20,
        "--output-dir", $reports,
        "--bootstrap-resamples", "10000",
        "--seed", "142"
    )
}

Write-Host "Completed B-RF-LCF protocol sensitivity: $root"
