$ErrorActionPreference = "Stop"

# Run from the repository root regardless of invocation location.
Set-Location (Split-Path -Parent $PSScriptRoot)

$Python = Join-Path $PWD ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Repository virtual environment not found."
}

$Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Root = "experiments/queue-$Timestamp"

New-Item -ItemType Directory -Path $Root | Out-Null

$QueueStart = Get-Date

function Invoke-PythonJob {
    param(
        [string]$Name,
        [string[]]$Arguments
    )

    $Start = Get-Date

    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "STARTING: $Name" -ForegroundColor Cyan
    Write-Host "Started: $Start"
    Write-Host "========================================" -ForegroundColor Cyan

    & $Python -u @Arguments

    $ExitCode = $LASTEXITCODE

    if ($ExitCode -ne 0) {
        throw "$Name failed with exit code $ExitCode"
    }

    $Elapsed = (Get-Date) - $Start

    Write-Host ""
    Write-Host "COMPLETED: $Name" -ForegroundColor Green
    Write-Host "Elapsed: $Elapsed"

    Add-Content `
        -Path "$Root/job_times.txt" `
        -Value "$Name | $Elapsed"
}

function Invoke-FullExperiment {
    param(
        [string]$Name,
        [string]$Config,
        [string]$Directory
    )

    $Output = "$Root/$Directory"

    Invoke-PythonJob `
        -Name "$Name - Training" `
        -Arguments @(
            "scripts/train.py",
            "--config", $Config,
            "--device", "cuda",
            "--output-dir", $Output
        )

    Invoke-PythonJob `
        -Name "$Name - Evaluation" `
        -Arguments @(
            "-m", "scripts.evaluate",
            "--checkpoint", "$Output/best.pt",
            "--device", "cuda",
            "--output", "$Output/test_metrics.json"
        )
}

function Invoke-Diagnostic {
    param(
        [string]$Name,
        [string]$Config,
        [string]$Directory
    )

    $Output = "$Root/$Directory"

    Invoke-PythonJob `
        -Name "$Name - Training" `
        -Arguments @(
            "-m", "scripts.diagnostics.relational_compatibility",
            "train",
            "--config", $Config,
            "--device", "cuda",
            "--output-dir", $Output
        )

    Invoke-PythonJob `
        -Name "$Name - Evaluation" `
        -Arguments @(
            "-m", "scripts.diagnostics.relational_compatibility",
            "evaluate",
            "--checkpoint", "$Output/best.pt",
            "--device", "cuda",
            "--output", "$Output/test_metrics.json"
        )
}

Start-Transcript -Path "$Root/console.log"

try {
    # ==========================================
    # PREFLIGHT
    # ==========================================

    Invoke-PythonJob `
        -Name "CUDA verification" `
        -Arguments @(
            "-c",
            "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.__version__)"
        )

    if (-not (Test-Path "data/generated/v1/manifest.json")) {
        throw "Synthetic dataset manifest not found."
    }

    Invoke-PythonJob `
        -Name "Configuration validation" `
        -Arguments @(
            "-c",
            "from pathlib import Path; import yaml; from scripts.train import validate_config; from scripts.diagnostics.relational_compatibility import validate, build_model; names=('symbolic','cross_grid','factorized'); [validate_config(yaml.safe_load(Path(f'configs/{obj}_{name}.yaml').read_text())) for name in names for obj in ('baseline','revision')]; configs=[yaml.safe_load(Path(f'configs/diagnostics/{name}_compatibility.yaml').read_text()) for name in ('cross_grid','factorized')]; [validate(c) for c in configs]; [build_model(c) for c in configs]; print('All configurations valid')"
        )

    # ==========================================
    # EXACT SYMBOLIC REFERENCE
    # ==========================================

    Invoke-PythonJob `
        -Name "Exact symbolic reference" `
        -Arguments @(
            "-m", "scripts.evaluate_symbolic",
            "--snapshot", "data/generated/v1",
            "--device", "cuda",
            "--output", "$Root/symbolic_reference/test_metrics.json"
        )

    # ==========================================
    # EXPERIMENT 007 - SYMBOLIC
    # ==========================================

    Invoke-FullExperiment `
        -Name "007 Symbolic Baseline" `
        -Config "configs/baseline_symbolic.yaml" `
        -Directory "007-symbolic/baseline"

    Invoke-FullExperiment `
        -Name "007 Symbolic Revision" `
        -Config "configs/revision_symbolic.yaml" `
        -Directory "007-symbolic/revision"

    # ==========================================
    # COMPATIBILITY DIAGNOSTICS
    # ==========================================

    Invoke-Diagnostic `
        -Name "Cross-grid Compatibility" `
        -Config "configs/diagnostics/cross_grid_compatibility.yaml" `
        -Directory "diagnostics/cross-grid"

    Invoke-Diagnostic `
        -Name "Factorized Compatibility" `
        -Config "configs/diagnostics/factorized_compatibility.yaml" `
        -Directory "diagnostics/factorized"

    # ==========================================
    # EXPERIMENT 008 - CROSS-GRID
    # ==========================================

    Invoke-FullExperiment `
        -Name "008 Cross-grid Baseline" `
        -Config "configs/baseline_cross_grid.yaml" `
        -Directory "008-cross-grid/baseline"

    Invoke-FullExperiment `
        -Name "008 Cross-grid Revision" `
        -Config "configs/revision_cross_grid.yaml" `
        -Directory "008-cross-grid/revision"

    # ==========================================
    # EXPERIMENT 009 - FACTORIZED
    # ==========================================

    Invoke-FullExperiment `
        -Name "009 Factorized Baseline" `
        -Config "configs/baseline_factorized.yaml" `
        -Directory "009-factorized/baseline"

    Invoke-FullExperiment `
        -Name "009 Factorized Revision" `
        -Config "configs/revision_factorized.yaml" `
        -Directory "009-factorized/revision"

    # ==========================================
    # COMPLETION
    # ==========================================

    $Elapsed = (Get-Date) - $QueueStart

    Write-Host ""
    Write-Host "ALL EXPERIMENTS COMPLETED" -ForegroundColor Green
    Write-Host "Total elapsed: $Elapsed"
    Write-Host "Results: $Root"

    Add-Content `
        -Path "$Root/job_times.txt" `
        -Value "TOTAL | $Elapsed"

} catch {
    Write-Host ""
    Write-Host "EXPERIMENT QUEUE FAILED" -ForegroundColor Red
    Write-Host $_ -ForegroundColor Red

    Add-Content `
        -Path "$Root/errors.txt" `
        -Value "$_"

    throw
} finally {
    Stop-Transcript
}