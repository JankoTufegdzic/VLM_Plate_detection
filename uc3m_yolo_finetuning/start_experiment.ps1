$ErrorActionPreference = 'Stop'
$experimentRoot = $PSScriptRoot
$repositoryRoot = Split-Path -Parent $experimentRoot
$resultsRoot = Join-Path $experimentRoot 'results'
$pidPath = Join-Path $resultsRoot 'launcher.pid'

New-Item -ItemType Directory -Force -Path $resultsRoot | Out-Null

if (Test-Path $pidPath) {
    $existingPid = [int](Get-Content $pidPath -Raw)
    $existing = Get-Process -Id $existingPid -ErrorAction SilentlyContinue
    if ($existing) {
        Write-Host "Experiment is already running with PID $existingPid."
        & (Join-Path $experimentRoot 'status.ps1')
        exit 0
    }
}

$python = Join-Path $repositoryRoot '.venv\Scripts\python.exe'
$script = Join-Path $experimentRoot 'run_all.py'
$stdout = Join-Path $resultsRoot 'launcher.stdout.log'
$stderr = Join-Path $resultsRoot 'launcher.stderr.log'
$process = Start-Process `
    -FilePath $python `
    -ArgumentList @('-u', $script) `
    -WorkingDirectory $repositoryRoot `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -WindowStyle Hidden `
    -PassThru

Set-Content -Path $pidPath -Value $process.Id
Write-Host "Started UC3M fine-tuning experiment with PID $($process.Id)."
Write-Host "Run .\uc3m_yolo_finetuning\status.ps1 to monitor it."
