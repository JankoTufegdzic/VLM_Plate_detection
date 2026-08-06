$experimentRoot = $PSScriptRoot
$resultsRoot = Join-Path $experimentRoot 'results'
$pidPath = Join-Path $resultsRoot 'launcher.pid'
$statusPath = Join-Path $resultsRoot 'experiment_status.json'
$trainingStatusPath = Join-Path $resultsRoot 'training_status.json'
$logPath = Join-Path $resultsRoot 'experiment.log'

Write-Host "Checked: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
if (Test-Path $pidPath) {
    $experimentPid = [int](Get-Content $pidPath -Raw -Encoding UTF8)
    $process = Get-Process -Id $experimentPid -ErrorAction SilentlyContinue
    if ($process) {
        Write-Host "Process: RUNNING (PID $experimentPid, CPU $([math]::Round($process.CPU, 1)) s)"
    } else {
        Write-Host "Process: NOT RUNNING (last PID $experimentPid)"
    }
} else {
    Write-Host 'Process: NOT STARTED'
}

if (Test-Path $statusPath) {
    $status = Get-Content $statusPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Host "Experiment: $($status.status) | stage=$($status.stage) | size=$($status.current_size)"
    Write-Host "Completed sizes: $($status.completed_sizes -join ', ')"
    Write-Host "Updated: $($status.updated_at_utc)"
    if ($status.error) { Write-Host "Error: $($status.error)" }
}

if (Test-Path $trainingStatusPath) {
    $training = Get-Content $trainingStatusPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($training.current_size) {
        $progressPath = Join-Path $resultsRoot ("training\n{0:D4}\progress.json" -f [int]$training.current_size)
        if (Test-Path $progressPath) {
            $progress = Get-Content $progressPath -Raw -Encoding UTF8 | ConvertFrom-Json
            Write-Host "Epoch: $($progress.epoch)/$($progress.target_epochs)"
        }
    }
}

if (Test-Path $logPath) {
    Write-Host "`nLatest log lines:"
    Get-Content $logPath -Tail 20 -Encoding UTF8
}
