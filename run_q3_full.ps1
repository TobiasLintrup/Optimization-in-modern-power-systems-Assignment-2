#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$PythonExe,
    [switch]$CheckEnvironment
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') {
    throw 'The overall process-tree timeout uses Windows taskkill.exe.'
}

$repoRoot = (Resolve-Path -LiteralPath $PSScriptRoot).ProviderPath
$runnerPath = Join-Path $repoRoot 'run_q3_budget.py'
if (-not (Test-Path -LiteralPath (Join-Path $repoRoot 'src\experiments_q3.py') -PathType Leaf)) {
    throw 'Put run_q3_full.ps1 alongside runq3.py in the repository root.'
}

if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $candidates = @((Join-Path $repoRoot '.venv\Scripts\python.exe'))
    if ($env:CONDA_DEFAULT_ENV -eq '46750-a2' -and $env:CONDA_PREFIX) {
        $candidates += Join-Path $env:CONDA_PREFIX 'python.exe'
    }
    $candidates += Join-Path $repoRoot '..\..\Question 3\.venv\Scripts\python.exe'
    $PythonExe = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
        Select-Object -First 1
}
if ([string]::IsNullOrWhiteSpace($PythonExe) -or -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw 'Question 3 Python environment missing. Follow the Q3 README or pass -PythonExe with the full path to its python.exe.'
}
$resolvedPython = (Resolve-Path -LiteralPath $PythonExe).ProviderPath

Push-Location -LiteralPath $repoRoot
try {
    $environmentJson = & $resolvedPython -B $runnerPath --check-environment
    if ($LASTEXITCODE -ne 0) {
        throw 'Question 3 environment check failed. Review the error above and select the documented Gurobi environment.'
    }
} finally {
    Pop-Location
}
$environment = $environmentJson | ConvertFrom-Json
if ($CheckEnvironment) {
    Write-Host "Q3 repository: $repoRoot"
    Write-Host "Python: $resolvedPython"
    $environment | ConvertTo-Json -Depth 6
    return
}

$resultsRoot = Join-Path $repoRoot 'results'
[void][System.IO.Directory]::CreateDirectory($resultsRoot)
while ($true) {
    $runDir = Join-Path $resultsRoot ("q3_10h_" + (Get-Date -Format 'yyyyMMdd_HHmmss'))
    try {
        $null = New-Item -Path $runDir -ItemType Directory -ErrorAction Stop
        break
    } catch {
        if (-not (Test-Path -LiteralPath $runDir -PathType Container)) { throw }
        Start-Sleep -Seconds 1
    }
}

$gitCommit = $null
$gitDirty = $null
$git = Get-Command git.exe -CommandType Application -ErrorAction SilentlyContinue
if ($git -and (Test-Path -LiteralPath (Join-Path $repoRoot '.git'))) {
    $gitCommit = & $git.Source -C $repoRoot rev-parse --verify HEAD
    if ($LASTEXITCODE -ne 0) { $gitCommit = $null }
    $differences = @(& $git.Source -C $repoRoot status --porcelain=v1)
    if ($LASTEXITCODE -eq 0) { $gitDirty = $differences.Count -gt 0 }
}

$wallSeconds = 10 * 60 * 60
$metadataPath = Join-Path $runDir 'launcher_status.json'
$metadata = [ordered]@{
    status = 'starting'
    result_directory = Join-Path $runDir 'full'
    started_utc = [DateTime]::UtcNow.ToString('o')
    finished_utc = $null
    elapsed_seconds = $null
    overall_limit_seconds = $wallSeconds
    configured_main_solve_seconds = 2520
    requested_threads = 8
    timed_out = $false
    exit_code = $null
    child_exit_code = $null
    root_process_id = $null
    error = $null
    git_commit = $gitCommit
    git_worktree_dirty = $gitDirty
    environment = $environment
    stdout = 'stdout.log'
    stderr = 'stderr.log'
}

function Save-Q3Metadata {
    $json = $metadata | ConvertTo-Json -Depth 6
    [System.IO.File]::WriteAllText($metadataPath, $json, [System.Text.UTF8Encoding]::new($false))
}

function Stop-Q3Tree([System.Diagnostics.Process]$Process) {
    if ($Process.HasExited) { return }
    $taskkill = Join-Path $env:WINDIR 'System32\taskkill.exe'
    $killer = Start-Process -FilePath $taskkill -ArgumentList "/PID $($Process.Id) /T /F" -WindowStyle Hidden -Wait -PassThru
    if (-not $Process.WaitForExit(10000) -or $killer.ExitCode -ne 0) {
        throw "taskkill returned $($killer.ExitCode) for Q3 process $($Process.Id). Check that its process tree exited."
    }
}

$process = $null
$exitCode = 1
Save-Q3Metadata
Write-Host "Q3 output: $($metadata.result_directory)"
Write-Host "Progress log: $(Join-Path $runDir 'stdout.log')"

$clock = [System.Diagnostics.Stopwatch]::StartNew()
try {
    $arguments = '-u -B "{0}" --run-dir "{1}"' -f $runnerPath, $runDir
    $process = Start-Process -FilePath $resolvedPython -ArgumentList $arguments -WorkingDirectory $repoRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runDir 'stdout.log') -RedirectStandardError (Join-Path $runDir 'stderr.log') -PassThru
    $metadata.root_process_id = $process.Id
    $metadata.status = 'running'
    Save-Q3Metadata

    $remainingMs = [int][Math]::Max(0, $wallSeconds * 1000 - $clock.ElapsedMilliseconds)
    if (-not $process.WaitForExit($remainingMs)) {
        $metadata.timed_out = $true
        $metadata.status = 'timed_out'
        $exitCode = 124
        Stop-Q3Tree $process
    } else {
        $exitCode = $process.ExitCode
        $metadata.status = if ($exitCode -eq 0) { 'completed' } else { 'failed' }
    }
} catch {
    $metadata.error = $_.Exception.Message
    if (-not $metadata.timed_out) { $metadata.status = 'failed' }
    Write-Host "Q3 launcher error: $($metadata.error)"
} finally {
    if ($process -and -not $process.HasExited) {
        try {
            Stop-Q3Tree $process
        } catch {
            $metadata.error = $_.Exception.Message
            Write-Host "Q3 process-tree termination error: $($metadata.error)"
        }
    }
    if ($process -and $process.HasExited) { $metadata.child_exit_code = $process.ExitCode }
    if ($metadata.status -eq 'running') { $metadata.status = 'interrupted' }
    $metadata.finished_utc = [DateTime]::UtcNow.ToString('o')
    $metadata.elapsed_seconds = [Math]::Round($clock.Elapsed.TotalSeconds, 3)
    $metadata.exit_code = $exitCode
    Save-Q3Metadata
    if ($process) { $process.Dispose() }
}

Write-Host "Q3 status: $($metadata.status). Exit code: $exitCode. Overall timeout: $($metadata.timed_out)."
Write-Host "Q3 output: $($metadata.result_directory)"
exit $exitCode
