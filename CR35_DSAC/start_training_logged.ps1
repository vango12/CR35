# Run the simulation baseline with unbuffered output and crash diagnostics.
param(
    [string]$ResumeCheckpoint = "",
    [string]$OutputDirectory = "",
    [int]$MaxSteps = 2000,
    [int]$Seed = 100
)

$python = "C:\Users\15853\anaconda3\envs\DSAC2.0\python.exe"
$trainingScript = Join-Path $PSScriptRoot "DSAC_train.py"
$config = Join-Path $PSScriptRoot "config.yaml"
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $PSScriptRoot ("runs\baseline_{0:yyyyMMdd_HHmmss}" -f (Get-Date))
}

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python executable not found: $python"
}
if (-not (Test-Path -LiteralPath $trainingScript)) {
    throw "Training script not found: $trainingScript"
}
if ($ResumeCheckpoint -and -not (Test-Path -LiteralPath $ResumeCheckpoint)) {
    throw "Resume checkpoint not found: $ResumeCheckpoint"
}

$OutputDirectory = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
$stdoutPath = Join-Path $OutputDirectory "stdout.log"
$stderrPath = Join-Path $OutputDirectory "stderr.log"
$exitPath = Join-Path $OutputDirectory "last_exit_code.txt"
if ((Test-Path -LiteralPath $stdoutPath) -or (Test-Path -LiteralPath $stderrPath)) {
    throw "Choose a new output directory to preserve the existing run: $OutputDirectory"
}

$arguments = @(
    "-X", "utf8", "-X", "faulthandler", "-u", ('"{0}"' -f $trainingScript),
    "--config", ('"{0}"' -f $config),
    "--output", ('"{0}"' -f $OutputDirectory),
    "--max-steps", $MaxSteps,
    "--warmup-steps", "200",
    "--batch-size", "128",
    "--save-interval", "500",
    "--log-interval", "100",
    "--seed", $Seed
)
if ($ResumeCheckpoint) {
    $arguments += @("--resume", ('"{0}"' -f (Resolve-Path -LiteralPath $ResumeCheckpoint).Path))
}

Write-Host "Training progress: $stdoutPath"
Write-Host "Training errors: $stderrPath"
$trainingProcess = Start-Process -FilePath $python -ArgumentList $arguments -WindowStyle Hidden `
    -WorkingDirectory $PSScriptRoot -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath -PassThru
# Keep a process handle open so Windows PowerShell can read the exit status
# after the child has terminated.
$null = $trainingProcess.Handle
Set-Content -LiteralPath (Join-Path $OutputDirectory "pid.txt") -Value $trainingProcess.Id -Encoding ascii
$trainingProcess.WaitForExit()
$trainingExitCode = $trainingProcess.ExitCode
if ($null -eq $trainingExitCode) {
    throw "Could not read the training process exit code. Check $stderrPath"
}
Set-Content -LiteralPath $exitPath -Value $trainingExitCode -Encoding ascii
Write-Host "Training process exit code: $trainingExitCode"
Write-Host "Exit code saved to: $exitPath"
exit $trainingExitCode
