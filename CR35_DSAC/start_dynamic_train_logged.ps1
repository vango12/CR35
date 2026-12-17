param(
    [int[]]$Seeds = @(101, 202, 303),
    [int]$MaxSteps = 30000,
    [int]$EvalInterval = 5000
)

$python = "C:\Users\15853\anaconda3\envs\DSAC2.0\python.exe"
$script = Join-Path $PSScriptRoot "dynamic_train.py"
$run = Join-Path $PSScriptRoot "runs\dynamic_avoidance_v1"
New-Item -ItemType Directory -Force -Path $run | Out-Null
$stdout = Join-Path $run "training.stdout.log"
$stderr = Join-Path $run "training.stderr.log"
$exitFile = Join-Path $run "training.exit_code.txt"
if ((Test-Path -LiteralPath $stdout) -or (Test-Path -LiteralPath $stderr)) {
    throw "Training log files already exist. Preserve this run and choose a fresh run directory."
}

$seedArguments = ($Seeds | ForEach-Object { [string]$_ }) -join " "
$arguments = "-X utf8 -X faulthandler -u $script --seeds $seedArguments --max-steps $MaxSteps --eval-interval $EvalInterval"
$training = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $PSScriptRoot `
    -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
$null = $training.Handle
Set-Content -LiteralPath (Join-Path $run "training.pid.txt") -Value $training.Id -Encoding ascii
Write-Host "Training stdout $stdout"
Write-Host "Training stderr $stderr"
$training.WaitForExit()
if ($null -eq $training.ExitCode) {
    throw "Could not retrieve training exit code. Inspect $stderr"
}
Set-Content -LiteralPath $exitFile -Value $training.ExitCode -Encoding ascii
Write-Host "Training exit code $($training.ExitCode)"
exit $training.ExitCode
