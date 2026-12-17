$ErrorActionPreference = "Stop"
$env:CR35_TIMING_RUN = "dynamic_timing_v4b"
$python = "C:\Users\15853\anaconda3\envs\DSAC2.0\python.exe"
$script = Join-Path $PSScriptRoot "dynamic_train.py"
$run = Join-Path $PSScriptRoot "runs\dynamic_timing_v4b"
$out = Join-Path $run "training.stdout.log"
$err = Join-Path $run "training.stderr.log"
$p = Start-Process -FilePath $python -ArgumentList "-X utf8 -X faulthandler -u $script" `
    -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput $out `
    -RedirectStandardError $err -PassThru
$null = $p.Handle
Set-Content (Join-Path $run "training.pid.txt") $p.Id
$p.WaitForExit()
Set-Content (Join-Path $run "training.exit_code.txt") $p.ExitCode
Write-Host "Training exit code $($p.ExitCode)"
exit $p.ExitCode
