# Runs a module so that it survives closing the terminal or the editor.
# Usage:  powershell -File ml/run_detached.ps1 extract.log deepfake_detector.extract thb celebvhq
param([string]$Log, [Parameter(ValueFromRemainingArguments)][string[]]$Module)
$root = Split-Path $PSScriptRoot
$command = "/c `"`"$root\.venv\Scripts\python.exe`" -u -m $($Module -join ' ') >> `"$root\$Log`" 2>&1`""
$p = Start-Process cmd.exe -ArgumentList $command -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
"started $($Module -join ' ') as process $($p.Id), log $Log"
