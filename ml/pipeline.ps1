# Everything from raw downloads to trained models, in order. Each step can be
# repeated and the long ones continue where they stopped, so after a crash or a
# restart just run it again. Finished steps leave a marker in runs/done.
#
# Usage:  powershell -File ml/pipeline.ps1        (evaluation and export stay manual)
$root = Split-Path $PSScriptRoot
$python = "$root\.venv\Scripts\python.exe"
$done = New-Item -ItemType Directory -Force "$root\runs\done"
Set-Location $PSScriptRoot

function Invoke-Step([string]$Name, [string[]]$Module) {
    if (Test-Path "$done\$Name") { return }
    foreach ($try in 1..3) {
        "$(Get-Date -Format s) $Name, try $try" | Out-File "$root\runs\pipeline.log" -Append -Encoding utf8
        cmd.exe /c "`"$python`" -u -m $($Module -join ' ') >> `"$root\runs\$Name.log`" 2>&1"
        if ($LASTEXITCODE -eq 0) { New-Item "$done\$Name" -Force | Out-Null; return }
        Start-Sleep 20
    }
    "$(Get-Date -Format s) $Name failed, see runs/$Name.log" | Out-File "$root\runs\pipeline.log" -Append -Encoding utf8
    exit 1
}

# A job started by hand may still be at it; two of them would write the same file.
function Wait-Module([string]$Module) {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match "-m $([regex]::Escape($Module))( |$)") { Start-Sleep 20 }
}

Wait-Module deepfake_detector.clips
Invoke-Step clips   @('deepfake_detector.clips', '--workers', '3')
Invoke-Step pic1    @('deepfake_detector.tune_synthetic', '--name', 'pic1', '--epochs', '8', '--draws', '8000')
Invoke-Step embed   @('deepfake_detector.motion', 'embed', '--picture', 'pic1')
Invoke-Step motion1 @('deepfake_detector.motion', 'train', '--name', 'motion1')
Wait-Module deepfake_detector.extract
Invoke-Step extract @('deepfake_detector.extract', '--workers', '4')
Invoke-Step dedupe  @('deepfake_detector.dedupe')
Invoke-Step face1   @('deepfake_detector.train', '--name', 'face1', '--resume')
"$(Get-Date -Format s) all steps done" | Out-File "$root\runs\pipeline.log" -Append -Encoding utf8
