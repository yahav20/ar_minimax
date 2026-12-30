# The paper experiment (experiments/paper_n4_8.json) with one command, in PowerShell. See RUN.md.
#
#   .\run_paper.ps1                start the experiment (in the background)
#   .\run_paper.ps1 -Resume        continue the latest experiment folder (in the background)
#   .\run_paper.ps1 -RetryErrors   run again the MILO runs with status ERROR (in the background)
#   .\run_paper.ps1 -Setup         install the dependencies, run the tests and the pilot (in the foreground)
#   .\run_paper.ps1 -Log           follow the progress of the latest experiment folder (Ctrl+C stops following only)
#
# The run is started outside the PowerShell session (Win32_Process.Create), so it keeps running when the remote
# session (SSH or Remote Desktop) is closed. Its console output goes to console_<time>.txt in the output root.
# Start only one run at a time.

param(
    [switch]$Setup,
    [switch]$Resume,
    [switch]$RetryErrors,
    [switch]$Log,
    [string]$OutRoot = "results",         # folder under which the experiment folder is created
    [string]$Experiment = "paper_n4_8",   # experiments\<Experiment>.json
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

function Get-LatestFolder {
    $folder = Get-ChildItem -Directory -Path $OutRoot -Filter "*_$Experiment" | Sort-Object Name | Select-Object -Last 1
    if ($null -eq $folder) { throw "no folder *_$Experiment in $OutRoot" }
    return $folder.FullName
}

function Invoke-Checked {
    # Runs Python in the foreground; stops if its exit code is not 0 (text on stderr, e.g. pip notices, is not
    # an error: Windows PowerShell 5.1 would otherwise stop on it when the output is redirected).
    $ErrorActionPreference = "Continue"
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "failed: $Python $args" }
}

function Start-Detached([string]$Arguments) {
    # $Arguments: the arguments of src\run_experiment.py
    New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null
    $console = Join-Path (Resolve-Path $OutRoot).Path ("console_" + (Get-Date -Format "yyyy-MM-dd_HH-mm-ss") + ".txt")
    $exe = (Get-Command $Python).Source
    $commandLine = "cmd /c `"`"$exe`" src\run_experiment.py $Arguments > `"$console`" 2>&1`""
    $result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
        -Arguments @{ CommandLine = $commandLine; CurrentDirectory = $PSScriptRoot }
    if ($result.ReturnValue -ne 0) { throw "could not start the run (Win32_Process.Create returned $($result.ReturnValue))" }
    Write-Output "started in the background; console output: $console"
    Write-Output "follow the progress with: .\run_paper.ps1 -Log"
}

Push-Location $PSScriptRoot
try {
    if ($Setup) {
        Invoke-Checked --version
        Invoke-Checked -m pip install -r requirements.txt
        Invoke-Checked -m pytest -q
        Invoke-Checked src\run_experiment.py experiments\pilot.json $OutRoot
    }
    elseif ($Resume) {
        Start-Detached "--resume `"$(Get-LatestFolder)`""
    }
    elseif ($RetryErrors) {
        Start-Detached "--retry-errors `"$(Get-LatestFolder)`""
    }
    elseif ($Log) {
        Start-Sleep -Seconds 2
        Get-Content -Path (Join-Path (Get-LatestFolder) "run_log.txt") -Tail 20 -Wait
    }
    else {
        Start-Detached "experiments\$Experiment.json `"$OutRoot`""
    }
}
finally {
    Pop-Location
}
