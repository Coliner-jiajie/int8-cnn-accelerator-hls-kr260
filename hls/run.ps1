<#
Run one accelerator stage through Vitis HLS.

Examples:
  .\hls\run.ps1 s0_fp32                         # C simulation (10000 images) + C synthesis
  .\hls\run.ps1 s1_int8 -Steps csim -CsimN 100  # quick C simulation only
  .\hls\run.ps1 s1_int8 -Steps "csynth cosim" -CosimN 2  # synthesis + co-simulation on 2 images
  (co-simulation always needs csynth in the same run: each run recreates the component)

Sources are mirrored to a space-free folder (D:\eecs298_src) before each run, because
Vitis on Windows breaks on paths with spaces. Build output goes to D:\eecs298_build\<stage>,
outside OneDrive. The full log is saved to D:\eecs298_build\<stage>.log.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Stage,
    [string]$Steps = "csim csynth",
    [int]$CsimN = 10000,
    [int]$CosimN = 2,
    [double]$ClockNs = 5,
    [string]$Vitis = "D:\Xilinx\2025.2\Vitis",
    [string]$SrcLink = "D:\eecs298_src",
    [string]$Build = "D:\eecs298_build"
)
$ErrorActionPreference = "Stop"

if (-not (Test-Path (Join-Path $PSScriptRoot $Stage))) { throw "no stage folder hls\$Stage" }
# Mirror hls/ into a real space-free folder. (A junction does not work: Vitis resolves it back to
# the real path with spaces.) Edit files in the project, never in the mirror: it is overwritten.
$item = Get-Item $SrcLink -ErrorAction SilentlyContinue
if ($item -and $item.LinkType) { $item.Delete() }  # remove an old junction without touching its target
robocopy $PSScriptRoot $SrcLink /MIR /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
New-Item -ItemType Directory -Force $Build | Out-Null

$vitisRun = Join-Path $Vitis "bin\vitis-run.bat"
if (-not (Test-Path $vitisRun)) { throw "vitis-run not found at $vitisRun" }

$env:HLS_ROOT = $SrcLink
$env:STAGE = $Stage
$env:STEPS = $Steps
$env:CSIM_N = "$CsimN"
$env:COSIM_N = "$CosimN"
$env:CLOCK_NS = "$ClockNs"

$log = Join-Path $Build "$Stage.log"
Push-Location $Build
try {
    & $vitisRun --mode hls --tcl (Join-Path $SrcLink "scripts\run_stage.tcl") 2>&1 | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
Write-Host "log: $log  (exit code $code)"
exit $code
