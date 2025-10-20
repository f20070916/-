param(
  [string]$ExecutablePath = "",
  [string]$ExecutableArgs = "",
  [int]$TimeoutSeconds = 10,
  [switch]$RunBench,
  [double]$BenchThresholdMs = 400.0
)

$ErrorActionPreference = "Stop"

function Find-Executable {
  param([string]$Hint)
  if ($Hint -and (Test-Path $Hint)) { return (Resolve-Path $Hint).Path }
  $repoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
  $distDir = Join-Path $repoRoot "build\dist"
  if (Test-Path $distDir) {
    $exe = Get-ChildItem -Path $distDir -Recurse -Filter *.exe | Select-Object -First 1
    if ($exe) { return $exe.FullName }
  }
  throw "Could not find executable. Provide -ExecutablePath or build the app under build/dist."
}

function Run-Process {
  param([string]$Path, [string]$Args, [int]$Timeout)
  Write-Host "[smoke] Starting: $Path $Args"
  $p = Start-Process -FilePath $Path -ArgumentList $Args -PassThru -WindowStyle Hidden
  try {
    if (-not $p.WaitForExit($Timeout * 1000)) {
      Write-Warning "[smoke] Timeout after $Timeout s. Killing process..."
      $p | Stop-Process -Force
      return 1
    }
    return $p.ExitCode
  } catch {
    Write-Warning "[smoke] Error waiting for process: $_"
    try { $p | Stop-Process -Force } catch {}
    return 1
  }
}

function Run-Bench {
  param([double]$ThresholdMs)
  $python = ""
  try { $null = & py -3 -V 2>$null; if ($LASTEXITCODE -eq 0) { $python = "py -3" } } catch {}
  if (-not $python) {
    try { $null = & python -V 2>$null; if ($LASTEXITCODE -eq 0) { $python = "python" } } catch {}
  }
  if (-not $python) {
    Write-Warning "[smoke] Python was not found. Skipping bench run."
    return 0
  }
  $repoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
  $bench = Join-Path $repoRoot "tools\bench.py"
  if (-not (Test-Path $bench)) {
    Write-Warning "[smoke] tools/bench.py not found. Skipping bench run."
    return 0
  }
  Write-Host "[smoke] Running bench: $python $bench --smoke --threshold-ms $ThresholdMs --use-wasapi-loopback"
  & $python $bench --smoke --threshold-ms $ThresholdMs --use-wasapi-loopback
  return $LASTEXITCODE
}

# Resolve target exe
$exe = Find-Executable -Hint $ExecutablePath
Write-Host "[smoke] Target executable: $exe"

# Launch and ensure it at least starts
$exit = Run-Process -Path $exe -Args $ExecutableArgs -Timeout $TimeoutSeconds
if ($exit -ne 0) {
  Write-Error "[smoke] App exited with non-zero code: $exit"
  exit 1
}

# Optional bench
if ($RunBench) {
  $benchExit = Run-Bench -ThresholdMs $BenchThresholdMs
  if ($benchExit -ne 0) {
    Write-Error "[smoke] Bench check failed with exit code $benchExit"
    exit 2
  }
}

Write-Host "[smoke] PASS"
exit 0
