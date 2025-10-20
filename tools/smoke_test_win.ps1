$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

# Prefer 'py' launcher if available
$python = "python"
try {
  $pyCmd = Get-Command py -ErrorAction Stop
  if ($pyCmd) { $python = "py -3" }
} catch { }

$scriptDir = Split-Path -Path $MyInvocation.MyCommand.Definition -Parent
$repoRoot = Split-Path $scriptDir -Parent

# Ensure deps are installed
Push-Location $repoRoot
try {
  iex "$python -m pip install --upgrade pip"
  iex "$python -m pip install -r requirements.txt"
} finally {
  Pop-Location
}

# Run smoke test
iex "$python `"$scriptDir\\smoke_test_win.py`""
