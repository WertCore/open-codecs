# HEIF tails regression suite (issue #24): builds ocheic and runs
# tests\heif_tails.py against the libheif corpus and synthetic fixtures.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
  cargo build --release -p oc-cli --bin ocheic
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  python (Join-Path $PSScriptRoot 'heif_tails.py') --root $root
  exit $LASTEXITCODE
} finally {
  Pop-Location
}
