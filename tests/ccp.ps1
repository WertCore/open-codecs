# Cross-component prediction + chroma QP offset list conformance:
# hand-built 4:4:4 streams from tests\ccp_gen.py exercise the PPS
# range-extension features (cross_comp_pred syntax + the 8.6.6
# residual modification, and the cu_chroma_qp_offset syntax).
# libde265 is the oracle: our decoder must match it sample for
# sample on every variant.  (FFmpeg 9.1 hevcdec agrees on the CCP
# variants but does not consume the chroma QP offset syntax, so it
# desyncs there; libde265 follows the spec on both.)
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$dec = Join-Path $root '.tools\build-de265\dec265\dec265.exe'
$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$mk = Join-Path $root 'tests\clips\_ccp'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0
function First($text) { (($text -split "`n")[0]).Trim() }
function Same-Bytes($a, $b) {
  $ha = (Get-FileHash $a -Algorithm MD5).Hash
  $hb = (Get-FileHash $b -Algorithm MD5).Hash
  return $ha -eq $hb
}

$py = $null
foreach ($cand in @((Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.15-64\python.exe'), 'python')) {
  if ($cand -and (Get-Command $cand -ErrorAction SilentlyContinue)) {
    & $cand --version 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { $py = $cand; break }
  }
}
if (-not $py) { Write-Output 'SKIP python not found'; exit 0 }
if (-not (Test-Path $dec)) { Write-Output 'SKIP dec265 not found'; exit 0 }
if (-not (Test-Path $ocdec)) { Write-Output 'SKIP ocdecode not built'; exit 0 }

& $py (Join-Path $root 'tests\ccp_gen.py') $mk 2>&1 | Out-String | Write-Output

$cases = @(
  @{ name='base';        frames=1 },
  @{ name='ccp';         frames=1 },
  @{ name='ccpneg';      frames=1 },
  @{ name='cqpo';        frames=1 },
  @{ name='cqpo2';       frames=1 },
  @{ name='interbase';   frames=2 },
  @{ name='interccp';    frames=2 },
  @{ name='interccpneg'; frames=2 }
)
foreach ($c in $cases) {
  $ann = Join-Path $mk ('ccp_' + $c.name + '.265')
  $ref = Join-Path $mk ('ccp_' + $c.name + '.ref.yuv')
  $oc = Join-Path $mk ('ccp_' + $c.name + '.oc.yuv')
  & $dec -o $ref $ann 2>$null | Out-Null
  $out = & $ocdec $ann $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: ocdecode failed: {1}' -f $c.name, (First $out)); continue }
  $want = 64 * 64 * 3 * $c.frames
  $ok = (Test-Path $ref) -and ((Get-Item $ref).Length -eq $want) -and (Same-Bytes $ref $oc)
  if ($ok) { $pass++; Write-Output ('PASS {0}' -f $c.name) }
  else { $fail++; Write-Output ('FAIL {0} :: pixels differ from libde265' -f $c.name) }
}
Write-Output ("ccp: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
