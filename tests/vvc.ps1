# VVC / H.266 decoder checks: ocvvcdecode --probe vs JVET FDIS
# conformance bitstreams, with FFmpeg's native VVC decoder as the
# black-box oracle for stream parameters (size / bit depth).
#
# Current state: oc-vvc parses NAL headers, VPS/SPS/PPS prefixes,
# picture-header and slice-header prefixes, and rejects slice data
# with a named Unsupported error (CABAC slice decoding is not
# implemented yet, so there is no pixel comparison to make). This
# script therefore checks:
#   1. --probe SPS width/height/bit-depth match the oracle stream
#      parameters (FFmpeg stream info + conformance .txt values).
#   2. A plain decode run fails with the named CABAC Unsupported
#      error instead of silently producing wrong pictures.
#
# Oracle streams are not committed. Obtain small ones by
# downloading individual zips (each contains a .bit Annex-B stream
# plus a .txt describing it) from the JVET conformance area, e.g.
#   https://www.itu.int/wftp3/av-arch/jvet-site/Bitstream_exchange/VVC/FDIS_r1/DMVR_B_4.zip
#   .../8b420_A_2.zip  .../ALF_B_3.zip  .../RAP_A_1.zip  .../IBC_E_1.zip
# unzip, and either place the .bit files in tests\clips\vvc\ or
# point $env:VVC_ORACLE_DIR at the directory containing them.
# (The bundled FFmpeg has a native `vvc` decoder but no VVC
# encoder, so streams cannot be generated locally with it.)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
# Expected sizes/depths below are the values stated in each
# conformance zip's accompanying .txt (confirmed by the author
# with FFmpeg's native vvc decoder); FFmpeg is not invoked here.
$dec = Join-Path $root 'target\release\ocvvcdecode.exe'
$pass = 0; $fail = 0; $skip = 0
function First($text) { (($text -split "`n")[0]).Trim() }

if (-not (Test-Path $dec)) { Write-Output 'SKIP ocvvcdecode not built (cargo build --release -p oc-cli)'; exit 0 }

$oracleDir = $env:VVC_ORACLE_DIR
if (-not $oracleDir) { $oracleDir = Join-Path $root 'tests\clips\vvc' }
# Also accept a flat dir of extracted */<name>.bit subfolders.
$findBit = {
  param($name)
  $hit = Get-ChildItem -Path $oracleDir -Recurse -File -Filter $name -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($hit) { $hit.FullName } else { $null }
}

# name, expected width, expected height, expected luma bit depth
$cases = @(
  @('DMVR_B_4.bit', 128, 128, 10),
  @('8b420_A_2.bit', 832, 480, 8),
  @('ALF_B_3.bit', 1280, 128, 10),
  @('RAP_A_1.bit', 416, 240, 10),
  @('IBC_E_1.bit', 416, 240, 10)
)

$anyProbe = $false
foreach ($case in $cases) {
  $name = $case[0]; $ew = $case[1]; $eh = $case[2]; $ebd = $case[3]
  $bit = & $findBit $name
  if (-not $bit) { $skip++; Write-Output ('SKIP {0} :: oracle stream not found under {1}' -f $name, $oracleDir); continue }
  $anyProbe = $true
  $out = & $dec $bit (Join-Path $root 'tests\clips\_vvc_out.yuv') --probe 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: --probe failed: {1}' -f $name, (First $out)); continue }
  $spsLine = ($out -split "`n" | Where-Object { $_ -match '^SPS ' } | Select-Object -First 1)
  $expected = 'width={0} height={1}.*bit_depth_luma={2}' -f $ew, $eh, $ebd
  if ($spsLine -match $expected) { $pass++; Write-Output ('PASS {0} :: {1}' -f $name, $spsLine.Trim()) }
  else { $fail++; Write-Output ('FAIL {0} :: unexpected SPS line: {1}' -f $name, $spsLine) }
}

if ($anyProbe) {
  $bit = & $findBit 'DMVR_B_4.bit'
  if (-not $bit) { $bit = & $findBit '8b420_A_2.bit' }
  if ($bit) {
    $out = & $dec $bit (Join-Path $root 'tests\clips\_vvc_out.yuv') 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $out -match '(?s)CABAC slice data decoding.*not implemented') {
      $pass++; Write-Output 'PASS honest-unsupported :: slice data rejected by name (CABAC decoding not implemented)'
    } else {
      $fail++; Write-Output ('FAIL honest-unsupported :: expected named CABAC Unsupported failure, got exit {0}: {1}' -f $LASTEXITCODE, (First $out))
    }
  }
  Write-Output 'SKIP pixel comparison :: slice decoding not implemented yet (see oc-vvc module docs)'
} else {
  Write-Output 'SKIP no oracle VVC streams found; download JVET FDIS zips (see header of this script) into tests\clips\vvc\ or set VVC_ORACLE_DIR'
}

Write-Output ("vvc: {0} passed, {1} failed, {2} skipped" -f $pass, $fail, $skip)
if ($fail -gt 0) { exit 1 }
