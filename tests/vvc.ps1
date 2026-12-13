# VVC / H.266 decoder checks: ocvvcdecode vs JVET FDIS conformance
# bitstreams, with FFmpeg's native VVC decoder as the black-box
# oracle for stream parameters and reference pixels.
#
# Current state: oc-vvc parses VPS/SPS/PPS/PH/slice headers in
# full and decodes CABAC slice data for the implemented intra
# scope (see crates/oc-vvc/src/lib.rs). Checks:
#   1. --probe SPS width/height/bit-depth match the oracle stream
#      parameters (values stated in each conformance .txt).
#   2. DMVR_B_4 first picture (IDR, intra) decodes pixel-bit-exact
#      vs FFmpeg `vvc` decode to yuv420p10le (0 differing samples).
#      CLI output format: planar Y/Cb/Cr frames cropped to the
#      PPS picture size, 8-bit samples as bytes, >8-bit samples
#      as little-endian u16, matching FFmpeg yuv420p10le here.
#   3. Streams whose signalled features are outside the
#      implemented scope (SAO/ALF/LMCS/deblocking-dependent
#      quantization, inter slices) fail with a named Unsupported
#      error instead of silently producing wrong pictures.
#
# Oracle streams are not committed. Obtain small ones by
# downloading individual zips (each contains a .bit Annex-B stream
# plus a .txt describing it) from the JVET conformance area, e.g.
#   https://www.itu.int/wftp3/av-arch/jvet-site/Bitstream_exchange/VVC/FDIS_r1/DMVR_B_4.zip
#   .../8b420_A_2.zip  .../ALF_B_3.zip  .../RAP_A_1.zip  .../IBC_E_1.zip
# unzip, and either place the .bit files in tests\clips\vvc\ or
# point $env:VVC_ORACLE_DIR at the directory containing them.
# For the pixel comparison the bundled FFmpeg is looked up under
# .tools\ff\*\bin\ffmpeg.exe; without it that check is skipped.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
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
  @('8b420_B_2.bit', 1920, 1080, 8),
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
  # 2. Pixel-bit-exact DMVR_B_4 first picture vs FFmpeg oracle.
  $bit = & $findBit 'DMVR_B_4.bit'
  if ($bit) {
    $ffmpeg = Get-ChildItem -Path (Join-Path $root '.tools\ff') -Recurse -Filter 'ffmpeg.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($ffmpeg) {
      $refYuv = Join-Path $root 'tests\clips\_vvc_ref.yuv'
      $ourYuv = Join-Path $root 'tests\clips\_vvc_ours.yuv'
      & $ffmpeg.FullName -hide_banner -loglevel error -i $bit -frames:v 1 -pix_fmt yuv420p10le -f rawvideo $refYuv -y 2>$null
      $out = & $dec $bit $ourYuv --frames 1 2>&1 | Out-String
      if ($LASTEXITCODE -ne 0) {
        $fail++; Write-Output ('FAIL DMVR_B_4 pixel :: ocvvcdecode --frames 1 failed: {0}' -f (First $out))
      } elseif (-not (Test-Path $refYuv)) {
        $skip++; Write-Output 'SKIP DMVR_B_4 pixel :: FFmpeg reference decode produced no output'
      } else {
        $refBytes = [System.IO.File]::ReadAllBytes($refYuv)
        $ourBytes = [System.IO.File]::ReadAllBytes($ourYuv)
        $diffSamples = 0
        if ($refBytes.Length -ne $ourBytes.Length) {
          $fail++; Write-Output ('FAIL DMVR_B_4 pixel :: size mismatch ref={0} ours={1}' -f $refBytes.Length, $ourBytes.Length)
        } else {
          for ($i = 0; $i -lt $refBytes.Length; $i += 2) {
            if ($refBytes[$i] -ne $ourBytes[$i] -or $refBytes[$i + 1] -ne $ourBytes[$i + 1]) { $diffSamples++ }
          }
          if ($diffSamples -eq 0) {
            $pass++; Write-Output ('PASS DMVR_B_4 pixel :: 0 differing samples of {0} (first frame vs FFmpeg yuv420p10le)' -f ($refBytes.Length / 2))
          } else {
            $fail++; Write-Output ('FAIL DMVR_B_4 pixel :: {0} differing samples' -f $diffSamples)
          }
        }
      }
    } else {
      Write-Output 'SKIP DMVR_B_4 pixel :: bundled FFmpeg (.tools\ff) not found'
    }
  }
  # 3. Honest-unsupported: RAP_A_1 (SAO signalled) and DMVR_B_4
  #    full stream (inter RASL after the intra pictures) must fail
  #    with a named Unsupported error.
  $rapBit = & $findBit 'RAP_A_1.bit'
  if ($rapBit) {
    $out = & $dec $rapBit (Join-Path $root 'tests\clips\_vvc_out.yuv') 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $out -match 'unsupported feature: (SAO loop filter|ALF loop filter|LMCS|deblocking filter|dependent quantization)') {
      $pass++; Write-Output 'PASS honest-unsupported RAP_A_1 :: rejected by name at signalled loop-filter feature'
    } else {
      $fail++; Write-Output ('FAIL honest-unsupported RAP_A_1 :: expected named Unsupported failure, got exit {0}: {1}' -f $LASTEXITCODE, (First $out))
    }
  }
  if ($bit) {
    $out = & $dec $bit (Join-Path $root 'tests\clips\_vvc_out.yuv') 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $out -match 'unsupported feature: inter slice prediction') {
      $pass++; Write-Output 'PASS honest-unsupported DMVR_B_4 full :: inter RASL slice rejected by name'
    } else {
      $fail++; Write-Output ('FAIL honest-unsupported DMVR_B_4 full :: expected named inter Unsupported failure, got exit {0}: {1}' -f $LASTEXITCODE, (First $out))
    }
  }
} else {
  Write-Output 'SKIP no oracle VVC streams found; download JVET FDIS zips (see header of this script) into tests\clips\vvc\ or set VVC_ORACLE_DIR'
}

Write-Output ("vvc: {0} passed, {1} failed, {2} skipped" -f $pass, $fail, $skip)
if ($fail -gt 0) { exit 1 }
