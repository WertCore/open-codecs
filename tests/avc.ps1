# H.264/AVC decoder conformance: ocavcdecode must match FFmpeg's native
# h264 decoder sample-for-sample on the streams it accepts, and must
# reject still-pending features by name (named Unsupported error)
# rather than misdecode them.
#
# Accepted subset (measured): CAVLC, 4:2:0 8-bit, Intra16 prediction-
# only macroblocks (zero residual) and P-skip macroblocks, Baseline /
# Main / High SPS parsing, POC types 0 and 2, deblocking.
# Rejected by name: CABAC, B slices, intra NxN, Intra16/chroma DC
# residuals, non-skip P residuals, 8x8 transform, interlaced, FMO,
# SP/SI slices, poc-type-1, non-4:2:0 chroma, bit depth != 8.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec = Join-Path $root 'target\release\ocavcdecode.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$mk = Join-Path $root 'tests\clips\_avc'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0
function First($text) { (($text -split "`n")[0]).Trim() }

if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }
if (-not (Test-Path $dec)) { Write-Output 'SKIP ocavcdecode not built'; exit 0 }
if (-not (Test-Path $diff)) { Write-Output 'SKIP ocyuvdiff not built'; exit 0 }

function New-SolidRaw($path, $w, $h, $frames, $y, $u, $v) {
  $ys = $w * $h
  $cs = ($w / 2) * ($h / 2)
  $bytes = New-Object byte[] (($ys + 2 * $cs) * $frames)
  for ($f = 0; $f -lt $frames; $f++) {
    $base = $f * ($ys + 2 * $cs)
    for ($i = 0; $i -lt $ys; $i++) { $bytes[$base + $i] = $y }
    for ($i = 0; $i -lt $cs; $i++) { $bytes[$base + $ys + $i] = $u }
    for ($i = 0; $i -lt $cs; $i++) { $bytes[$base + $ys + $cs + $i] = $v }
  }
  [System.IO.File]::WriteAllBytes($path, $bytes)
}

# Exact case: exception-free decode must be bit-identical to FFmpeg.
function Test-Exact($name, $encArgs, $rawW, $rawH, $rawFrames, $y, $u, $v, $w, $h, $frames) {
  $script:pass = $script:pass; $script:fail = $script:fail
  $raw = Join-Path $mk ($name + '.raw.yuv')
  $ann = Join-Path $mk ($name + '.264')
  $ref = $ann + '.ref.yuv'
  $oc = $ann + '.oc.yuv'
  New-SolidRaw $raw $rawW $rawH $rawFrames $y $u $v
  $encArgs2 = $encArgs -replace '%RAW%', $raw -replace '%ANN%', $ann
  Invoke-Expression ("& `"$ff`" " + $encArgs2 + " 2>`$null") | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ann)) { $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return }
  & $ff -hide_banner -loglevel error -y -i $ann -f rawvideo -pix_fmt yuv420p $ref 2>$null
  $out = & $dec $ann $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $script:fail++; Write-Output ('FAIL {0} :: ocavcdecode failed: {1}' -f $name, (First $out)); return }
  $same = First (& $diff $ref $oc 8 $w $h $frames 2>&1 | Out-String)
  if ($same -match 'differing 0 ') { $script:pass++; Write-Output ('PASS ' + $name) }
  else { $script:fail++; Write-Output ('FAIL {0} :: {1}' -f $name, $same) }
}

# Rejection case: decode must fail naming the unsupported feature.
function Test-Reject($name, $encCmd, $needle) {
  $ann = Join-Path $mk ($name + '.264')
  $oc = $ann + '.oc.yuv'
  Invoke-Expression ("& `"$ff`" " + $encCmd + " 2>`$null") | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ann)) { $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return }
  $out = & $dec $ann $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0 -and $out -match [regex]::Escape($needle)) { $script:pass++; Write-Output ('PASS ' + $name + ' (rejected: ' + $needle + ')') }
  else { $script:fail++; Write-Output ('FAIL {0} :: expected rejection [{1}], exit={2} out={3}' -f $name, $needle, $LASTEXITCODE, (First $out)) }
}

$raw128_64 = Join-Path $mk 'ps_solid128_64.yuv'
New-SolidRaw $raw128_64 64 64 5 128 128 128

# Exact: Baseline CAVLC, IDR + P-skips (static), POC type 2.
Test-Exact 'baseline_p_static' ("-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 5 -c:v libx264 -profile:v baseline -x264-params cabac=0:bframes=0 -f h264 %ANN%") 64 64 5 128 128 128 64 64 5
# Exact: Main CAVLC static.
Test-Exact 'main_p_static' ("-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 3 -c:v libx264 -profile:v main -x264-params cabac=0:bframes=0 -f h264 %ANN%") 64 64 3 128 128 128 64 64 3
# Exact: High CAVLC static (High SPS path, no residual).
Test-Exact 'high_p_static' ("-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 3 -c:v libx264 -profile:v high -x264-params cabac=0:bframes=0 -f h264 %ANN%") 64 64 3 128 128 128 64 64 3
# Exact: single-MB frame.
Test-Exact 'single_mb' ("-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 16x16 -r 5 -i %RAW% -frames:v 1 -c:v libx264 -profile:v baseline -x264-params cabac=0:bframes=0 -f h264 %ANN%") 16 16 1 128 128 128 16 16 1
# Exact: larger frame, QP extremes (residual-free at any QP).
Test-Exact 'large_qp40' ("-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 128x64 -r 5 -i %RAW% -frames:v 3 -qp:v 40 -c:v libx264 -profile:v baseline -x264-params cabac=0:bframes=0 -f h264 %ANN%") 128 64 3 128 128 128 128 64 3
# Exact (discriminating): weighted-prediction fade. Distinct luma per
# frame produced purely by weighted P-skip prediction (weights are
# explicit in the slice headers); a wrong weighted formula or
# ref-list order shows up immediately here.
$rawFade = Join-Path $mk 'ps_fade.yuv'
$ysF = 64 * 64; $csF = 32 * 32
$fade = New-Object byte[] (($ysF + 2 * $csF) * 6)
foreach ($fi in 0..5) {
  $yval = 128 - 8 * $fi
  $baseF = $fi * ($ysF + 2 * $csF)
  for ($i = 0; $i -lt $ysF; $i++) { $fade[$baseF + $i] = $yval }
  for ($i = 0; $i -lt $csF; $i++) { $fade[$baseF + $ysF + $i] = 128; $fade[$baseF + $ysF + $csF + $i] = 128 }
}
[System.IO.File]::WriteAllBytes($rawFade, $fade)
$annFade = Join-Path $mk 'weighted_fade.264'
& $ff -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i $rawFade -frames:v 6 -c:v libx264 -profile:v main -x264-params cabac=0:bframes=0:weighted-pred=1:scenecut=0 -f h264 $annFade 2>$null
$refFade = $annFade + '.ref.yuv'; $ocFade = $annFade + '.oc.yuv'
& $ff -hide_banner -loglevel error -y -i $annFade -f rawvideo -pix_fmt yuv420p $refFade 2>$null
$out = & $dec $annFade $ocFade 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL weighted_fade :: ocavcdecode failed: {0}' -f (First $out)) }
else {
  $same = First (& $diff $refFade $ocFade 8 64 64 6 2>&1 | Out-String)
  if ($same -match 'differing 0 ') { $pass++; Write-Output 'PASS weighted_fade' } else { $fail++; Write-Output ('FAIL weighted_fade :: {0}' -f $same) }
}

# Exact (discriminating): multi-IDR ordering. GOP=2 fade
# 128,120,128,120,... POC resets at every IDR; a global POC sort in
# flush() would group all GOP-leading frames first and scramble the
# sequence. Weighted prediction is required to reach each P value.
$rawFade2 = Join-Path $mk 'ps_fade2.yuv'
$fade2 = New-Object byte[] (($ysF + 2 * $csF) * 6)
foreach ($fi in 0..5) {
  $yval = if ($fi % 2 -eq 0) { 128 } else { 120 }
  $baseF = $fi * ($ysF + 2 * $csF)
  for ($i = 0; $i -lt $ysF; $i++) { $fade2[$baseF + $i] = $yval }
  for ($i = 0; $i -lt $csF; $i++) { $fade2[$baseF + $ysF + $i] = 128; $fade2[$baseF + $ysF + $csF + $i] = 128 }
}
[System.IO.File]::WriteAllBytes($rawFade2, $fade2)
$annFade2 = Join-Path $mk 'multi_idr.264'
& $ff -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i $rawFade2 -frames:v 6 -g 2 -c:v libx264 -profile:v main -x264-params cabac=0:bframes=0:weighted-pred=1:scenecut=0 -f h264 $annFade2 2>$null
$refFade2 = $annFade2 + '.ref.yuv'; $ocFade2 = $annFade2 + '.oc.yuv'
& $ff -hide_banner -loglevel error -y -i $annFade2 -f rawvideo -pix_fmt yuv420p $refFade2 2>$null
$out = & $dec $annFade2 $ocFade2 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL multi_idr :: ocavcdecode failed: {0}' -f (First $out)) }
else {
  $same = First (& $diff $refFade2 $ocFade2 8 64 64 6 2>&1 | Out-String)
  if ($same -match 'differing 0 ') { $pass++; Write-Output 'PASS multi_idr' } else { $fail++; Write-Output ('FAIL multi_idr :: {0}' -f $same) }
}

# Rejections (named Unsupported, never silent misdecoding).
$raw64 = Join-Path $mk 'ps_solid64.yuv'
New-SolidRaw $raw64 16 16 1 64 128 128
$annRf = Join-Path $mk 'reject_dc.264'
& $ff -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 16x16 -r 5 -i $raw64 -frames:v 1 -c:v libx264 -profile:v baseline -x264-params cabac=0:bframes=0 -f h264 $annRf 2>$null
$out = & $dec $annRf ($annRf + '.oc.yuv') 2>&1 | Out-String
if ($LASTEXITCODE -ne 0 -and $out -match 'Intra16 DC residual') { $pass++; Write-Output 'PASS reject-intra16dc' } else { $fail++; Write-Output ('FAIL reject-intra16dc :: exit={0} {1}' -f $LASTEXITCODE, (First $out)) }

Test-Reject 'reject_cabac' ("-hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=64x64:rate=5' -frames:v 2 -pix_fmt yuv420p -c:v libx264 -profile:v high -f h264 " + (Join-Path $mk 'reject_cabac.264')) 'CABAC entropy coding'
Test-Reject 'reject_b' ("-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i $raw128_64 -frames:v 5 -c:v libx264 -profile:v high -x264-params cabac=0:bframes=3 -f h264 " + (Join-Path $mk 'reject_b.264')) 'B slices'
Test-Reject 'reject_nxn' ("-hide_banner -loglevel error -y -f lavfi -i 'gradients=s=16x16:r=5:c0=0x000000:c1=0xffffff:c2=0x808080:c3=0x808080' -frames:v 1 -pix_fmt yuv420p -c:v libx264 -profile:v baseline -partitions i4x4 -x264-params cabac=0:bframes=0 -f h264 " + (Join-Path $mk 'reject_nxn.264')) 'intra NxN macroblocks'
# Non-skip P: gradual ramp 128,124,120,116,112 (no scene cut): the
# IDR is accepted, later P macroblocks carry small residuals and are
# rejected by name.
$rawScene = Join-Path $mk 'ps_scene.yuv'
$ys = 64 * 64; $cs = 32 * 32
$scene = New-Object byte[] (($ys + 2 * $cs) * 5)
foreach ($fi in 0..4) {
  $yval = 128 - 4 * $fi
  $base = $fi * ($ys + 2 * $cs)
  for ($i = 0; $i -lt $ys; $i++) { $scene[$base + $i] = $yval }
  for ($i = 0; $i -lt $cs; $i++) { $scene[$base + $ys + $i] = 128; $scene[$base + $ys + $cs + $i] = 128 }
}
[System.IO.File]::WriteAllBytes($rawScene, $scene)
$annScene = Join-Path $mk 'reject_nonskip_p.264'
& $ff -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i $rawScene -frames:v 5 -c:v libx264 -profile:v baseline -x264-params cabac=0:bframes=0 -f h264 $annScene 2>$null
$out = & $dec $annScene ($annScene + '.oc.yuv') 2>&1 | Out-String
if ($LASTEXITCODE -ne 0 -and $out -match 'non-skip P macroblocks|Intra16 DC residual') { $pass++; Write-Output 'PASS reject-nonskip-p' } else { $fail++; Write-Output ('FAIL reject-nonskip-p :: exit={0} {1}' -f $LASTEXITCODE, (First $out)) }

Write-Output ("avc: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
