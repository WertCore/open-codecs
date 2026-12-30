# H.264/AVC decoder conformance: ocavcdecode must match FFmpeg's native
# h264 decoder sample-for-sample on the streams it accepts, and must
# reject still-pending features by name (named Unsupported error) rather
# than silently misdecode them.
#
# Accepted subset (measured): CAVLC and CABAC, 4:2:0 8-bit, P-skip
# macroblocks, Intra16 prediction (including DC residual), intra NxN
# (Intra_4x4 and Intra_8x8), 8x8 luma transform (CAVLC/CABAC residual and
# inter 8x8), P/B-slices with residual data, B slices (direct spatial/
# temporal, default/implicit/explicit bipred, weighted P-skip), Baseline /
# Main / High SPS parsing, POC types 0 and 2, deblocking.
#
# Rejected by name: interlaced, FMO, SP/SI slices, poc-type-1, non-4:2:0
# chroma, bit depth != 8.
#
# Bit-exact vs FFmpeg oracles required.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff  = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec = Join-Path $root 'target\release\ocavcdecode.exe'
$diff= Join-Path $root 'target\release\ocyuvdiff.exe'
$mk  = Join-Path $root 'tests\clips\_avc'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0
function First($text) { (($text -split "`n")[0]).Trim() }

if (-not (Test-Path $ff))  { Write-Output 'SKIP ffmpeg not found';       exit 0 }
if (-not (Test-Path $dec)) { Write-Output 'SKIP ocavcdecode not built';   exit 0 }
if (-not (Test-Path $diff)){ Write-Output 'SKIP ocyuvdiff not built';     exit 0 }

function New-SolidRaw($path, $w, $h, $frames, $y, $u, $v) {
    $ys = $w * $h; $cs = ($w / 2) * ($h / 2)
    $buf = New-Object byte[] (($ys + 2*$cs) * $frames)
    for ($f = 0; $f -lt $frames; $f++) {
        $b = $f * ($ys + 2*$cs)
        for ($i = 0; $i -lt $ys;   $i++) { $buf[$b + $i] = $y }
        for ($i = 0; $i -lt $cs;   $i++) { $buf[$b + $ys + $i] = $u }
        for ($i = 0; $i -lt $cs;   $i++) { $buf[$b + $ys + $cs + $i] = $v }
    }
    [System.IO.File]::WriteAllBytes($path, $buf)
}

# Encode %RAW% into %ANN%, then diff ocavcdecode vs FFmpeg.
function Test-Exact($name, $encArgs, $rawW, $rawH, $rawFrames, $y, $u, $v, $w, $h, $frames) {
    $raw = Join-Path $mk ($name + '.raw.yuv')
    $ann = Join-Path $mk ($name + '.264')
    $ref = $ann + '.ref.yuv'
    $oc  = $ann + '.oc.yuv'
    New-SolidRaw $raw $rawW $rawH $rawFrames $y $u $v
    $ea  = $encArgs -replace '%RAW%', $raw -replace '%ANN%', $ann
    Invoke-Expression ("& `"$ff`" " + $ea + " 2>`$null") | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ann)) {
        $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return
    }
    & $ff -hide_banner -loglevel error -y -i $ann -f rawvideo -pix_fmt yuv420p $ref 2>$null
    $out = & $dec $ann $oc 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        $script:fail++; Write-Output ('FAIL {0} :: ocavcdecode failed: {1}' -f $name, (First $out)); return
    }
    $same = First (& $diff $ref $oc 8 $w $h $frames 2>&1 | Out-String)
    if ($same -match 'differing 0 ') { $script:pass++; Write-Output ('PASS ' + $name) }
    else                             { $script:fail++; Write-Output ('FAIL {0} :: {1}' -f $name, $same) }
}

# Same exact-oracle check for an existing raw input file.
function Test-ExactRaw($name, $raw, $encArgs, $w, $h, $frames) {
    $ann = Join-Path $mk ($name + '.264')
    $ref = $ann + '.ref.yuv'
    $oc  = $ann + '.oc.yuv'
    $ea  = $encArgs -replace '%RAW%', $raw -replace '%ANN%', $ann
    Invoke-Expression ("& `"$ff`" " + $ea + " 2>`$null") | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ann)) {
        $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return
    }
    & $ff -hide_banner -loglevel error -y -i $ann -f rawvideo -pix_fmt yuv420p $ref 2>$null
    $out = & $dec $ann $oc 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        $script:fail++; Write-Output ('FAIL {0} :: ocavcdecode failed: {1}' -f $name, (First $out)); return
    }
    $same = First (& $diff $ref $oc 8 $w $h $frames 2>&1 | Out-String)
    if ($same -match 'differing 0 ') { $script:pass++; Write-Output ('PASS ' + $name) }
    else                             { $script:fail++; Write-Output ('FAIL {0} :: {1}' -f $name, $same) }
}

# 64x64 4-frame luma patterns that make x264 use 8x8 luma transforms
# (checker/diagonal edges, smooth gradient and full-band noise), with
# chroma gradients so chroma 4x4 residuals are exercised too.
function New-8x8Raw($path, $kind, $frames) {
    $w = 64; $h = 64; $ys = $w * $h; $cs = ($w / 2) * ($h / 2); $fs = $ys + 2*$cs
    $buf = New-Object byte[] ($fs * $frames)
    for ($f = 0; $f -lt $frames; $f++) {
        $b = $f * $fs
        for ($y = 0; $y -lt $h; $y++) {
            for ($x = 0; $x -lt $w; $x++) {
                if ($kind -eq 'checker8') {
                    $v = if ((([int]($x / 8) + [int]($y / 8)) -band 1) -eq 0) { 190 + 7*$f } else { 66 }
                } elseif ($kind -eq 'diag') {
                    $v = if ((([int]($x / 4) + [int]($y / 4)) -band 1) -eq 0) { 210 } else { 50 }
                } elseif ($kind -eq 'grad') {
                    $v = 40 + [int](80*$x / 64) + [int](55*$y / 64) + 5*$f
                } else {
                    $v = ($x*73 + $y*151 + $x*$y*13 + $f*53) % 256
                }
                if ($v -lt 0) { $v += 256 }
                if ($v -gt 255) { $v = 255 }
                $buf[$b + $y*$w + $x] = [byte]$v
            }
        }
        for ($y = 0; $y -lt $h / 2; $y++) {
            for ($x = 0; $x -lt $w / 2; $x++) {
                $u = (100 + 2*$x + 3*$y + 2*$f) % 256
                $vv = (150 - $x + 4*$y + $f) % 256
                if ($vv -lt 0) { $vv += 256 }
                $buf[$b + $ys + $y*($w/2) + $x] = [byte]$u
                $buf[$b + $ys + $cs + $y*($w/2) + $x] = [byte]$vv
            }
        }
    }
    [System.IO.File]::WriteAllBytes($path, $buf)
}

# Rejection case: decode must fail naming the unsupported feature.
function Test-Reject($name, $encCmd, $needle) {
    Invoke-Expression ("& `"$ff`" " + $encCmd + " 2>`$null") | Out-Null
    if ($LASTEXITCODE -ne 0) { $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return }
    $ann = Join-Path $mk ($name + '.264')
    $out = & $dec $ann ($ann + '.oc.yuv') 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $out -match [regex]::Escape($needle)) {
        $script:pass++; Write-Output ('PASS ' + $name + ' (rejected: ' + $needle + ')')
    } else {
        $script:fail++; Write-Output ('FAIL {0} :: expected rejection [{1}], exit={2} out={3}' -f
            $name, $needle, $LASTEXITCODE, (First $out))
    }
}

# --- Exact-oracle cases (must be bit-identical to FFmpeg) ---

# Baseline CAVLC: IDR + P-skips (static), POC type 2.
Test-Exact 'baseline_p_static' (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 5 " +
    "-c:v libx264 -profile:v baseline -x264-params cabac=0:bframes=0 -f h264 %ANN%"
) 64 64 5 128 128 128 64 64 5

# Main CAVLC static: validates Main SPS path.
Test-Exact 'main_p_static' (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 3 " +
    "-c:v libx264 -profile:v main -x264-params cabac=0:bframes=0 -f h264 %ANN%"
) 64 64 3 128 128 128 64 64 3

# High profile CAVLC static: High profile with cabac=0:bframes=0:8x8dct=0 so
# transform_8x8_mode_flag=0.  Validates High profile parsing path.
Test-Exact 'high_p_static' (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 3 " +
    "-c:v libx264 -profile:v high -x264-params cabac=0:bframes=0:8x8dct=0 -f h264 %ANN%"
) 64 64 3 128 128 128 64 64 3

# Single macroblock frame.
Test-Exact 'single_mb' (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 16x16 -r 5 -i %RAW% -frames:v 1 " +
    "-c:v libx264 -profile:v baseline -x264-params cabac=0:bframes=0 -f h264 %ANN%"
) 16 16 1 128 128 128 16 16 1

# Larger frame at QP 40 (residual-free at any QP).
Test-Exact 'large_qp40' (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 128x64 -r 5 -i %RAW% -frames:v 3 " +
    "-qp:v 40 -c:v libx264 -profile:v baseline -x264-params cabac=0:bframes=0 -f h264 %ANN%"
) 128 64 3 128 128 128 128 64 3

# Explicit weighted prediction fade: frames 128,120,112,... produced by
# weighted P-skip prediction.  Exercises weighted_pred_flag=1 + weighted
# prediction table with luma weights (validates 8-273 path).
$rawFade = Join-Path $mk 'ps_fade.yuv'
$ysF = 64 * 64; $csF = 32 * 32
$fade = New-Object byte[] (($ysF + 2*$csF) * 6)
for ($fi = 0; $fi -lt 6; $fi++) {
    $yv = [Math]::Max(128 - 8 * $fi, 64)
    $b  = $fi * ($ysF + 2*$csF)
    for ($i = 0; $i -lt $ysF;  $i++) { $fade[$b + $i] = $yv }
    for ($i = 0; $i -lt $csF;  $i++) { $fade[$b + $ysF + $i] = 128 }
    for ($i = 0; $i -lt $csF;  $i++) { $fade[$b + $ysF + $csF + $i] = 128 }
}
[System.IO.File]::WriteAllBytes($rawFade, $fade)
$annFade = Join-Path $mk 'weighted_fade.264'
& $ff -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i $rawFade -frames:v 6 `
    -c:v libx264 -profile:v main -x264-params "cabac=0:bframes=0:weighted-pred=1:scenecut=0" -f h264 $annFade 2>$null
$refFade = $annFade + '.ref.yuv'; $ocFade = $annFade + '.oc.yuv'
& $ff -hide_banner -loglevel error -y -i $annFade -f rawvideo -pix_fmt yuv420p $refFade 2>$null
$out = & $dec $annFade $ocFade 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    $fail++; Write-Output ('FAIL weighted_fade :: ocavcdecode failed: {0}' -f (First $out))
} else {
    $same = First (& $diff $refFade $ocFade 8 64 64 6 2>&1 | Out-String)
    if ($same -match 'differing 0 ') { $pass++; Write-Output 'PASS weighted_fade' }
    else                             { $fail++; Write-Output ('FAIL weighted_fade :: {0}' -f $same) }
}

# Multi-IDR GOP ordering: 128,120,128,120,... at GOP=2.
# POC resets at every IDR; a global-sort decoder would scramble the order.
$rawFade2 = Join-Path $mk 'ps_fade2.yuv'
$fade2 = New-Object byte[] (($ysF + 2*$csF) * 6)
for ($fi = 0; $fi -lt 6; $fi++) {
    $yv = if ($fi % 2 -eq 0) { 128 } else { 120 }
    $b  = $fi * ($ysF + 2*$csF)
    for ($i = 0; $i -lt $ysF;  $i++) { $fade2[$b + $i] = $yv }
    for ($i = 0; $i -lt $csF;  $i++) { $fade2[$b + $ysF + $i] = 128 }
    for ($i = 0; $i -lt $csF;  $i++) { $fade2[$b + $ysF + $csF + $i] = 128 }
}
[System.IO.File]::WriteAllBytes($rawFade2, $fade2)
$annFade2 = Join-Path $mk 'multi_idr.264'
& $ff -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i $rawFade2 -frames:v 6 -g 2 `
    -c:v libx264 -profile:v main -x264-params "cabac=0:bframes=0:weighted-pred=1:scenecut=0" -f h264 $annFade2 2>$null
$refFade2 = $annFade2 + '.ref.yuv'; $ocFade2 = $annFade2 + '.oc.yuv'
& $ff -hide_banner -loglevel error -y -i $annFade2 -f rawvideo -pix_fmt yuv420p $refFade2 2>$null
$out = & $dec $annFade2 $ocFade2 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    $fail++; Write-Output ('FAIL multi_idr :: ocavcdecode failed: {0}' -f (First $out))
} else {
    $same = First (& $diff $refFade2 $ocFade2 8 64 64 6 2>&1 | Out-String)
    if ($same -match 'differing 0 ') { $pass++; Write-Output 'PASS multi_idr' }
    else                             { $fail++; Write-Output ('FAIL multi_idr :: {0}' -f $same) }
}

# B slices fresh encode: I,B,B,P,B,P ramp luma 100..200 @ 64x64.
# Exercises direct spatial/temporal + default/implicit bipred (weighted_bipred_idc=2).
$rawRb = Join-Path $mk 'ps_ramp_b.yuv'
$lumas = @(100,120,140,160,180,200)
$rb    = New-Object byte[] (($ysF + 2*$csF) * $lumas.Count)
for ($fi = 0; $fi -lt $lumas.Count; $fi++) {
    $yv = $lumas[$fi]; $b = $fi * ($ysF + 2*$csF)
    for ($i = 0; $i -lt $ysF;  $i++) { $rb[$b + $i] = $yv }
    for ($i = 0; $i -lt $csF;  $i++) { $rb[$b + $ysF + $i] = 128 }
    for ($i = 0; $i -lt $csF;  $i++) { $rb[$b + $ysF + $csF + $i] = 128 }
}
[System.IO.File]::WriteAllBytes($rawRb, $rb)
$annRb = Join-Path $mk 'b_ramp_exact.264'
& $ff -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i $rawRb -frames:v 6 `
    -c:v libx264 -profile:v main -x264-params "cabac=0:bframes=2:scenecut=0:ref=1:me=dia" -f h264 $annRb 2>$null
$refRb = $annRb + '.ref.yuv'; $ocRb = $annRb + '.oc.yuv'
& $ff -hide_banner -loglevel error -y -i $annRb -f rawvideo -pix_fmt yuv420p $refRb 2>$null
$out = & $dec $annRb $ocRb 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    $fail++; Write-Output ('FAIL b_ramp_exact :: ocavcdecode failed: {0}' -f (First $out))
} else {
    $same = First (& $diff $refRb $ocRb 8 64 64 6 2>&1 | Out-String)
    if ($same -match 'differing 0 ') { $pass++; Write-Output 'PASS b_ramp_exact' }
    else                             { $fail++; Write-Output ('FAIL b_ramp_exact :: {0}' -f $same) }
}

# B slices pre-baked: b_idc0.264 (I,B,B,P,B,P 64x64 ramp).
# Validates temporal direct + implicit bipred against FFmpeg oracle.
$annIdc0 = Join-Path $mk 'b_idc0.264'
$ocIdc0  = Join-Path $mk 'b_idc0.oc.yuv'
$refIdc0 = $annIdc0 + '.ref.yuv'
$out = & $dec $annIdc0 $ocIdc0 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    $fail++; Write-Output ('FAIL b_idc0 :: ocavcdecode failed: {0}' -f (First $out))
} else {
    & $ff -hide_banner -loglevel error -y -i $annIdc0 -f rawvideo -pix_fmt yuv420p $refIdc0 2>$null
    $same = First (& $diff $refIdc0 $ocIdc0 8 64 64 6 2>&1 | Out-String)
    if ($same -match 'differing 0 ') { $pass++; Write-Output 'PASS b_idc0' }
    else                             { $fail++; Write-Output ('FAIL b_idc0 :: {0}' -f $same) }
}

# CAVLC 8x8 luma transform: High profile P-only and B-frame encodes of four
# residual patterns.  Verifies 8x8 scan/dequant/idct, Intra_8x8 prediction
# and inter transform_size_8x8_flag parsing/reconstruction against FFmpeg.
foreach ($kind in @('checker8', 'diag', 'grad', 'noise')) {
    $raw8 = Join-Path $mk ("cavlc_8x8_$kind.yuv")
    New-8x8Raw $raw8 $kind 4
    Test-ExactRaw "cavlc_8x8_${kind}_p" $raw8 (
        "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 4 " +
        "-c:v libx264 -profile:v high -x264-params cabac=0:bframes=0:8x8dct=1:scenecut=0:ref=1 -f h264 %ANN%"
    ) 64 64 4
    Test-ExactRaw "cavlc_8x8_${kind}_b" $raw8 (
        "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 4 " +
        "-c:v libx264 -profile:v high -x264-params cabac=0:bframes=2:8x8dct=1:scenecut=0:ref=1:me=dia -f h264 %ANN%"
    ) 64 64 4
}

# Non-skip P with residual data: two frames that force libx264 to code
# P-macroblocks with cbp != 0 (frame 0 = solid grey, frame 1 = high-frequency
# checkered pattern).  Verifies that P-frame residual parsing and reconstruction
# (4x4 transform + dequant + inverse scan) is bit-exact.
$rawScene = Join-Path $mk 'ps_scene.yuv'
$ys = 64 * 64; $cs = 32 * 32
$scene = New-Object byte[] (($ys + 2*$cs) * 2)
# frame 0: solid 128
$b = 0
for ($i = 0; $i -lt $ys;   $i++) { $scene[$b + $i] = 128 }
for ($i = 0; $i -lt $cs;   $i++) { $scene[$b + $ys + $i] = 128 }
for ($i = 0; $i -lt $cs;   $i++) { $scene[$b + $ys + $cs + $i] = 128 }
# frame 1: high-frequency check pattern (forces residual in P-macroblocks)
$b = $ys + 2*$cs
for ($y = 0; $y -lt 64; $y++) {
    for ($x = 0; $x -lt 64; $x++) {
        $v = if (($x -shr 2 -band 1) -bxor ($y -shr 2 -band 1) -eq 1) { 200 } else { 56 }
        $scene[$b + $y * 64 + $x] = $v
    }
}
for ($i = 0; $i -lt $cs;   $i++) { $scene[$b + $ys + $i] = 128 }
for ($i = 0; $i -lt $cs;   $i++) { $scene[$b + $ys + $cs + $i] = 128 }
[System.IO.File]::WriteAllBytes($rawScene, $scene)
$annScene = Join-Path $mk 'reject_nonskip_p.264'
& $ff -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i $rawScene -frames:v 2 `
    -c:v libx264 -profile:v baseline -x264-params "cabac=0:bframes=0" -f h264 $annScene 2>$null
$refScene = $annScene + '.ref.yuv'; $ocScene = $annScene + '.oc.yuv'
& $ff -hide_banner -loglevel error -y -i $annScene -f rawvideo -pix_fmt yuv420p $refScene 2>$null
$out = & $dec $annScene $ocScene 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    $fail++; Write-Output ('FAIL reject-nonskip-p :: ocavcdecode failed: {0}' -f (First $out))
} else {
    $same = First (& $diff $refScene $ocScene 8 64 64 2 2>&1 | Out-String)
    if ($same -match 'differing 0 ') { $pass++; Write-Output 'PASS reject-nonskip-p' }
    else                             { $fail++; Write-Output ('FAIL reject-nonskip-p :: {0}' -f $same) }
}

# --- CABAC exact-oracle cases ---

# CABAC P-skip: Main profile static sequence (IDR + P-skip macroblocks).
Test-Exact 'cabac_p_static' (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 5 " +
    "-c:v libx264 -profile:v main -x264-params cabac=1:bframes=0 -f h264 %ANN%"
) 64 64 5 128 128 128 64 64 5

# CABAC 4x4 residual: non-skip P macroblocks with luma/chroma residual.
Test-ExactRaw 'cabac_p_residual' $rawScene (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 2 " +
    "-c:v libx264 -profile:v high -x264-params cabac=1:bframes=0:8x8dct=0 -f h264 %ANN%"
) 64 64 2

# CABAC B slices: direct/implicit bipred and residual with P frames.
Test-ExactRaw 'cabac_b_ramp' $rawRb (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 6 " +
    "-c:v libx264 -profile:v main -x264-params cabac=1:bframes=2:scenecut=0:ref=1:me=dia -f h264 %ANN%"
) 64 64 6

# CABAC Intra_4x4 modes and 4x4 residual (noise frame, 8x8 transform disabled).
$rawCab4 = Join-Path $mk 'cavlc_8x8_noise.yuv'
Test-ExactRaw 'cabac_i_4x4' $rawCab4 (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 1 " +
    "-c:v libx264 -profile:v high -x264-params cabac=1:bframes=0:8x8dct=0:scenecut=0:ref=1 -f h264 %ANN%"
) 64 64 1

# CABAC 8x8 luma transform: I (Intra_8x8 + CAT5 residual), P and B streams
# over the four residual patterns.
foreach ($kind in @('checker8', 'diag', 'grad', 'noise')) {
    $rawCab8 = Join-Path $mk ("cavlc_8x8_$kind.yuv")
    Test-ExactRaw "cabac_8x8_${kind}_i" $rawCab8 (
        "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 1 " +
        "-c:v libx264 -profile:v high -x264-params cabac=1:bframes=0:8x8dct=1:scenecut=0:ref=1 -f h264 %ANN%"
    ) 64 64 1
    Test-ExactRaw "cabac_8x8_${kind}_p" $rawCab8 (
        "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 4 " +
        "-c:v libx264 -profile:v high -x264-params cabac=1:bframes=0:8x8dct=1:scenecut=0:ref=1 -f h264 %ANN%"
    ) 64 64 4
    Test-ExactRaw "cabac_8x8_${kind}_b" $rawCab8 (
        "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 4 " +
        "-c:v libx264 -profile:v high -x264-params cabac=1:bframes=2:8x8dct=1:scenecut=0:ref=1:me=dia -f h264 %ANN%"
    ) 64 64 4
}

# Multi-frame CABAC with an IDR at every picture (repeated SPS/PPS and IDR
# slices with the same frame_num/POC but distinct idr_pic_id).
Test-Exact 'cabac_multi_idr' (
    "-hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 64x64 -r 5 -i %RAW% -frames:v 4 " +
    "-c:v libx264 -profile:v high -x264-params cabac=1:bframes=0:keyint=1:scenecut=0 -f h264 %ANN%"
) 64 64 4 128 128 128 64 64 4

Write-Output ("avc: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
