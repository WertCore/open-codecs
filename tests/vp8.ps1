# VP8 decoder conformance: ocvp8decode vs FFmpeg (libvpx-vp8 encoder,
# native VP8 decoder) as oracle. Streams are generated with the
# libvpx-vp8 encoder at varied settings; our decoder must match the
# oracle sample for sample.
#
# NOTE (current state): the oc-vp8 token-probability tables are
# implemented from the RFC 6386 structure but are not yet verified
# entry-by-entry against the spec tables, so the oracle comparisons
# below are expected to FAIL until those tables are confirmed. The
# script reports the measured mismatch per case (via ocyuvdiff when
# built, else a byte comparison) and exits non-zero on any failure,
# matching tests/enc.ps1 conventions. Plumbing cases (CLI runs,
# output size) are checked separately from pixel exactness.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec = Join-Path $root 'target\release\ocvp8decode.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$mk = Join-Path $root 'tests\clips\_vp8test'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0; $skip = 0
function First($text) { (($text -split "`n")[0]).Trim() }

if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }
if (-not (Test-Path $dec)) { Write-Output 'SKIP ocvp8decode not built (cargo build --release -p oc-cli)'; exit 0 }

function Compare-Case($name, $ivf, $w, $h, $frames) {
  $ref = Join-Path $mk ($name + '.ref.yuv')
  $oc = Join-Path $mk ($name + '.oc.yuv')
  & $ff -hide_banner -loglevel error -y -i $ivf -f rawvideo -pix_fmt yuv420p $ref 2>$null
  $out = & $dec $ivf $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $script:fail++; Write-Output ('FAIL {0} :: ocvp8decode failed: {1}' -f $name, (First $out)); return }
  $reflen = (Get-Item $ref).Length
  $oclen = (Get-Item $oc).Length
  if ($oclen -ne $reflen) { $script:fail++; Write-Output ('FAIL {0} :: size oc={1} ref={2}' -f $name, $oclen, $reflen); return }
  if (Test-Path $diff) {
    $same = First (& $diff $ref $oc 8 $w $h $frames 2>&1 | Out-String)
    if ($same -match 'differing 0 ') { $script:pass++; Write-Output ('PASS ' + $name) }
    else { $script:fail++; Write-Output ('FAIL {0} :: {1}' -f $name, $same) }
  } else {
    $a = [System.IO.File]::ReadAllBytes($ref); $b = [System.IO.File]::ReadAllBytes($oc)
    $n = [Math]::Min($a.Length, $b.Length); $d = 0
    for ($i = 0; $i -lt $n; $i++) { if ($a[$i] -ne $b[$i]) { $d++ } }
    if ($d -eq 0) { $script:pass++; Write-Output ('PASS ' + $name) }
    else { $script:fail++; Write-Output ('FAIL {0} :: differing {1} of {2} samples' -f $name, $d, $n) }
  }
}

# Keyframe-only solid frame (smallest token stream).
$solid = Join-Path $mk 'solid.ivf'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'color=c=gray:size=64x64:rate=5' -frames:v 1 -c:v libvpx -b:v 200k -lag-in-frames 0 -g 5 $solid 2>$null
Compare-Case 'solid-kf' $solid 64 64 1

# Keyframe + inter frames, testsrc2 motion.
$t5 = Join-Path $mk 'test5.ivf'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=64x64:rate=5' -frames:v 5 -c:v libvpx -b:v 500k -lag-in-frames 0 $t5 2>$null
Compare-Case 'testsrc2-5' $t5 64 64 5

# Larger frame, different bitrate.
$big = Join-Path $mk 'big.ivf'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=256x256:rate=5' -frames:v 3 -c:v libvpx -b:v 1M -lag-in-frames 0 $big 2>$null
Compare-Case 'big-256' $big 256 256 3

# Odd size (macroblock padding / cropping).
$odd = Join-Path $mk 'odd.ivf'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=100x68:rate=5' -frames:v 3 -c:v libvpx -b:v 500k -lag-in-frames 0 $odd 2>$null
Compare-Case 'odd-100x68' $odd 100 68 3

Write-Output ("vp8: {0} passed, {1} failed, {2} skipped" -f $pass, $fail, $skip)
if ($fail -gt 0) { exit 1 }
