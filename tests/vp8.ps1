# VP8 decoder conformance: ocvp8decode vs FFmpeg (libvpx-vp8 encoder,
# FFmpeg's native VP8 decoder) as oracle. Streams are generated with
# the libvpx-vp8 encoder at varied settings; our decoder must match
# the oracle sample for sample.
#
# Coverage: solid keyframe; inter motion; larger and odd sizes
# (macroblock padding); altref (2-pass lag-10/auto-alt-ref, hidden
# packets are not emitted by our decoder and are dropped from the
# oracle with -fps_mode passthrough); segmentation and 2/4/8 token
# partitions (-error-resilient partitions -slices N); golden-refresh
# heavy streams (-g large); and a hand-built `vp08` MP4 (tests/
# vp8_mp4_gen.py, since FFmpeg's MP4 muxer cannot write vp08) decoded
# through the MP4 path. Each case is checked against FFmpeg with
# ocyuvdiff (when built, else a byte comparison); exits non-zero on
# any failure, matching tests/enc.ps1 conventions.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec = Join-Path $root 'target\release\ocvp8decode.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$mk = Join-Path $root 'tests\clips\_vp8test'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0; $skip = 0
function First($text) { (($text -split "`n")[0]).Trim() }

$py = $null
foreach ($cand in @((Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.15-64\python.exe'), 'python', 'py')) {
  if ($cand -and (Get-Command $cand -ErrorAction SilentlyContinue)) {
    & $cand --version 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { $py = $cand; break }
  }
}

if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }
if (-not (Test-Path $dec)) { Write-Output 'SKIP ocvp8decode not built (cargo build --release -p oc-cli)'; exit 0 }

# `$frames` is the number of shown frames our decoder emits (hidden
# altref packets are skipped, and -fps_mode passthrough keeps FFmpeg
# from duplicating the previous shown frame into those slots).
function Count-Hidden($ivf) {
  $b = [System.IO.File]::ReadAllBytes($ivf)
  $pos = 32; $hidden = 0
  while ($pos + 12 -le $b.Length) {
    $size = [BitConverter]::ToUInt32($b, $pos)
    $pos += 12
    if ($pos -ge $b.Length) { break }
    if ((([int]$b[$pos] -shr 4) -band 1) -eq 0) { $hidden++ }
    $pos += $size
  }
  return $hidden
}

function Compare-Case($name, $infile, $w, $h, $frames) {
  $ref = Join-Path $mk ($name + '.ref.yuv')
  $oc = Join-Path $mk ($name + '.oc.yuv')
  & $ff -hide_banner -loglevel error -y -i $infile -fps_mode passthrough -f rawvideo -pix_fmt yuv420p $ref 2>$null
  $out = & $dec $infile $oc 2>&1 | Out-String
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

# Altref: 2-pass with lag-in-frames/auto-alt-ref. The encoder emits
# hidden (show_frame=0) packets that update the altref reference;
# our decoder only outputs shown frames and FFmpeg's passthrough drops
# the hidden slots, so the 60 shown frames must match byte for byte.
$alt = Join-Path $mk 'altref.ivf'
$passlog = Join-Path $mk 'altref_pass'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=128x96:rate=5' -frames:v 60 -c:v libvpx -b:v 300k -pass 1 -passlogfile $passlog -lag-in-frames 10 -auto-alt-ref 1 -f null NUL 2>$null
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=128x96:rate=5' -frames:v 60 -c:v libvpx -b:v 300k -pass 2 -passlogfile $passlog -lag-in-frames 10 -auto-alt-ref 1 $alt 2>$null
if ((Count-Hidden $alt) -lt 1) {
  $fail++; Write-Output 'FAIL altref :: generated stream has no hidden packets'
} else {
  Compare-Case 'altref' $alt 128 96 60
}

# Segmentation enabled + multi-partition token streams (partitions
# flag, 2 / 4 / 8 slices map to 2 / 4 / 8 token partitions).
$seg4 = Join-Path $mk 'seg4.ivf'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=128x96:rate=5' -frames:v 30 -c:v libvpx -b:v 300k -lag-in-frames 0 -g 10 -error-resilient partitions -slices 4 $seg4 2>$null
Compare-Case 'seg-parts4' $seg4 128 96 30

$seg2 = Join-Path $mk 'seg2.ivf'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=128x96:rate=5' -frames:v 5 -c:v libvpx -b:v 300k -lag-in-frames 0 -g 10 -error-resilient partitions -slices 2 $seg2 2>$null
Compare-Case 'seg-parts2' $seg2 128 96 5

$seg8 = Join-Path $mk 'seg8.ivf'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=128x96:rate=5' -frames:v 5 -c:v libvpx -b:v 300k -lag-in-frames 0 -g 10 -error-resilient partitions -slices 8 $seg8 2>$null
Compare-Case 'seg-parts8' $seg8 128 96 5

# Golden-reference refresh heavy: long GOP without altref refreshes
# the golden frame repeatedly.
$gf = Join-Path $mk 'golden.ivf'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x96:rate=5' -frames:v 60 -c:v libvpx -b:v 300k -lag-in-frames 0 -g 100 $gf 2>$null
Compare-Case 'golden-refresh' $gf 128 96 60

# Hand-built `vp08` MP4 carrying the altref stream: exercises the MP4
# demux path in ocvp8decode against FFmpeg reading the same file.
if ($py) {
  $mp4 = Join-Path $mk 'altref.mp4'
  & $py (Join-Path $root 'tests\vp8_mp4_gen.py') $alt $mp4 2>$null
  Compare-Case 'mp4-vp08-altref' $mp4 128 96 60
} else {
  $skip++; Write-Output 'SKIP mp4-vp08-altref (python not found)'
}

Write-Output ("vp8: {0} passed, {1} failed, {2} skipped" -f $pass, $fail, $skip)
if ($fail -gt 0) { exit 1 }
