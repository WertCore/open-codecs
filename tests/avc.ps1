# H.264/AVC decoder conformance: ocavcdecode must match FFmpeg's native
# h264 decoder sample-for-sample on every stream it accepts, and must
# reject the features it does not implement by name (a named Unsupported
# error) rather than misdecode them.
#
# Accepted (measured, 0 differing samples): Baseline, Main and High
# profiles, 4:2:0 and 4:0:0 8-bit; CAVLC and CABAC; I/P/B slices with
# every partition size, intra 4x4/8x8/16x16, I_PCM, the 8x8 transform,
# spatial and temporal direct, explicit and implicit weighted prediction,
# multiple slices, constrained intra, scaling matrices, long reference
# lists, MMCO, open GOPs, intra refresh, frame pictures of field-capable
# sequences, frame cropping and frame_num/POC wrap.
# Rejected by name: field pictures, MBAFF, 4:2:2, 4:4:4, bit depth != 8,
# lossless transform bypass, FMO/ASO slice groups, SP/SI slices, data
# partitioning, redundant pictures, SVC/MVC.
#
# The I_PCM cases use the committed streams in crates/oc-avc/tests/data
# (libx264 never emits I_PCM); tests/avc_pcm_gen.py and
# tests/avc_pcm_cabac_gen.py regenerate them.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec = Join-Path $root 'target\release\ocavcdecode.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$mk = Join-Path $root 'tests\clips\_avc'
$data = Join-Path $root 'crates\oc-avc\tests\data'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0
function First($text) { (($text -split "`n")[0]).Trim() }
# Run ocavcdecode; $LASTEXITCODE is its exit code. Each output line is
# turned into plain text: Windows PowerShell wraps stderr lines in error
# records, and formatting those breaks long messages over several lines.
function Invoke-Decoder($in, $yuv) { (& $dec $in $yuv 2>&1 | ForEach-Object { [string]$_ }) -join "`n" }

if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }
if (-not (Test-Path $dec)) { Write-Output 'SKIP ocavcdecode not built'; exit 0 }
if (-not (Test-Path $diff)) { Write-Output 'SKIP ocyuvdiff not built'; exit 0 }

$testsrc = 'testsrc2=size={0}x{1}:rate=25'
$mandel = 'mandelbrot=size={0}x{1}:rate=25'
$noise = 'testsrc2=size={0}x{1}:rate=25,noise=alls=60:allf=t'
$fadeSrc = 'testsrc2=size={0}x{1}:rate=25,fade=in:0:15,fade=out:15:15'

# Compare an existing Annex B stream with FFmpeg's decode.
function Compare-Stream($name, $ann, $w, $h, $pixFmt) {
  $ref = $ann + '.ref.yuv'
  $oc = $ann + '.oc.yuv'
  & $ff -hide_banner -loglevel error -y -i $ann -f rawvideo -pix_fmt $pixFmt $ref 2>$null
  $out = Invoke-Decoder $ann $oc
  if ($LASTEXITCODE -ne 0) { $script:fail++; Write-Output ('FAIL {0} :: ocavcdecode failed: {1}' -f $name, (First $out)); return }
  if ($pixFmt -eq 'gray') {
    # 4:0:0: ocavcdecode writes luma only, like FFmpeg's gray output, so
    # the files compare sample for sample without a frame layout.
    if ((Get-Item $oc).Length -ne (Get-Item $ref).Length) { $script:fail++; Write-Output ('FAIL {0} :: output size differs' -f $name); return }
    $same = First (& $diff $ref $oc 8 2>&1 | Out-String)
  } else {
    $frames = [int]((Get-Item $oc).Length / ($w * $h * 3 / 2))
    $same = First (& $diff $ref $oc 8 $w $h $frames 2>&1 | Out-String)
  }
  if ($same -match 'differing 0 ') { $script:pass++; Write-Output ('PASS ' + $name) }
  else { $script:fail++; Write-Output ('FAIL {0} :: {1}' -f $name, $same) }
}

# Encode a lavfi source with libx264 and require a bit-exact decode.
function Test-Exact($name, $src, $w, $h, $frames, $x264, $extra = '', $pixFmt = 'yuv420p') {
  $ann = Join-Path $mk ($name + '.264')
  $lavfi = $src -f $w, $h
  $cmd = "-hide_banner -loglevel error -y -f lavfi -i `"$lavfi`" -frames:v $frames -pix_fmt $pixFmt $extra -c:v libx264 -x264-params `"$x264`" -f h264 `"$ann`""
  Invoke-Expression ("& `"$ff`" " + $cmd + " 2>`$null") | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ann)) { $script:fail++; Write-Output ('FAIL {0} :: encode failed' -f $name); return }
  Compare-Stream $name $ann $w $h $pixFmt
}

# Encode a stream that must fail naming the unsupported feature.
function Test-Reject($name, $x264, $pixFmt, $needle, $extra = '') {
  $ann = Join-Path $mk ($name + '.264')
  $lavfi = $testsrc -f 64, 64
  $cmd = "-hide_banner -loglevel error -y -f lavfi -i `"$lavfi`" -frames:v 6 -pix_fmt $pixFmt $extra -c:v libx264 -x264-params `"$x264`" -f h264 `"$ann`""
  Invoke-Expression ("& `"$ff`" " + $cmd + " 2>`$null") | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ann)) { $script:fail++; Write-Output ('FAIL {0} :: encode failed' -f $name); return }
  $out = Invoke-Decoder $ann ($ann + '.oc.yuv')
  if ($LASTEXITCODE -ne 0 -and $out -match [regex]::Escape($needle)) { $script:pass++; Write-Output ('PASS {0} (rejected: {1})' -f $name, $needle) }
  else { $script:fail++; Write-Output ('FAIL {0} :: expected rejection [{1}], exit={2} out={3}' -f $name, $needle, $LASTEXITCODE, (First $out)) }
}

$b = 'bframes=3:b-pyramid=normal'

# Entropy coding x slice types, per profile.
Test-Exact 'i_cavlc' $testsrc 352 288 4 'cabac=0:keyint=1' '-profile:v baseline'
Test-Exact 'i_cabac' $testsrc 352 288 4 'keyint=1' '-profile:v main'
Test-Exact 'p_cavlc' $testsrc 352 288 20 'cabac=0:bframes=0:ref=4' '-profile:v baseline'
Test-Exact 'p_cabac' $testsrc 352 288 20 'bframes=0' '-profile:v main'
Test-Exact 'b_cavlc' $testsrc 352 288 20 "cabac=0:$b" '-profile:v main'
Test-Exact 'b_cabac' $testsrc 352 288 20 $b '-profile:v main'
Test-Exact 'high_8x8' $testsrc 352 288 20 $b '-profile:v high'
Test-Exact 'high_8x8_cavlc' $testsrc 352 288 20 "cabac=0:$b" '-profile:v high'

# Prediction tools.
Test-Exact 'm_base' $mandel 320 240 30 $b
Test-Exact 'm_pyramid' $mandel 320 240 30 'bframes=5:b-pyramid=normal:ref=4'
Test-Exact 'm_temporal' $mandel 320 240 30 "$b`:direct=temporal:weightb=0"
Test-Exact 'm_temporal_cavlc' $mandel 320 240 30 "cabac=0:$b`:direct=temporal:weightb=0"
Test-Exact 'm_allparts' $mandel 320 240 30 "$b`:partitions=all"
Test-Exact 'm_refs16' $mandel 320 240 30 'ref=16:bframes=8:b-pyramid=normal'
Test-Exact 'm_cip' $mandel 320 240 30 'bframes=0:constrained-intra=1' '-profile:v main'
Test-Exact 'fade_wp' $fadeSrc 320 240 30 'bframes=0:weightp=2' '-profile:v main'
Test-Exact 'fade_wp_cavlc' $fadeSrc 320 240 30 'cabac=0:bframes=0:weightp=2' '-profile:v main'
Test-Exact 'fade_wp_b' $fadeSrc 320 240 30 "$b`:weightp=2"

# Slices, quantisation, deblocking.
Test-Exact 'm_slices' $mandel 320 240 30 'slices=4'
Test-Exact 'm_slices_cavlc' $mandel 320 240 30 'cabac=0:slices=3' '-profile:v main'
Test-Exact 'm_cqm' $mandel 320 240 30 'cqm=jvt'
Test-Exact 'm_deblock' $mandel 320 240 30 'deblock=-3,2'
Test-Exact 'm_nodeblock' $mandel 320 240 30 'no-deblock=1'
Test-Exact 'm_qp51' $mandel 320 240 30 'qp=51'
Test-Exact 'm_qp5' $mandel 320 240 30 'qp=5'
Test-Exact 'noise_cabac' $noise 320 240 12 'bframes=0:qp=1' '-profile:v main'
Test-Exact 'noise_cavlc' $noise 320 240 12 'cabac=0:bframes=0:qp=1' '-profile:v main'
Test-Exact 'noise_8x8' $noise 320 240 12 'bframes=1:qp=1'

# Stream structure.
Test-Exact 'odd_crop' $mandel 318 206 20 $b
Test-Exact 'tiny' $testsrc 16 16 10 $b
Test-Exact 'opengop' $mandel 320 240 60 "$b`:keyint=20:open-gop=1"
Test-Exact 'irefresh' $mandel 320 240 60 'bframes=0:keyint=15:intra-refresh=1' '-profile:v main'
Test-Exact 'longwrap' $testsrc 320 240 300 "$b`:ref=2:keyint=300"
Test-Exact 'fakeint' $mandel 320 240 20 "$b`:fake-interlaced=1"
Test-Exact 'fakeint_cavlc' $mandel 320 240 20 "cabac=0:$b`:fake-interlaced=1"
Test-Exact 'gray' $testsrc 64 64 6 'bframes=2' '' 'gray'

# SPS switch: two streams with different log2_max_frame_num/POC widths
# back to back. The second IDR must reset frame_num/POC wrap state and
# flush the first stream's pictures in order.
foreach ($pair in @(@('opengop', 'longwrap'), @('longwrap', 'opengop'))) {
  $name = 'switch_{0}_{1}' -f $pair[0], $pair[1]
  $ann = Join-Path $mk ($name + '.264')
  # No pipeline here: it would unroll the byte arrays into single bytes.
  [byte[]]$a = [System.IO.File]::ReadAllBytes((Join-Path $mk ($pair[0] + '.264')))
  [byte[]]$b2 = [System.IO.File]::ReadAllBytes((Join-Path $mk ($pair[1] + '.264')))
  $joined = New-Object byte[] ($a.Length + $b2.Length)
  [System.Array]::Copy($a, 0, $joined, 0, $a.Length)
  [System.Array]::Copy($b2, 0, $joined, $a.Length, $b2.Length)
  [System.IO.File]::WriteAllBytes($ann, $joined)
  Compare-Stream $name $ann 320 240 'yuv420p'
}

# Committed I_PCM streams (hand-built; libx264 never emits I_PCM).
Compare-Stream 'pcm_cavlc' (Join-Path $data 'pcm_cavlc.264') 48 32 'yuv420p'
Compare-Stream 'pcm_cabac' (Join-Path $data 'pcm_cabac.264') 48 16 'yuv420p'

# A damaged last slice is only met while flushing: it must fail the run,
# not shorten the output silently.
$ann = Join-Path $mk 'damaged_tail.264'
[byte[]]$a = [System.IO.File]::ReadAllBytes((Join-Path $data 'main_cabac_b.264'))
for ($i = $a.Length - 30; $i -lt $a.Length; $i++) { $a[$i] = 0xff }
[System.IO.File]::WriteAllBytes($ann, $a)
$out = Invoke-Decoder $ann ($ann + '.oc.yuv')
if ($LASTEXITCODE -ne 0 -and $out -match 'H\.264') { $pass++; Write-Output 'PASS damaged_tail (reported)' }
else { $fail++; Write-Output ('FAIL damaged_tail :: exit={0} out={1}' -f $LASTEXITCODE, (First $out)) }

# Rejections (named Unsupported, never silent misdecoding).
Test-Reject 'reject_mbaff' 'interlaced=1:bff=1' 'yuv420p' 'MBAFF frames'
Test-Reject 'reject_422' 'bframes=0' 'yuv422p' '4:2:2'
Test-Reject 'reject_444' 'bframes=0' 'yuv444p' '4:4:4'
Test-Reject 'reject_10bit' 'bframes=0' 'yuv420p10le' 'bit depth != 8'
Test-Reject 'reject_lossless' 'bframes=0:qp=0' 'yuv420p' 'lossless transform bypass' '-profile:v high444'

Write-Output ('avc: {0} passed, {1} failed' -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
