# Encoder conformance: ochevcenc writes an HEVC stream whose first
# frame is all-intra (IDR) and whose following frames use an
# I-B-B-P GOP (fractional-pel ME, merge/skip, AMVP, bi-predictive B
# slices): 64x64 CTUs, transform units split 32->16->8 with coded
# residuals.  FFmpeg is the oracle: its decode must match our decoder
# sample for sample, and the stream must stay close to the input.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$encdec = Join-Path $root 'target\release\ochevcenc.exe'
$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$mk = Join-Path $root 'tests\clips\_enc'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0
function First($text) { (($text -split "`n")[0]).Trim() }

if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }
if (-not (Test-Path $encdec)) { Write-Output 'SKIP ochevcenc not built'; exit 0 }

$in = Join-Path $mk 'in.yuv'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=256x256:rate=5' -frames:v 3 -pix_fmt yuv420p -f rawvideo $in 2>$null

foreach ($qp in @(20, 32)) {
  $ann = Join-Path $mk ('enc_qp' + $qp + '.265')
  $mp4 = $ann + '.mp4'
  $ref = $ann + '.ref.yuv'
  $oc = $ann + '.oc.yuv'
  & $encdec $in $ann 256x256 --frames 3 --qp $qp 2>$null
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL qp{0} :: ochevcenc failed' -f $qp); continue }
  & $ff -hide_banner -loglevel error -y -i $ann -c:v copy -tag:v hvc1 $mp4 2>$null
  & $ff -hide_banner -loglevel error -y -i $ann -f rawvideo -pix_fmt yuv420p $ref 2>$null
  $out = & $ocdec $mp4 $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL qp{0} :: ocdecode failed: {1}' -f $qp, (First $out)); continue }
  $same = First (& $diff $ref $oc 8 256 256 3 2>&1 | Out-String)
  # Closeness to the input at this QP (mean abs diff well under the
  # zero-residual prediction-only baseline of ~10+ on this content).
  $close = $true
  $a = [System.IO.File]::ReadAllBytes($in); $b = [System.IO.File]::ReadAllBytes($oc)
  $n = [Math]::Min($a.Length, $b.Length); $sum = 0L
  for ($i = 0; $i -lt $n; $i++) { $sum += [Math]::Abs([int]$a[$i] - [int]$b[$i]) }
  if ($n -eq 0 -or ($sum / $n) -gt 8) { $close = $false }
  if (($same -match 'differing 0 ') -and $close) { $pass++; Write-Output ('PASS qp{0}' -f $qp) }
  else { $fail++; Write-Output ('FAIL qp{0} :: {1} close={2}' -f $qp, $same, $close) }
}
# Inter check: the qp32 stream's frames must be I,P,P (IDR then two
# P slices), proving the later frames really are inter-coded.
$probe = Join-Path (Split-Path $ff) 'ffprobe.exe'
if (-not (Test-Path $probe)) { $fail++; Write-Output 'FAIL inter :: ffprobe not found' }
else {
  $ann32 = Join-Path $mk 'enc_qp32.265'
  $types = (& $probe -hide_banner -select_streams v:0 -show_entries frame=pict_type -of csv=p=0 $ann32 2>$null) -join ','
  if ($types -match '^I,P,P$') { $pass++; Write-Output 'PASS inter' }
  else { $fail++; Write-Output ('FAIL inter :: pict_type={0}' -f $types) }
}
# GOP check: a 7-frame stream must be I,B,B,P,B,B,P in display order
# (ffprobe reports frames in presentation order), decode bit-exact
# between FFmpeg and ocdecode in both Annex B and MP4 (ctts) form,
# and every decoded frame must be closer to its own source frame
# than to any other (testsrc2: adjacent-frame order discrimination;
# slow content such as mandelbrot cannot detect a POC swap).
$in7 = Join-Path $mk 'in7.yuv'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=256x256:rate=5' -frames:v 7 -pix_fmt yuv420p -f rawvideo $in7 2>$null
$gop = Join-Path $mk 'gop.265'
& $encdec $in7 $gop 256x256 --frames 7 --qp 32 2>$null
if ($LASTEXITCODE -ne 0) { $fail++; Write-Output 'FAIL gop :: ochevcenc failed' }
else {
  $gref = $gop + '.ref.yuv'; $goc = $gop + '.oc.yuv'
  & $ff -hide_banner -loglevel error -y -i $gop -f rawvideo -pix_fmt yuv420p $gref 2>$null
  $outg = & $ocdec $gop $goc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL gop :: ocdecode failed: {0}' -f (First $outg)) }
  else {
    $sameG = First (& $diff $gref $goc 8 256 256 7 2>&1 | Out-String)
    if ($sameG -match 'differing 0 ') { $pass++; Write-Output 'PASS gop-annexb' }
    else { $fail++; Write-Output ('FAIL gop-annexb :: {0}' -f $sameG) }
    # Display-order discrimination on luma: own frame must beat every
    # other source frame for each decoded frame (FFmpeg output).
    $inb = [System.IO.File]::ReadAllBytes($in7); $decb = [System.IO.File]::ReadAllBytes($gref)
    $luma = 256 * 256; $orderOk = $true
    for ($f = 0; $f -lt 7; $f++) {
      $own = 0L; for ($i = 0; $i -lt $luma; $i++) { $own += [Math]::Abs([int]$decb[$f * $luma + $i] - [int]$inb[$f * $luma + $i]) }
      $own = $own / $luma
      for ($g = 0; $g -lt 7; $g++) {
        if ($g -eq $f) { continue }
        $other = 0L; for ($i = 0; $i -lt $luma; $i++) { $other += [Math]::Abs([int]$decb[$f * $luma + $i] - [int]$inb[$g * $luma + $i]) }
        if ($own -ge ($other / $luma)) { $orderOk = $false }
      }
    }
    if ($orderOk) { $pass++; Write-Output 'PASS gop-order' }
    else { $fail++; Write-Output 'FAIL gop-order :: a frame is closer to a neighbour source than its own' }
  }
  if (-not (Test-Path $probe)) { $fail++; Write-Output 'FAIL gop-types :: ffprobe not found' }
  else {
    $gtypes = (& $probe -hide_banner -select_streams v:0 -show_entries frame=pict_type -of csv=p=0 $gop 2>$null) -join ','
    if ($gtypes -match '^I,B,B,P,B,B,P$') { $pass++; Write-Output 'PASS gop-types' }
    else { $fail++; Write-Output ('FAIL gop-types :: pict_type={0}' -f $gtypes) }
  }
  $gmp4 = $gop + '.mp4'
  & $encdec $in7 $gmp4 256x256 --frames 7 --qp 32 2>$null
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output 'FAIL gop-mp4 :: ochevcenc failed' }
  else {
    $grefm = $gmp4 + '.ref.yuv'; $gocm = $gmp4 + '.oc.yuv'
    & $ff -hide_banner -loglevel error -y -i $gmp4 -f rawvideo -pix_fmt yuv420p $grefm 2>$null
    $outgm = & $ocdec $gmp4 $gocm 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL gop-mp4 :: ocdecode failed: {0}' -f (First $outgm)) }
    else {
      $sameGM = First (& $diff $grefm $gocm 8 256 256 7 2>&1 | Out-String)
      if ($sameGM -match 'differing 0 ') { $pass++; Write-Output 'PASS gop-mp4' }
      else { $fail++; Write-Output ('FAIL gop-mp4 :: {0}' -f $sameGM) }
    }
  }
}
# POC-lsb wrap (20 frames > 16) and QP extremes, 128x128 GOP.
$in20 = Join-Path $mk 'in20.yuv'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=128x128:rate=5' -frames:v 20 -pix_fmt yuv420p -f rawvideo $in20 2>$null
foreach ($case in @(@(20, 32, 'wrap20'), @(7, 0, 'qp0'), @(7, 51, 'qp51'))) {
  $nf = $case[0]; $qp = $case[1]; $tag = $case[2]
  $enc = Join-Path $mk ($tag + '.265')
  & $encdec $in20 $enc 128x128 --frames $nf --qp $qp 2>$null
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: ochevcenc failed' -f $tag); continue }
  $r = $enc + '.ref.yuv'; $o = $enc + '.oc.yuv'
  & $ff -hide_banner -loglevel error -y -i $enc -f rawvideo -pix_fmt yuv420p $r 2>$null
  $outx = & $ocdec $enc $o 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: ocdecode failed: {1}' -f $tag, (First $outx)); continue }
  $sameX = First (& $diff $r $o 8 128 128 $nf 2>&1 | Out-String)
  if ($sameX -match 'differing 0 ') { $pass++; Write-Output ('PASS ' + $tag) }
  else { $fail++; Write-Output ('FAIL {0} :: {1}' -f $tag, $sameX) }
}
# MP4 output: the muxed file must decode identically in FFmpeg and ocdecode.
$mp4 = Join-Path $mk 'enc_qp32.mp4'
$refm = $mp4 + '.ref.yuv'
$ocm = $mp4 + '.oc.yuv'
& $encdec $in $mp4 256x256 --frames 3 --qp 32 2>$null
& $ff -hide_banner -loglevel error -y -i $mp4 -f rawvideo -pix_fmt yuv420p $refm 2>$null
$outm = & $ocdec $mp4 $ocm 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL mp4 :: ocdecode failed: {0}' -f (First $outm)) }
else {
  $sameM = First (& $diff $refm $ocm 8 256 256 3 2>&1 | Out-String)
  if ($sameM -match 'differing 0 ') { $pass++; Write-Output 'PASS mp4' }
  else { $fail++; Write-Output ('FAIL mp4 :: {0}' -f $sameM) }
}
Write-Output ("enc: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }