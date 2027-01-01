# tests/mjpeg.ps1 - MJPEG (ITU-T T.81 baseline and extended sequential)
# regression against FFmpeg, with libjpeg-turbo as a second oracle.
#
# FFmpeg's MJPEG encoder codes the streams (4:2:0, 4:2:2 and 4:4:4, at even
# and odd sizes, with optimal and with Annex K Huffman tables, across the
# quality range) and its decoder reads them back as the oracle; our
# ocmjpegdecode must agree with it on every sample within one. The frames
# examples/mjpeg_gen writes cover what FFmpeg's encoder cannot (greyscale,
# 4:4:0, 4:1:1, restart markers, several scans, shared tables) and are
# compared in the crate's tests (cargo test -p oc-mjpeg). When Pillow is
# installed, libjpeg-turbo codes and decodes a few frames too
# (tests/mjpeg_pil.py): odd 4:2:0, greyscale, and a progressive frame.
#
# Why "within one" and not sample for sample: T.81 A.3.3 fixes the inverse
# DCT as a real-valued sum and no finite-precision realisation of it, so no
# two JPEG decoders are bit-exact. oc-mjpeg computes the rounded sum itself;
# FFmpeg's integer approximation of it lands one off on about one sample in
# a hundred, and libjpeg-turbo's does on others (the two oracles differ
# from each other the same way). examples/mjpeg_exact holds our transform to
# the written sum on every frame here, with zero mismatches. A difference
# larger than one is what a layout or entropy decoding error looks like,
# and none is tolerated.
#
# Also covered: AVI, Matroska, MP4 and MOV muxed by FFmpeg decode to the
# same bytes as the raw stream; one and four threads give the same output;
# ocprobe lists a stream; the refused features are refused by name.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
if (-not (Test-Path $ff)) {
    # Worktrees do not carry the repo-local tools directory; fall back to
    # the main checkout's copy so the suite also runs there.
    $fallback = Join-Path $root '..\..\.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
    $fallback = [System.IO.Path]::GetFullPath($fallback)
    if (Test-Path $fallback) { $ff = $fallback }
}
if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }

Push-Location $root
try {
    cargo build --release -p oc-cli --bin ocmjpegdecode --bin ocyuvdiff --bin ocprobe | Out-Null
    cargo build --release -p oc-mjpeg --examples | Out-Null
} finally {
    Pop-Location
}
$dec = Join-Path $root 'target\release\ocmjpegdecode.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$probe = Join-Path $root 'target\release\ocprobe.exe'
$exact = Join-Path $root 'target\release\examples\mjpeg_exact.exe'
$gen = Join-Path $root 'target\release\examples\mjpeg_gen.exe'
if (-not (Test-Path $dec) -or -not (Test-Path $diff) -or -not (Test-Path $exact)) {
    Write-Output 'FAIL ocmjpegdecode, ocyuvdiff or mjpeg_exact were not built'; exit 1
}
$fixtures = Join-Path $root 'crates\oc-mjpeg\tests'
$work = Join-Path $root '.scratch\mjpeg'
New-Item -ItemType Directory -Force -Path (Join-Path $work 'generated') | Out-Null
$pass = 0; $fail = 0; $skip = 0
function First($text) { (($text -split "`n")[0]).Trim() }
function Same-Bytes($a, $b) {
    if (-not (Test-Path $a) -or -not (Test-Path $b)) { return $false }
    return (Get-FileHash $a -Algorithm MD5).Hash -eq (Get-FileHash $b -Algorithm MD5).Hash
}

# Python with Pillow (libjpeg-turbo) for the second oracle, when present.
$py = $null
foreach ($cand in @((Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.15-64\python.exe'), 'python', 'py')) {
    if ($cand -and (Get-Command $cand -ErrorAction SilentlyContinue)) {
        & $cand -c 'import PIL' 2>$null
        if ($LASTEXITCODE -eq 0) { $py = $cand; break }
    }
}
$pilHelper = Join-Path $root 'tests\mjpeg_pil.py'

# Decodes `$source` with ocmjpegdecode, compares with FFmpeg's decode of
# `$file` sample by sample, and passes when no sample differs by more than
# one. Our output stays in `$work\$name.oc.yuv` for the byte comparisons.
function Compare-Case($name, $file, $pixfmt, $w, $h, $frames, $chroma, $source = $file) {
    # What ocyuvdiff calls greyscale.
    if ($chroma -eq 'gray') { $chroma = 400 }
    $ref = Join-Path $work ($name + '.ref.yuv')
    $oc = Join-Path $work ($name + '.oc.yuv')
    Remove-Item $ref, $oc -ErrorAction SilentlyContinue
    & $ff -hide_banner -loglevel error -y -i $file -f rawvideo -pix_fmt $pixfmt $ref 2>$null
    if (-not (Test-Path $ref)) { $script:fail++; Write-Output ('FAIL {0} :: ffmpeg decoded no reference' -f $name); return }
    $out = & $dec $source $oc 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) { $script:fail++; Write-Output ('FAIL {0} :: ocmjpegdecode failed: {1}' -f $name, (First $out)); return }
    $reflen = (Get-Item $ref).Length
    $oclen = (Get-Item $oc).Length
    if ($oclen -ne $reflen) { $script:fail++; Write-Output ('FAIL {0} :: size oc={1} ref={2}' -f $name, $oclen, $reflen); return }
    $line = First (& $diff $ref $oc 8 $w $h $frames $chroma 2>&1 | Out-String)
    if ($line -match 'samples [1-9]\d*\s+differing (\d+)\s+max (\d+)') {
        if ([int]$Matches[2] -le 1) {
            $script:pass++
            Write-Output ('PASS {0} ({1} frames, differing {2}, max {3})' -f $name, $frames, $Matches[1], $Matches[2])
        } else {
            $script:fail++; Write-Output ('FAIL {0} :: {1}' -f $name, $line)
        }
    } else {
        $script:fail++; Write-Output ('FAIL {0} :: ocyuvdiff: {1}' -f $name, $line)
    }
}

# The second oracle on a single frame: libjpeg-turbo's samples against our
# output, luma always and chroma when it is coded at the luma's resolution.
function Compare-Libjpeg($name, $file, $w, $h, $chroma) {
    if (-not $py) { $script:skip++; Write-Output ('SKIP {0} (python with Pillow not found)' -f $name); return }
    $out = & $py $pilHelper decode $file (Join-Path $work ($name + '.oc.yuv')) $w $h $chroma 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0) { $script:pass++; Write-Output ('PASS {0}-libjpeg ({1})' -f $name, (First $out)) }
    else { $script:fail++; Write-Output ('FAIL {0}-libjpeg :: {1}' -f $name, (First $out)) }
}

# ocmjpegdecode must refuse the frame, naming the feature.
function Expect-Refused($name, $file, $because) {
    $out = & $dec $file (Join-Path $work 'refused.yuv') 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $out -match [regex]::Escape($because)) {
        $script:pass++; Write-Output ('PASS {0}' -f $name)
    } else {
        $script:fail++; Write-Output ('FAIL {0} :: exit {1}, output: {2}' -f $name, $LASTEXITCODE, (First $out))
    }
}

# --- FFmpeg-coded streams: every layout its encoder writes ---------------

$stream = Join-Path $work 't420.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=64x64:rate=5' -frames:v 5 -c:v mjpeg $stream 2>$null
Compare-Case 'ffmpeg-420-64x64' $stream 'yuvj420p' 64 64 5 420

$s422 = Join-Path $work 't422.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=64x64:rate=5' -frames:v 5 -c:v mjpeg -pix_fmt yuvj422p $s422 2>$null
Compare-Case 'ffmpeg-422-64x64' $s422 'yuvj422p' 64 64 5 422

$s444 = Join-Path $work 't444.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=96x64:rate=5' -frames:v 5 -c:v mjpeg -pix_fmt yuvj444p $s444 2>$null
Compare-Case 'ffmpeg-444-96x64' $s444 'yuvj444p' 96 64 5 444

# Annex K Huffman tables (the ones every baseline decoder must know).
$sk = Join-Path $work 'tk.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=128x96:rate=5' -frames:v 5 -c:v mjpeg -huffman default $sk 2>$null
Compare-Case 'ffmpeg-annexk-420-128x96' $sk 'yuvj420p' 128 96 5 420

# Both ends of the quality range: nearly every coefficient coded, or few.
$sq2 = Join-Path $work 'tq2.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=128x96:rate=5' -frames:v 3 -c:v mjpeg -q:v 2 -pix_fmt yuvj422p $sq2 2>$null
Compare-Case 'ffmpeg-q2-422-128x96' $sq2 'yuvj422p' 128 96 3 422
$sq31 = Join-Path $work 'tq31.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=128x96:rate=5' -frames:v 3 -c:v mjpeg -q:v 31 $sq31 2>$null
Compare-Case 'ffmpeg-q31-420-128x96' $sq31 'yuvj420p' 128 96 3 420

# Odd sizes: the components are their share of the frame, rounded up
# (T.81 A.1.1), and the blocks beyond them are padding.
$sodd = Join-Path $work 'todd.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=33x17:rate=5' -frames:v 3 -c:v mjpeg -pix_fmt yuvj422p $sodd 2>$null
Compare-Case 'ffmpeg-odd-33x17-422' $sodd 'yuvj422p' 33 17 3 422
$sodd420 = Join-Path $work 'todd420.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=101x67:rate=5' -frames:v 3 -c:v mjpeg $sodd420 2>$null
Compare-Case 'ffmpeg-odd-101x67-420' $sodd420 'yuvj420p' 101 67 3 420
$sodd444 = Join-Path $work 'todd444.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=101x67:rate=5' -frames:v 3 -c:v mjpeg -pix_fmt yuvj444p $sodd444 2>$null
Compare-Case 'ffmpeg-odd-101x67-444' $sodd444 'yuvj444p' 101 67 3 444

# A larger stream, as cameras write them: also the input of the container
# and thread cases.
$big = Join-Path $work 'big.mjpeg'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=1280x720:rate=25' -frames:v 30 -c:v mjpeg -q:v 3 $big 2>$null
Compare-Case 'ffmpeg-720p-30' $big 'yuvj420p' 1280 720 30 420

# --- the same stream in containers --------------------------------------

# FFmpeg's rawvideo reference of the big stream, once.
$bigRef = Join-Path $work 'big.ref.yuv'
& $ff -hide_banner -loglevel error -y -i $big -f rawvideo -pix_fmt yuvj420p $bigRef 2>$null

foreach ($ext in @('avi', 'mkv', 'mp4', 'mov')) {
    $box = Join-Path $work ('big.' + $ext)
    & $ff -hide_banner -loglevel error -y -f mjpeg -framerate 25 -i $big -c:v copy -frames:v 30 $box 2>$null
    if (-not (Test-Path $box)) { $skip++; Write-Output ('SKIP container-{0} (ffmpeg wrote none)' -f $ext); continue }
    $name = 'container-' + $ext
    Compare-Case $name $box 'yuvj420p' 1280 720 30 420
    # And to the byte what the raw stream gave: the container is only a
    # way to carry the frames.
    if (Same-Bytes (Join-Path $work 'ffmpeg-720p-30.oc.yuv') (Join-Path $work ($name + '.oc.yuv'))) {
        $pass++; Write-Output ('PASS {0}-is-the-stream' -f $name)
    } else {
        $fail++; Write-Output ('FAIL {0}-is-the-stream :: differs from the raw stream''s output' -f $name)
    }
}

# --- threads: the same frames, in the same order ------------------------

$t1 = Join-Path $work 'threads1.yuv'
$t4 = Join-Path $work 'threads4.yuv'
& $dec $big $t1 --threads 1 2>&1 | Out-Null
& $dec $big $t4 --threads 4 2>&1 | Out-Null
if ((Same-Bytes $t1 $t4) -and (Same-Bytes $t1 (Join-Path $work 'ffmpeg-720p-30.oc.yuv'))) {
    $pass++; Write-Output 'PASS threads-1-and-4-agree'
} else {
    $fail++; Write-Output 'FAIL threads-1-and-4-agree :: outputs differ'
}
# --frames stops where asked.
$two = Join-Path $work 'twoframes.yuv'
& $dec $big $two --frames 2 2>&1 | Out-Null
if ((Test-Path $two) -and ((Get-Item $two).Length -eq 2 * (Get-Item $bigRef).Length / 30)) {
    $pass++; Write-Output 'PASS frames-2'
} else {
    $fail++; Write-Output 'FAIL frames-2 :: wrong output size'
}

# --- the transform is the written sum of the specification ---------------

# Every frame the generator writes (and FFmpeg's streams, above) agree with
# the sum of T.81 A.3.3 wherever double precision can tell.
& $gen (Join-Path $work 'generated') 2>&1 | Out-Null
$frames = @(Get-ChildItem (Join-Path $work 'generated') -Filter *.jpg | ForEach-Object { $_.FullName })
$out = & $exact @frames $stream $s422 $s444 $sk $sq2 $sq31 $sodd $sodd420 $sodd444 $big 2>&1 | Out-String
if ($LASTEXITCODE -eq 0 -and $out -notmatch '[1-9]\d* samples differ') {
    $pass++; Write-Output ('PASS written-sum ({0})' -f (First ($out -split "`n" | Where-Object { $_ -match ' frames: ' })))
} else {
    $fail++; Write-Output ('FAIL written-sum :: {0}' -f (First ($out -split "`n" | Where-Object { $_ -match 'differ|cannot' } | Select-Object -First 1)))
}

# --- refused by name ------------------------------------------------------

foreach ($refused in @(
    @('differential', 'hierarchical JPEG'),
    @('jpegls', 'JPEG-LS')
)) {
    Expect-Refused ('refuse-' + $refused[0]) (Join-Path $fixtures ('rejected\' + $refused[0] + '.jpg')) $refused[1]
}

# --- the other processes ---------------------------------------------------

# jpegtran wrote the same coefficients in another way: the same samples.
$samples = Join-Path $fixtures 'processes'
& $dec (Join-Path $samples 'baseline.jpg') (Join-Path $work 'baseline.yuv') 2>&1 | Out-Null
foreach ($process in @('progressive', 'progressive_restart', 'arithmetic', 'arithmetic_restart',
        'arithmetic_progressive', 'arithmetic_progressive_restart')) {
    $yuv = Join-Path $work ($process + '.yuv')
    & $dec (Join-Path $samples ($process + '.jpg')) $yuv 2>&1 | Out-Null
    if (Same-Bytes $yuv (Join-Path $work 'baseline.yuv')) { $pass++; Write-Output ('PASS process-{0}' -f $process) }
    else { $fail++; Write-Output ('FAIL process-{0} :: not the samples of the baseline frame' -f $process) }
}

# --- what files in the wild do --------------------------------------------

# Typical Huffman tables left out, as AVI files do; an image in an Exif
# segment, which is no frame of its own.
Compare-Case 'no-huffman-tables' (Join-Path $fixtures 'data\no_tables.jpg') 'yuvj422p' 40 24 1 422
Compare-Case 'exif-thumbnail' (Join-Path $fixtures 'data\thumbnail.jpg') 'yuvj420p' 40 24 1 420

# A frame that is cut off: written as far as it goes, and exit code 3.
$whole = [IO.File]::ReadAllBytes($sq2)
$cut = Join-Path $work 'cut.mjpeg'
[IO.File]::WriteAllBytes($cut, $whole[0..($whole.Length - 2000)])
$out = & $dec $cut (Join-Path $work 'cut.yuv') 2>&1 | Out-String
if ($LASTEXITCODE -eq 3 -and $out -match 'is damaged: truncated' -and
    (Get-Item (Join-Path $work 'cut.yuv')).Length -eq (Get-Item (Join-Path $work 'ffmpeg-q2-422-128x96.oc.yuv')).Length) {
    $pass++; Write-Output 'PASS cut-off-frame'
} else {
    $fail++; Write-Output ('FAIL cut-off-frame :: exit {0}, output: {1}' -f $LASTEXITCODE, (First $out))
}

# --- libjpeg-turbo codes what FFmpeg's encoder cannot --------------------

if ($py) {
    $cases = @(
        @('libjpeg-gray-33x17', 'gray', 33, 17, 'gray', 3, $false, ''),
        @('libjpeg-420-33x17', '420', 33, 17, '420', 4, $false, ''),
        @('libjpeg-422-61x40', '422', 61, 40, '422', 6, $false, ''),
        @('libjpeg-444-61x40', '444', 61, 40, '444', 5, $false, '')
    )
    $pixfmts = @{ 'gray' = 'gray'; '420' = 'yuvj420p'; '422' = 'yuvj422p'; '444' = 'yuvj444p' }
    foreach ($case in $cases) {
        $jpg = Join-Path $work ($case[0] + '.jpg')
        & $py $pilHelper encode $jpg $case[2] $case[3] $case[1] $case[5] 2>&1 | Out-Null
        if (-not (Test-Path $jpg)) { $fail++; Write-Output ('FAIL {0} :: libjpeg-turbo wrote nothing' -f $case[0]); continue }
        Compare-Case $case[0] $jpg $pixfmts[$case[1]] $case[2] $case[3] 1 $case[4]
        Compare-Libjpeg $case[0] $jpg $case[2] $case[3] $case[4]
    }
    # Progressive, coded by libjpeg-turbo.
    $progressive = Join-Path $work 'libjpeg-progressive.jpg'
    & $py $pilHelper encode $progressive 61 40 444 5 --progressive 2>&1 | Out-Null
    if (Test-Path $progressive) {
        Compare-Case 'libjpeg-progressive' $progressive 'yuvj444p' 61 40 1 444
    }
} else {
    $skip++; Write-Output 'SKIP libjpeg-turbo cases (python with Pillow not found)'
}

# --- ocprobe lists a stream -----------------------------------------------

$out = & $probe $stream 2>&1 | Out-String
if ($LASTEXITCODE -eq 0 -and $out -match 'JPEG STREAM' -and $out -match 'frames\s+5' -and $out -match 'components\s+3, sampling 2x2 1x1 1x1') {
    $pass++; Write-Output 'PASS ocprobe-stream'
} else {
    $fail++; Write-Output ('FAIL ocprobe-stream :: exit {0}, output: {1}' -f $LASTEXITCODE, (First $out))
}
$out = & $probe (Join-Path $work 'big.avi') 2>&1 | Out-String
if ($LASTEXITCODE -eq 0 -and $out -match 'RIFF AVI' -and $out -match 'mjpeg \(MJPG\)') {
    $pass++; Write-Output 'PASS ocprobe-avi'
} else {
    $fail++; Write-Output ('FAIL ocprobe-avi :: exit {0}, output: {1}' -f $LASTEXITCODE, (First $out))
}

Write-Output ("mjpeg: {0} passed, {1} failed, {2} skipped" -f $pass, $fail, $skip)
if ($fail -gt 0) { exit 1 }
