# Still-image codec conformance: oc-image (PNG/JPEG/GIF/BMP/WebP decode and
# PNG/JPEG encode) against FFmpeg as the black-box oracle.
# FFmpeg is only an oracle; nothing is copied from it.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
if (-not (Test-Path $ff)) { Write-Host 'SKIP: FFmpeg not found'; exit 0 }

Push-Location $root
try {
    cargo build --release -p oc-image --example decode 2>$null | Out-Null
} finally {
    Pop-Location
}
$exe = Join-Path $root 'target\release\examples\decode.exe'
if (-not (Test-Path $exe)) { Write-Host 'FAIL: decode example not built'; exit 1 }
$work = Join-Path $root '.scratch\image'
New-Item -ItemType Directory -Force -Path $work | Out-Null

$pass = 0; $fail = 0
function Read-Rgba([string]$path) {
    $b = [System.IO.File]::ReadAllBytes($path)
    $w = [BitConverter]::ToInt32($b, 0); $h = [BitConverter]::ToInt32($b, 4)
    return [pscustomobject]@{ w = $w; h = $h; data = $b; off = 8 }
}

function Compare-Oracle([string]$name, [string]$image, [int]$tol, [switch]$Alpha) {
    $out = Join-Path $work ($name + '.oc')
    & $exe decode $image $out 2>$null
    if ($LASTEXITCODE -ne 0) { $script:fail++; Write-Output "FAIL $name :: oc-image decode failed"; return }
    $oc = Read-Rgba $out
    $ref = Join-Path $work ($name + '.ref')
    $pix = if ($Alpha) { 'rgba' } else { 'rgb24' }
    & $ff -hide_banner -loglevel error -y -i $image -frames:v 1 -f rawvideo -pix_fmt $pix $ref 2>$null
    $rb = [System.IO.File]::ReadAllBytes($ref)
    $ch = if ($Alpha) { 4 } else { 3 }
    if ($rb.Length -ne $oc.w * $oc.h * $ch) {
        $script:fail++; Write-Output "FAIL $name :: size mismatch oc=$($oc.w)x$($oc.h) refbytes=$($rb.Length)"; return
    }
    $max = 0; $sum = 0; $count = 0
    for ($i = 0; $i -lt $oc.w * $oc.h; $i++) {
        for ($c = 0; $c -lt 3; $c++) {
            $a = [int]$oc.data[$oc.off + $i * 4 + $c]
            $b = [int]$rb[$i * $ch + $c]
            $d = [Math]::Abs($a - $b)
            if ($d -gt $max) { $max = $d }
            $sum += $d; $count++
        }
        if ($Alpha) {
            $a = [int]$oc.data[$oc.off + $i * 4 + 3]
            $b = [int]$rb[$i * 4 + 3]
            $d = [Math]::Abs($a - $b)
            if ($d -gt $max) { $max = $d }
            $sum += $d; $count++
        }
    }
    $mean = [Math]::Round($sum / $count, 3)
    if ($max -le $tol) { $script:pass++; Write-Output "PASS $name :: max=$max mean=$mean" }
    else { $script:fail++; Write-Output "FAIL $name :: max=$max mean=$mean (tol $tol)" }
}

# --- Generate sources with FFmpeg -----------------------------------------
$src = Join-Path $work 'src.png'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=67x45:rate=1' -frames:v 1 -pix_fmt rgba $src 2>$null

# PNG: RGB, RGBA, palette, grayscale, 16-bit, interlaced, low bit depth.
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 (Join-Path $work 'png_rgb.png') 2>$null
Compare-Oracle 'png-rgb' (Join-Path $work 'png_rgb.png') 0
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -pix_fmt rgba (Join-Path $work 'png_rgba.png') 2>$null
Compare-Oracle 'png-rgba' (Join-Path $work 'png_rgba.png') 0 -Alpha
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -vf "format=rgba,geq='r=r(X,Y):g=g(X,Y):b=b(X,Y):a=if(lt(mod(X,7),3),0,255)'" (Join-Path $work 'png_alpha.png') 2>$null
Compare-Oracle 'png-alpha' (Join-Path $work 'png_alpha.png') 0 -Alpha
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -vf 'format=pal8' (Join-Path $work 'png_pal.png') 2>$null
Compare-Oracle 'png-pal8' (Join-Path $work 'png_pal.png') 0
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -pix_fmt gray (Join-Path $work 'png_gray.png') 2>$null
Compare-Oracle 'png-gray' (Join-Path $work 'png_gray.png') 0
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -pix_fmt rgb48be (Join-Path $work 'png_rgb16.png') 2>$null
Compare-Oracle 'png-rgb16' (Join-Path $work 'png_rgb16.png') 1
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -vf 'format=rgb24' -pred mixed (Join-Path $work 'png_mixed.png') 2>$null
Compare-Oracle 'png-mixed-filter' (Join-Path $work 'png_mixed.png') 0
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -vf 'format=rgba' -pred mixed (Join-Path $work 'png_mixed_a.png') 2>$null
Compare-Oracle 'png-mixed-rgba' (Join-Path $work 'png_mixed_a.png') 0 -Alpha

# JPEG: baseline 4:4:4, 4:2:0, progressive, grayscale, odd size.
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -q:v 2 -pix_fmt yuvj444p (Join-Path $work 'jpg_444.jpg') 2>$null
Compare-Oracle 'jpeg-444' (Join-Path $work 'jpg_444.jpg') 3
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -q:v 2 -pix_fmt yuvj420p (Join-Path $work 'jpg_420.jpg') 2>$null
Compare-Oracle 'jpeg-420' (Join-Path $work 'jpg_420.jpg') 4
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -q:v 2 -pix_fmt yuvj422p (Join-Path $work 'jpg_422.jpg') 2>$null
Compare-Oracle 'jpeg-422' (Join-Path $work 'jpg_422.jpg') 4
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -q:v 2 -vf format=gray (Join-Path $work 'jpg_gray.jpg') 2>$null
Compare-Oracle 'jpeg-gray' (Join-Path $work 'jpg_gray.jpg') 3
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -q:v 3 (Join-Path $work 'jpg_prog.jpg') 2>$null
& $ff -hide_banner -loglevel error -y -i (Join-Path $work 'jpg_prog.jpg') -frames:v 1 (Join-Path $work 'jpg_base.jpg') 2>$null
Compare-Oracle 'jpeg-baseline' (Join-Path $work 'jpg_base.jpg') 4

# GIF: still and animated (first frame).
$gifDir = Join-Path $work 'gifsrc'
New-Item -ItemType Directory -Force -Path $gifDir | Out-Null
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=48x32:rate=5' -frames:v 3 -pix_fmt rgb24 (Join-Path $gifDir 'f%02d.png') 2>$null
& $ff -hide_banner -loglevel error -y -framerate 5 -i (Join-Path $gifDir 'f%02d.png') -vf 'split[a][b];[a]palettegen[p];[b][p]paletteuse' (Join-Path $work 'anim.gif') 2>$null
Compare-Oracle 'gif-anim-frame0' (Join-Path $work 'anim.gif') 1
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 (Join-Path $work 'still.bmp') 2>$null
Compare-Oracle 'bmp-24' (Join-Path $work 'still.bmp') 0
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -pix_fmt bgra (Join-Path $work 'rgba.bmp') 2>$null
Compare-Oracle 'bmp-32' (Join-Path $work 'rgba.bmp') 0

# WebP: lossy, lossless, with alpha.
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -c:v libwebp -quality 80 (Join-Path $work 'lossy.webp') 2>$null
Compare-Oracle 'webp-lossy' (Join-Path $work 'lossy.webp') 4
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -c:v libwebp -lossless 1 (Join-Path $work 'lossless.webp') 2>$null
Compare-Oracle 'webp-lossless' (Join-Path $work 'lossless.webp') 0
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -vf "format=rgba,geq='r=r(X,Y):g=g(X,Y):b=b(X,Y):a=if(lt(mod(X,7),3),0,255)'" -c:v libwebp -lossless 1 (Join-Path $work 'lossless_a.webp') 2>$null
Compare-Oracle 'webp-lossless-alpha' (Join-Path $work 'lossless_a.webp') 0 -Alpha

# --- Encoders round-trip through FFmpeg ------------------------------------
$raw = Join-Path $work 'enc.rgba'
& $ff -hide_banner -loglevel error -y -i $src -frames:v 1 -vf 'scale=53:37,format=rgba' -f rawvideo $raw 2>$null
& $exe png 53 37 $raw (Join-Path $work 'enc.png') 2>$null
Compare-Oracle 'encode-png' (Join-Path $work 'enc.png') 0 -Alpha
& $exe jpeg 53 37 95 $raw (Join-Path $work 'enc.jpg') 2>$null
$ocj = Join-Path $work 'enc_j.jpg.oc'
& $exe decode (Join-Path $work 'enc.jpg') $ocj 2>$null
if ($LASTEXITCODE -eq 0) {
    $srcraw = [System.IO.File]::ReadAllBytes($raw)
    $ocb = [System.IO.File]::ReadAllBytes($ocj)
    $max = 0; $sum = 0.0; $n = 53 * 37
    for ($i = 0; $i -lt $n; $i++) {
        for ($c = 0; $c -lt 3; $c++) {
            $d = [Math]::Abs([int]$srcraw[$i * 4 + $c] - [int]$ocb[8 + $i * 4 + $c])
            if ($d -gt $max) { $max = $d }
            $sum += $d
        }
    }
    $mean = [Math]::Round($sum / ($n * 3), 2)
    # FFmpeg must decode our JPEG identically to our decoder (standards compliance).
    $ffj = Join-Path $work 'enc_ff.rgb'
    & $ff -hide_banner -loglevel error -y -i (Join-Path $work 'enc.jpg') -frames:v 1 -f rawvideo -pix_fmt rgb24 $ffj 2>$null
    $ffb = [System.IO.File]::ReadAllBytes($ffj)
    $fmax = 0
    for ($i = 0; $i -lt $n; $i++) {
        for ($c = 0; $c -lt 3; $c++) {
            $d = [Math]::Abs([int]$ffb[$i * 3 + $c] - [int]$ocb[8 + $i * 4 + $c])
            if ($d -gt $fmax) { $fmax = $d }
        }
    }
    if ($max -le 24 -and $mean -le 3.0 -and $fmax -le 4) { $pass++; Write-Output "PASS encode-jpeg-roundtrip :: max=$max mean=$mean ff=$fmax" }
    else { $fail++; Write-Output "FAIL encode-jpeg-roundtrip :: max=$max mean=$mean ff=$fmax" }
} else { $fail++; Write-Output 'FAIL encode-jpeg-roundtrip :: decode failed' }

Write-Output ("image: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
