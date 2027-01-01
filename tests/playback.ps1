# tests/playback.ps1 - end-to-end host playback core (oc-player) against FFmpeg.
#
# Generates MP4/MKV/WAV fixtures with FFmpeg (libx264, libvpx-vp9, libaom-av1,
# aac, libmp3lame, pcm), runs ocplayback on each, and compares decoded video
# frames (planar YUV, byte-exact) and audio (f32 PCM, tolerance 1e-4) plus
# presentation timestamps against FFmpeg/ffprobe.  FFmpeg is only an oracle.
#
# Skips gracefully when FFmpeg is not installed.

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$fp = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffprobe.exe'
if (-not (Test-Path $ff) -or -not (Test-Path $fp)) {
    Write-Host "SKIP: FFmpeg not found under .tools\ff"
    exit 0
}

Push-Location $root
try {
    cargo build --release -p oc-cli --bin ocplayback 2>$null | Out-Null
} finally {
    Pop-Location
}
$exe = Join-Path $root 'target\release\ocplayback.exe'
if (-not (Test-Path $exe)) {
    Write-Host 'FAIL: ocplayback was not built'
    exit 1
}

$work = Join-Path $root '.scratch\playback'
New-Item -ItemType Directory -Force -Path $work | Out-Null

function Run($exePath, [string[]]$arguments) {
    $out = & $exePath @arguments 2>$null
    return [pscustomobject]@{ code = $LASTEXITCODE; out = ($out -join "`n") }
}

function Same-Bytes([string]$a, [string]$b) {
    if (-not (Test-Path $a) -or -not (Test-Path $b)) { return $false }
    $fa = [System.IO.File]::ReadAllBytes($a)
    $fb = [System.IO.File]::ReadAllBytes($b)
    if ($fa.Length -ne $fb.Length) { return $false }
    for ($i = 0; $i -lt $fa.Length; $i++) {
        if ($fa[$i] -ne $fb[$i]) { return $false }
    }
    return $true
}

function Max-F32Diff([string]$a, [string]$b) {
    if (-not (Test-Path $a) -or -not (Test-Path $b)) { return [double]::MaxValue }
    $ba = [System.IO.File]::ReadAllBytes($a)
    $bb = [System.IO.File]::ReadAllBytes($b)
    if ($ba.Length -ne $bb.Length) { return [double]::MaxValue }
    $n = [int]($ba.Length / 4)
    $max = 0.0
    for ($i = 0; $i -lt $n; $i++) {
        $x = [BitConverter]::ToSingle($ba, $i * 4)
        $y = [BitConverter]::ToSingle($bb, $i * 4)
        $d = [Math]::Abs([double]$x - [double]$y)
        if ($d -gt $max) { $max = $d }
    }
    return $max
}

function Ff-Video([string]$path, [string]$out) {
    & $ff -hide_banner -loglevel error -y -i $path -map '0:v:0' -fps_mode passthrough -f rawvideo -pix_fmt yuv420p $out 2>$null
}

function Ff-Audio([string]$path, [string]$out) {
    & $ff -hide_banner -loglevel error -y -i $path -map '0:a:0' -f f32le -acodec pcm_f32le $out 2>$null
}

function Ff-Times([string]$path, [string]$stream) {
    $r = & $fp -v error -select_streams $stream -show_entries 'frame=best_effort_timestamp_time' -of 'csv=p=0' $path 2>$null
    $times = @()
    foreach ($line in $r) {
        $t = ($line -split ',')[0].Trim()
        if ($t -ne '' -and $t -ne 'N/A') { $times += [long][Math]::Round([double]$t * 1e9) }
    }
    return $times
}

function Our-Times([string]$path, [string]$kind) {
    $args = @($path, '--timing', '--frames', '100000', '--audio-frames', '100000000')
    if ($kind -eq 'v') { $args += @('--video', (Join-Path $work 'times.yuv')) }
    else { $args += @('--audio', (Join-Path $work 'times.f32')) }
    $r = Run $exe $args
    $times = @()
    foreach ($line in ($r.out -split "`n")) {
        $p = $line.Trim() -split '\s+'
        if ($p.Count -ge 2 -and $p[0] -eq $kind) { $times += [long]$p[1] }
    }
    return $times
}

function Check-Video([string]$name, [string]$path) {
    $oc = Join-Path $work ($name + '.oc.yuv')
    $ref = Join-Path $work ($name + '.ff.yuv')
    $r = Run $exe @($path, '--video', $oc)
    if ($r.code -ne 0) { Write-Host "FAIL $name video: $($r.out)"; return $false }
    Ff-Video $path $ref
    if (-not (Same-Bytes $oc $ref)) {
        Write-Host ("FAIL {0} video: bytes differ (oc={1} ff={2})" -f $name, (Get-Item $oc).Length, (Get-Item $ref).Length)
        return $false
    }
    $ot = Our-Times $path 'v'
    $ft = Ff-Times $path 'v:0'
    if ($ot.Count -ne $ft.Count) {
        Write-Host ("FAIL {0} video timing: count oc={1} ff={2}" -f $name, $ot.Count, $ft.Count)
        return $false
    }
    for ($i = 0; $i -lt $ot.Count; $i++) {
        if ([Math]::Abs($ot[$i] - $ft[$i]) -gt 1000) {
            Write-Host ("FAIL {0} video timing at {1}: oc={2} ff={3}" -f $name, $i, $ot[$i], $ft[$i])
            return $false
        }
    }
    Write-Host "ok   $name video ($($ot.Count) frames)"
    return $true
}

function Check-Audio([string]$name, [string]$path) {
    $oc = Join-Path $work ($name + '.oc.f32')
    $ref = Join-Path $work ($name + '.ff.f32')
    $r = Run $exe @($path, '--audio', $oc)
    if ($r.code -ne 0) { Write-Host "FAIL $name audio: $($r.out)"; return $false }
    Ff-Audio $path $ref
    if (-not (Test-Path $ref)) { Write-Host "FAIL $name audio: FFmpeg produced no reference"; return $false }
    $lenA = (Get-Item $oc).Length
    $lenB = (Get-Item $ref).Length
    if ($lenA -ne $lenB) {
        Write-Host ("FAIL {0} audio: length oc={1} ff={2} frames" -f $name, ($lenA / 4), ($lenB / 4))
        return $false
    }
    $diff = Max-F32Diff $oc $ref
    if ($diff -ge 1e-4) {
        Write-Host ("FAIL {0} audio: max diff {1:e3}" -f $name, $diff)
        return $false
    }
    Write-Host ("ok   {0} audio ({1} frames, max diff {2:e2})" -f $name, ($lenA / 4), $diff)
    return $true
}

$failed = 0
$video_src = Join-Path $work 'src.y4m'
$audio_src = Join-Path $work 'src.wav'
$video_b = Join-Path $work 'srcb.y4m'
$audio_b = Join-Path $work 'srcb.wav'

# Fixtures: 10 video frames (96x64, 10 fps) with a moving gradient, 1 s audio.
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=96x64:rate=10:duration=1' -pix_fmt yuv420p -f yuv4mpegpipe $video_src 2>$null
& $ff -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=96x64:rate=10:duration=1' -pix_fmt yuv420p -f yuv4mpegpipe $video_b 2>$null
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=44100:duration=1' -ac 1 -c:a pcm_s16le $audio_src 2>$null
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=660:sample_rate=44100:duration=1' -ac 1 -c:a pcm_s16le $audio_b 2>$null

function Make([string]$name, [string[]]$arguments) {
    $out = Join-Path $work $name
    & $ff -hide_banner -loglevel error -y @arguments $out 2>$null
    return $out
}

# --- MP4 AVC + AAC, with and without edit lists / faststart / negative ctts.
$avc_aac = Make 'avc_aac.mp4' @('-i', $video_src, '-i', $audio_src, '-c:v', 'libx264', '-profile:v', 'main', '-preset', 'fast', '-bf', '2', '-g', '5', '-x264-params', 'scenecut=0:weightb=0:direct=temporal', '-c:a', 'aac', '-b:a', '96k', '-shortest')
$avc_noelst = Make 'avc_noelst.mp4' @('-i', $video_src, '-c:v', 'libx264', '-profile:v', 'main', '-preset', 'fast', '-bf', '2', '-g', '5', '-x264-params', 'scenecut=0:weightb=0:direct=temporal', '-use_editlist', '0')
$avc_negcts = Make 'avc_negcts.mp4' @('-i', $video_src, '-c:v', 'libx264', '-profile:v', 'main', '-preset', 'fast', '-bf', '2', '-g', '5', '-x264-params', 'scenecut=0:weightb=0:direct=temporal', '-movflags', '+negative_cts_offsets')
$avc_bf0 = Make 'avc_bf0.mp4' @('-i', $video_src, '-c:v', 'libx264', '-profile:v', 'main', '-preset', 'fast', '-bf', '0', '-g', '5', '-x264-params', 'scenecut=0')
$avc_fast = Make 'avc_aac_fast.mp4' @('-i', $video_src, '-i', $audio_src, '-c:v', 'libx264', '-profile:v', 'main', '-preset', 'fast', '-bf', '2', '-g', '5', '-x264-params', 'scenecut=0:weightb=0:direct=temporal', '-c:a', 'aac', '-b:a', '96k', '-shortest', '-movflags', '+faststart')

# --- Audio-only MP4: AAC with/without edit list, negative ctts, MP3.
$aac_only = Make 'aac_only.mp4' @('-i', $audio_src, '-c:a', 'aac', '-b:a', '96k')
$aac_noelst = Make 'aac_noelst2.mp4' @('-i', $audio_src, '-c:a', 'aac', '-b:a', '96k', '-use_editlist', '0')
$aac_negcts = Make 'aac_negcts.mp4' @('-i', $audio_src, '-c:a', 'aac', '-b:a', '96k', '-movflags', '+negative_cts_offsets')
$mp3_mp4 = Make 'mp3_only.mp4' @('-i', $audio_src, '-c:a', 'libmp3lame', '-b:a', '128k')

# --- Matroska/WebM.
$avc_aac_mkv = Make 'avc_aac.mkv' @('-i', $video_src, '-i', $audio_src, '-c:v', 'libx264', '-profile:v', 'main', '-preset', 'fast', '-bf', '2', '-g', '5', '-x264-params', 'scenecut=0:weightb=0:direct=temporal', '-c:a', 'aac', '-b:a', '96k', '-shortest')
$mp3_mkv = Make 'mp3_only.mkv' @('-i', $audio_src, '-c:a', 'libmp3lame', '-b:a', '128k')
$vp9_mp4 = Make 'vp9.mp4' @('-i', $video_src, '-c:v', 'libvpx-vp9', '-b:v', '200k', '-g', '5')
$vp9_mkv = Make 'vp9.mkv' @('-i', $video_src, '-c:v', 'libvpx-vp9', '-b:v', '200k', '-g', '5')
$vp9_webm = Make 'vp9_alt.webm' @('-i', $video_src, '-c:v', 'libvpx-vp9', '-b:v', '200k', '-g', '10', '-auto-alt-ref', '1')
$av1_mp4 = Make 'av1.mp4' @('-i', $video_src, '-c:v', 'libaom-av1', '-cpu-used', '8', '-b:v', '200k', '-g', '5')
$av1_mkv = Make 'av1.mkv' @('-i', $video_src, '-c:v', 'libaom-av1', '-cpu-used', '8', '-b:v', '200k', '-g', '5')
$av1_alt = Make 'av1_alt.mkv' @('-i', $video_src, '-c:v', 'libaom-av1', '-cpu-used', '8', '-b:v', '200k', '-g', '10')

$cases = @(
    @{ n = 'avc_aac';        p = $avc_aac;      v = $true;  a = $true },
    @{ n = 'avc_noelst';     p = $avc_noelst;   v = $true;  a = $false },
    @{ n = 'avc_negcts';     p = $avc_negcts;   v = $true;  a = $false },
    @{ n = 'avc_bf0';        p = $avc_bf0;      v = $true;  a = $false },
    @{ n = 'avc_aac_fast';   p = $avc_fast;     v = $true;  a = $true },
    @{ n = 'aac_only';       p = $aac_only;     v = $false; a = $true },
    @{ n = 'aac_noelst2';    p = $aac_noelst;   v = $false; a = $true },
    @{ n = 'aac_negcts';     p = $aac_negcts;   v = $false; a = $true },
    @{ n = 'mp3_only';       p = $mp3_mp4;      v = $false; a = $true },
    @{ n = 'avc_aac_mkv';    p = $avc_aac_mkv;  v = $true;  a = $true },
    @{ n = 'mp3_only_mkv';   p = $mp3_mkv;      v = $false; a = $true },
    @{ n = 'vp9_mp4';        p = $vp9_mp4;      v = $true;  a = $false },
    @{ n = 'vp9_mkv';        p = $vp9_mkv;      v = $true;  a = $false },
    @{ n = 'vp9_webm';       p = $vp9_webm;     v = $true;  a = $false },
    @{ n = 'av1_mp4';        p = $av1_mp4;      v = $true;  a = $false },
    @{ n = 'av1_mkv';        p = $av1_mkv;      v = $true;  a = $false },
    @{ n = 'av1_alt_mkv';    p = $av1_alt;      v = $true;  a = $false }
)

foreach ($c in $cases) {
    if (-not (Test-Path $c.p)) { Write-Host "FAIL $($c.n): fixture missing"; $failed++; continue }
    if ($c.v) { if (-not (Check-Video $c.n $c.p)) { $failed++ } }
    if ($c.a) { if (-not (Check-Audio $c.n $c.p)) { $failed++ } }
}

# --- WAV: PCM16 exact against FFmpeg.
if (-not (Check-Audio 'pcm_wav' $audio_src)) { $failed++ }

# --- Seek smoke test on AVC+AAC MP4: frame at 500 ms.
$seekOut = Join-Path $work 'seek.yuv'
$r = Run $exe @($avc_aac, '--video', $seekOut, '--seek-ns', '500000000', '--frames', '1')
if ($r.code -ne 0 -or -not (Test-Path $seekOut) -or (Get-Item $seekOut).Length -ne 96 * 64 * 3 / 2) {
    Write-Host "FAIL seek: $($r.out)"
    $failed++
} else {
    Write-Host 'ok   seek (AVC MP4 at 500 ms)'
}

# --- RGBA smoke test: opaque RGBA frames of the right size.
$rgbaOut = Join-Path $work 'rgba.bin'
$r = Run $exe @($vp9_mp4, '--rgba', $rgbaOut, '--frames', '2')
if ($r.code -ne 0 -or -not (Test-Path $rgbaOut) -or (Get-Item $rgbaOut).Length -ne 2 * 96 * 64 * 4) {
    Write-Host "FAIL rgba: $($r.out)"
    $failed++
} else {
    Write-Host 'ok   rgba (VP9 MP4, 2 frames)'
}

if ($failed -eq 0) {
    Write-Host "playback: all checks passed"
    exit 0
} else {
    Write-Host "playback: $failed failure(s)"
    exit 1
}
