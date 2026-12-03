# tests/audio.ps1 - AAC/WAV regression against FFmpeg.
#
# Generates a handful of AAC-LC streams with FFmpeg, decodes each with our own
# ocaudio, and compares the raw f32 output with FFmpeg's decode. FFmpeg is used
# only as an oracle; ocaudio is pure Rust. Skips gracefully when FFmpeg is not
# installed, matching tests/bgen.ps1.

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
if (-not (Test-Path $ff)) {
    Write-Host "SKIP: FFmpeg not found at $ff"
    exit 0
}

Push-Location $root
try {
    cargo build --release -p oc-cli --bin ocaudio | Out-Null
} finally {
    Pop-Location
}
$ocaudio = Join-Path $root 'target\release\ocaudio.exe'
if (-not (Test-Path $ocaudio)) {
    Write-Host 'FAIL: ocaudio was not built'
    exit 1
}

$work = Join-Path $root '.scratch\audio'
New-Item -ItemType Directory -Force -Path $work | Out-Null

# Compare two little-endian f32 streams. The first and last 1024 samples are
# skipped (encoder priming / flush), and the correlation is computed on a
# bounded subset so the script stays fast in pure PowerShell.
function Get-F32Diff {
    param([string]$RefPath, [string]$OurPath)
    $a = [System.IO.File]::ReadAllBytes($RefPath)
    $b = [System.IO.File]::ReadAllBytes($OurPath)
    $n = [Math]::Min($a.Length, $b.Length) / 4
    if ($n -le 2048) { return [pscustomobject]@{ corr = 0.0; maxerr = 1.0; n = $n } }
    $lo = 1024
    $hi = $n - 1024
    $step = [Math]::Max(1, [int](($hi - $lo) / 20000))
    $sa = 0.0; $sb = 0.0; $sab = 0.0; $mx = 0.0
    for ($i = $lo; $i -lt $hi; $i += $step) {
        $x = [BitConverter]::ToSingle($a, $i * 4)
        $y = [BitConverter]::ToSingle($b, $i * 4)
        $sa += $x * $x
        $sb += $y * $y
        $sab += $x * $y
        $d = [Math]::Abs($x - $y)
        if ($d -gt $mx) { $mx = $d }
    }
    $corr = if ($sa -gt 0.0 -and $sb -gt 0.0) { $sab / [Math]::Sqrt($sa * $sb) } else { 0.0 }
    return [pscustomobject]@{ corr = $corr; maxerr = $mx; n = $n }
}

$cases = @(
    @{ n = 'mono_44100';   src = 'sine=frequency=440:sample_rate=44100:duration=1';                              ac = 1; br = '96k' },
    @{ n = 'stereo_48000'; src = 'anoisesrc=color=pink:sample_rate=48000:duration=1:amplitude=0.4';              ac = 2; br = '128k' },
    @{ n = 'sweep_22050';  src = 'aevalsrc=sin(2*PI*(100+900*t)*t):s=22050:d=1';                                 ac = 1; br = '32k' },
    @{ n = 'surround51';   src = 'aevalsrc=0.2*sin(2*PI*440*t)|0.2*sin(2*PI*550*t)|0.2*sin(2*PI*660*t)|0.2*sin(2*PI*330*t)|0.2*sin(2*PI*220*t)|0.2*sin(2*PI*110*t):s=44100:d=1'; ac = 6; br = '192k'; layout = '5.1' }
)

$failed = 0
foreach ($c in $cases) {
    $aac = Join-Path $work ($c.n + '.aac')
    $ref = Join-Path $work ($c.n + '_ref.f32')
    $our = Join-Path $work ($c.n + '_our.f32')

    $fargs = @('-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', $c.src)
    if ($c.layout) { $fargs += @('-channel_layout', $c.layout) }
    $fargs += @('-ac', $c.ac, '-c:a', 'aac', '-b:a', $c.br, '-f', 'adts', $aac, '-y')
    & $ff @fargs 2>$null
    if (-not (Test-Path $aac)) {
        Write-Host ("FAIL {0}: FFmpeg did not produce a fixture" -f $c.n)
        $failed++
        continue
    }
    & $ff -hide_banner -loglevel error -i $aac -f f32le -acodec pcm_f32le $ref -y 2>$null
    & $ocaudio $aac $our --raw 2>$null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $our)) {
        Write-Host ("FAIL {0}: ocaudio failed" -f $c.n)
        $failed++
        continue
    }

    $d = Get-F32Diff $ref $our
    $ok = ($d.corr -gt 0.999999) -and ($d.maxerr -lt 1e-4)
    $status = if ($ok) { 'ok  ' } else { 'FAIL' }
    if (-not $ok) { $failed++ }
    Write-Host ("{0} {1,-14} n={2,-8} corr={3:F9} maxerr={4:E3}" -f $status, $c.n, $d.n, $d.corr, $d.maxerr)
}

if ($failed -gt 0) {
    Write-Host ("AUDIO REGRESSION FAILED: {0} case(s)" -f $failed)
    exit 1
}
Write-Host 'AUDIO REGRESSION PASSED'
exit 0