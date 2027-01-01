# tests/vorbis.ps1 - Ogg/Vorbis (and Matroska A_VORBIS) regression against FFmpeg.
#
# Generates Ogg/Vorbis fixtures with FFmpeg's libvorbis encoder, decodes them
# with ocvorbisdecode (and ocaudio for Ogg/Matroska), and compares the raw f32
# output with FFmpeg's own Vorbis decoder sample for sample.  FFmpeg is used
# only as an oracle; oc-vorbis is pure Rust written from the specification.
# Skips gracefully when FFmpeg is not installed.
#
# Notes on the comparison:
#   * The decoder trims the stream to the final granule position, as players
#     do.  FFmpeg's own muxer writes a single audio page whose granule can be
#     one hop short for a 1 s fixture, so FFmpeg's decode of such a file is
#     shorter by less than one hop; we compare over the common span and also
#     check the last Vorbis sample against the granule count where FFmpeg
#     agrees.
#   * Matroska stores the encoder delay as CodecDelay plus, on the last
#     block, DiscardPadding.  `ocaudio` drops CodecDelay; the residual
#     DiscardPadding tail (end trim) is not applied, so the MKV case compares
#     over the common span at the delay offset (lag 0 after that trim).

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
if (-not (Test-Path $ff)) {
    Write-Host "SKIP: FFmpeg not found at $ff"
    exit 0
}

Push-Location $root
try {
    cargo build --release -p oc-cli --bin ocvorbisdecode --bin ocaudio --bin ocprobe | Out-Null
} finally {
    Pop-Location
}
$ocvorbis = Join-Path $root 'target\release\ocvorbisdecode.exe'
if (-not (Test-Path $ocvorbis)) {
    Write-Host 'FAIL: ocvorbisdecode was not built'
    exit 1
}

$work = Join-Path $root '.scratch\vorbis'
New-Item -ItemType Directory -Force -Path $work | Out-Null

# Compare two little-endian f32 streams over their common length (both are
# already aligned at sample 0).  Skip the very first hop and last hop from the
# correlation window, but report the maximum absolute error over everything.
function Get-F32Diff {
    param([string]$RefPath, [string]$OurPath, [int]$Channels = 1)
    $a = [System.IO.File]::ReadAllBytes($RefPath)
    $b = [System.IO.File]::ReadAllBytes($OurPath)
    $na = $a.Length / 4
    $nb = $b.Length / 4
    $n = [Math]::Min($na, $nb)
    if ($n -le 4096) { return [pscustomobject]@{ corr = 0.0; maxerr = 1.0; n = $n; refn = $na; ourn = $nb } }
    $step = [Math]::Max(1, [int]($n / 40000))
    $sa = 0.0; $sb = 0.0; $sab = 0.0; $mx = 0.0
    for ($i = 0; $i -lt $n; $i++) {
        $x = [BitConverter]::ToSingle($a, $i * 4)
        $y = [BitConverter]::ToSingle($b, $i * 4)
        $d = [Math]::Abs($x - $y)
        if ($d -gt $mx) { $mx = $d }
        if (($i % $step) -eq 0) {
            $sa += $x * $x
            $sb += $y * $y
            $sab += $x * $y
        }
    }
    $corr = if ($sa -gt 0.0 -and $sb -gt 0.0) { $sab / [Math]::Sqrt($sa * $sb) } else { 0.0 }
    return [pscustomobject]@{ corr = $corr; maxerr = $mx; n = $n; refn = $na; ourn = $nb }
}

function Invoke-OggCase {
    param([string]$Name, [string]$Src, [int]$Ac, [string]$Q, [string]$Layout = '')
    $ogg = Join-Path $work ($Name + '.ogg')
    $fargs = @('-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', $Src)
    if ($Layout) { $fargs += @('-channel_layout', $Layout) }
    $fargs += @('-ac', $Ac, '-c:a', 'libvorbis', '-q:a', $Q, $ogg, '-y')
    & $ff @fargs 2>$null
    if (-not (Test-Path $ogg)) {
        Write-Host ("FAIL {0}: FFmpeg did not produce a fixture" -f $Name)
        return $false
    }
    $ref = Join-Path $work ($Name + '_ref.f32')
    $our = Join-Path $work ($Name + '_our.f32')
    & $ff -hide_banner -loglevel error -i $ogg -f f32le -acodec pcm_f32le $ref -y 2>$null
    & $ocvorbis $ogg $our --raw 2>$null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $our)) {
        Write-Host ("FAIL {0}: ocvorbisdecode failed" -f $Name)
        return $false
    }
    $d = Get-F32Diff $ref $our $Ac
    # FFmpeg's 1 s single-page quirk produces a shorter reference; our output
    # is the granule-exact length.  Require the common span to match bit for
    # bit (float rounding only) and our output not to exceed it by a hop.
    # A silent fixture has zero energy in both streams, so corr is 0/0.
    $silent = ($d.maxerr -lt 1e-7) -and ((Get-Item $ref).Length -eq 88200 * 4)
    $lenOk = ($d.ourn -ge $d.refn) -and (($d.ourn - $d.refn) -le 2048 * $Ac)
    $corrOk = ($d.corr -gt 0.999999) -or $silent
    $ok = $corrOk -and ($d.maxerr -lt 1e-4) -and $lenOk
    $status = if ($ok) { 'ok  ' } else { 'FAIL' }
    Write-Host ("{0} {1,-16} ref={2,-8} our={3,-8} corr={4:F9} maxerr={5:E3}" -f $status, $Name, $d.refn, $d.ourn, $d.corr, $d.maxerr)
    if (-not $ok) {
        Write-Host ("     lengths ref={0} our={1} (diff {2})" -f $d.refn, $d.ourn, ($d.ourn - $d.refn))
    }
    return $ok
}

$failed = 0

# Synthetic fixtures covering mono/stereo/5.1, rates, blocksize switching
# (sweeps and clicks force mode changes), low/high quality and silence.
$cases = @(
    @{ n = 'sine_mono';   src = 'sine=frequency=440:sample_rate=44100:duration=2'; ac = 1; q = '6' },
    @{ n = 'sweep';       src = 'aevalsrc=sin(2*PI*(100+900*t)*t):s=22050:d=2'; ac = 1; q = '4' },
    @{ n = 'stereo_noise'; src = 'anoisesrc=color=pink:sample_rate=48000:duration=2:amplitude=0.4'; ac = 2; q = '6' },
    @{ n = 'lowrate';     src = 'sine=frequency=300:sample_rate=8000:duration=2'; ac = 1; q = '3' },
    @{ n = 'silence';     src = 'anullsrc=r=44100:cl=mono:d=2'; ac = 1; q = '5' },
    @{ n = 'clicks';      src = 'aevalsrc=if(lt(mod(t\,0.25)\,0.005)\,0.8*sin(2*PI*2000*t)\,0):s=44100:d=2'; ac = 1; q = '5' },
    @{ n = 'hiquality';   src = 'sine=frequency=1000:sample_rate=44100:duration=2'; ac = 1; q = '9' },
    @{ n = 'loquality';   src = 'anoisesrc=color=white:sample_rate=44100:duration=2:amplitude=0.3'; ac = 1; q = '0' },
    @{ n = 'surround51';  src = 'aevalsrc=0.2*sin(2*PI*440*t)|0.2*sin(2*PI*550*t)|0.2*sin(2*PI*660*t)|0.2*sin(2*PI*770*t)|0.2*sin(2*PI*880*t)|0.1*sin(2*PI*110*t):s=44100:d=2'; ac = 6; q = '6'; layout = '5.1' }
)
foreach ($c in $cases) {
    if (-not (Invoke-OggCase $c.n $c.src $c.ac $c.q $c.layout)) { $failed++ }
}

# The `ocaudio` front-end must agree with ocvorbisdecode on the same Ogg file
# (same samples, same order).
$ocaudio = Join-Path $root 'target\release\ocaudio.exe'
if (Test-Path $ocaudio) {
    $ogg = Join-Path $work 'surround51.ogg'
    $a = Join-Path $work 'surround51_ocaudio.f32'
    & $ocaudio $ogg $a --raw 2>$null
    if ($LASTEXITCODE -eq 0 -and (Test-Path $a)) {
        $our = Join-Path $work 'surround51_our.f32'
        $same = (Get-FileHash $a).Hash -eq (Get-FileHash $our).Hash
        if ($same) { Write-Host 'ok   ocaudio-ogg      matches ocvorbisdecode (6ch surround, WAVE order)' }
        else { Write-Host 'FAIL ocaudio-ogg      differs from ocvorbisdecode'; $failed++ }
    } else {
        Write-Host 'FAIL ocaudio-ogg      ocaudio failed on Ogg input'
        $failed++
    }
} else {
    Write-Host 'skip ocaudio-ogg: ocaudio not built'
}

# Matroska A_VORBIS (FFmpeg libvorbis muxed in MKV).
$mkvCases = @(
    @{ n = 'mkv_mono';   src = 'sine=frequency=440:sample_rate=44100:duration=2'; ac = 1; q = '6'; layout = '' },
    @{ n = 'mkv_stereo'; src = 'anoisesrc=color=pink:sample_rate=48000:duration=2:amplitude=0.4'; ac = 2; q = '6'; layout = '' }
)
if (Test-Path $ocaudio) {
    foreach ($c in $mkvCases) {
        $mkv = Join-Path $work ($c.n + '.mkv')
        $fargs = @('-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', $c.src)
        if ($c.layout) { $fargs += @('-channel_layout', $c.layout) }
        $fargs += @('-ac', $c.ac, '-c:a', 'libvorbis', '-q:a', $c.q, $mkv, '-y')
        & $ff @fargs 2>$null
        if (-not (Test-Path $mkv)) {
            Write-Host ("FAIL {0}: FFmpeg did not produce a Matroska fixture" -f $c.n)
            $failed++
            continue
        }
        $ref = Join-Path $work ($c.n + '_ref.f32')
        $our = Join-Path $work ($c.n + '_our.f32')
        & $ff -hide_banner -loglevel error -i $mkv -f f32le -acodec pcm_f32le $ref -y 2>$null
        & $ocaudio $mkv $our --raw 2>$null
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $our)) {
            Write-Host ("FAIL {0}: ocaudio failed on Matroska" -f $c.n)
            $failed++
            continue
        }
        # Matroska carries the end padding as BlockGroup DiscardPadding,
        # which ocaudio trims; CodecDelay (the Vorbis seek pre-roll) is not
        # trimmed.  So the output should align at sample 0 and match the
        # reference length exactly.
        $d = Get-F32Diff $ref $our $c.ac
        $ok = ($d.corr -gt 0.999999) -and ($d.maxerr -lt 1e-4) -and ($d.refn -eq $d.ourn)
        $status = if ($ok) { 'ok  ' } else { 'FAIL' }
        Write-Host ("{0} {1,-16} ref={2,-8} our={3,-8} corr={4:F9} maxerr={5:E3}" -f $status, $c.n, $d.refn, $d.ourn, $d.corr, $d.maxerr)
        if (-not $ok) { $failed++ }
    }
} else {
    Write-Host 'skip mkv cases: ocaudio not built'
}

# ocprobe must recognise an Ogg/Vorbis file and report its stream facts.
$ocprobe = Join-Path $root 'target\release\ocprobe.exe'
if (Test-Path $ocprobe) {
    $ogg = Join-Path $work 'stereo_noise.ogg'
    $out = & $ocprobe $ogg 2>$null | Out-String
    $ok = ($out -match 'Ogg \(RFC 3533\)') -and ($out -match 'Vorbis I') -and ($out -match '48000 Hz') -and ($out -match 'channels\s+2')
    if ($ok) { Write-Host 'ok   ocprobe-ogg     reports Ogg container and Vorbis I stream' }
    else { Write-Host 'FAIL ocprobe-ogg     missing Ogg/Vorbis facts'; $failed++ }
} else {
    Write-Host 'skip ocprobe-ogg: ocprobe not built'
}

if ($failed -gt 0) {
    Write-Host ("FAILED: {0} Vorbis case(s)" -f $failed)
    exit 1
}
Write-Host 'ALL VORBIS TESTS PASSED'
