# tests/audio.ps1 - AAC/WAV regression against FFmpeg (and VLC when present).
#
# Generates AAC-LC streams with FFmpeg, decodes them with our own ocaudio, and
# compares the raw f32 output with FFmpeg's decode. FFmpeg/VLC are used only as
# oracles; ocaudio is pure Rust. Skips gracefully when FFmpeg is not installed.
#
# A real-world AAC file (ct_faac-adts.aac from samples.ffmpeg.org) is used when
# present under .scratch/corpus; it has an encoder-delay priming frame, so the
# comparison searches a small set of lags.

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
if (-not (Test-Path $ff)) {
    # Worktrees do not carry the repo-local tools directory; fall back to
    # the main checkout's copy so the suite also runs there.
    $fallback = [System.IO.Path]::GetFullPath((Join-Path $root '..\..\.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'))
    if (Test-Path $fallback) { $ff = $fallback }
}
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

# Compare two little-endian f32 streams, searching a few lags for encoder
# priming. The first and last 1024 samples are skipped and the correlation is
# computed on a bounded subset so the script stays fast in pure PowerShell.
function Get-F32Diff {
    param([string]$RefPath, [string]$OurPath)
    $a = [System.IO.File]::ReadAllBytes($RefPath)
    $b = [System.IO.File]::ReadAllBytes($OurPath)
    $n = [Math]::Min($a.Length, $b.Length) / 4
    if ($n -le 4096) { return [pscustomobject]@{ corr = 0.0; maxerr = 1.0; n = $n; lag = 0 } }
    $best = $null
    foreach ($lag in @(0, 1024, -1024, 2048, -2048)) {
        $lo = [Math]::Max(1024, -$lag)
        $hi = [Math]::Min($n - 1024, $n - $lag)
        $step = [Math]::Max(1, [int](($hi - $lo) / 20000))
        $sa = 0.0; $sb = 0.0; $sab = 0.0; $mx = 0.0
        for ($i = $lo; $i -lt $hi; $i += $step) {
            $x = [BitConverter]::ToSingle($a, $i * 4)
            $y = [BitConverter]::ToSingle($b, ($i + $lag) * 4)
            $sa += $x * $x
            $sb += $y * $y
            $sab += $x * $y
            $d = [Math]::Abs($x - $y)
            if ($d -gt $mx) { $mx = $d }
        }
        $corr = if ($sa -gt 0.0 -and $sb -gt 0.0) { $sab / [Math]::Sqrt($sa * $sb) } else { 0.0 }
        if ($best -eq $null -or $corr -gt $best.corr) {
            $best = [pscustomobject]@{ corr = $corr; maxerr = $mx; n = $n; lag = $lag }
        }
    }
    return $best
}

function Invoke-Case {
    param([string]$Name, [string]$Aac, [string]$Ref, [string]$Our)
    & $ff -hide_banner -loglevel error -i $Aac -f f32le -acodec pcm_f32le $Ref -y 2>$null
    & $ocaudio $Aac $Our --raw 2>$null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Our)) {
        Write-Host ("FAIL {0}: ocaudio failed" -f $Name)
        return $false
    }
    $d = Get-F32Diff $Ref $Our
    $ok = ($d.corr -gt 0.999999) -and ($d.maxerr -lt 1e-4)
    $status = if ($ok) { 'ok  ' } else { 'FAIL' }
    Write-Host ("{0} {1,-16} n={2,-8} lag={3,-6} corr={4:F9} maxerr={5:E3}" -f $status, $Name, $d.n, $d.lag, $d.corr, $d.maxerr)
    return $ok
}

$failed = 0

# Synthetic fixtures.
$cases = @(
    @{ n = 'mono_44100';   src = 'sine=frequency=440:sample_rate=44100:duration=1';                              ac = 1; br = '96k' },
    @{ n = 'stereo_48000'; src = 'anoisesrc=color=pink:sample_rate=48000:duration=1:amplitude=0.4';              ac = 2; br = '128k' },
    @{ n = 'sweep_22050';  src = 'aevalsrc=sin(2*PI*(100+900*t)*t):s=22050:d=1';                                 ac = 1; br = '32k' },
    @{ n = 'surround51';   src = 'aevalsrc=0.2*sin(2*PI*440*t)|0.2*sin(2*PI*550*t)|0.2*sin(2*PI*660*t)|0.2*sin(2*PI*330*t)|0.2*sin(2*PI*220*t)|0.2*sin(2*PI*110*t):s=44100:d=1'; ac = 6; br = '192k'; layout = '5.1' }
)
foreach ($c in $cases) {
    $aac = Join-Path $work ($c.n + '.aac')
    $fargs = @('-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', $c.src)
    if ($c.layout) { $fargs += @('-channel_layout', $c.layout) }
    $fargs += @('-ac', $c.ac, '-c:a', 'aac', '-b:a', $c.br, '-f', 'adts', $aac, '-y')
    & $ff @fargs 2>$null
    if (-not (Test-Path $aac)) {
        Write-Host ("FAIL {0}: FFmpeg did not produce a fixture" -f $c.n)
        $failed++
        continue
    }
    if (-not (Invoke-Case $c.n $aac (Join-Path $work ($c.n + '_ref.f32')) (Join-Path $work ($c.n + '_our.f32')))) { $failed++ }
}

# Real-world file with encoder priming (downloaded to .scratch/corpus).
$real = Join-Path $root '.scratch\corpus\ct_faac-adts.aac'
if (Test-Path $real) {
    if (-not (Invoke-Case 'ct_faac-adts' $real (Join-Path $work 'ct_faac_ref.f32') (Join-Path $work 'ct_faac_our.f32'))) { $failed++ }
} else {
    Write-Host 'skip ct_faac-adts: .scratch/corpus/ct_faac-adts.aac not present'
}

# Optional second oracle: VLC (wraps libavcodec, so it should agree with FFmpeg).
$vlc = Join-Path $root '.scratch\oracles\vlc\vlc-3.0.21\vlc.exe'
if (Test-Path $real) {
    if (Test-Path $vlc) {
        $wav = Join-Path $work 'ct_faac_vlc.wav'
        Remove-Item $wav -ErrorAction SilentlyContinue
        $dir = Split-Path $vlc
        $env:VLC_PLUGIN_PATH = (Join-Path $dir 'plugins')
        $sout = '#transcode{acodec=s16l,channels=2,samplerate=44100}:std{access=file,mux=wav,dst=ct_faac_vlc.wav}'
        $p = Start-Process -FilePath $vlc -ArgumentList @('-I', 'dummy', '--no-one-instance', '--sout', $sout, $real, 'vlc://quit') -WorkingDirectory $work -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $work 'vlc_out.txt') -RedirectStandardError (Join-Path $work 'vlc_err.txt')
        if (-not $p.WaitForExit(60000)) { $p.Kill() }
        if (Test-Path $wav) {
            & $ocaudio $wav (Join-Path $work 'ct_faac_vlc.f32') --raw 2>$null
            $d = Get-F32Diff (Join-Path $work 'ct_faac_ref.f32') (Join-Path $work 'ct_faac_vlc.f32')
            $ok = $d.corr -gt 0.999999
            if (-not $ok) { $failed++ }
            Write-Host ("{0} {1,-16} lag={2,-6} corr={3:F9}" -f (@('ok  ', 'FAIL')[[int](-not $ok)]), 'vlc_vs_ffmpeg', $d.lag, $d.corr)
        } else {
            Write-Host 'skip vlc: VLC did not produce a WAV'
        }
    } else {
        Write-Host 'skip vlc: .scratch/oracles/vlc not present'
    }
}

if ($failed -gt 0) {
    Write-Host ("AUDIO REGRESSION FAILED: {0} case(s)" -f $failed)
    exit 1
}
Write-Host 'AUDIO REGRESSION PASSED'
exit 0