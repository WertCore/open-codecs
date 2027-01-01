# DTS and DTS-HD: decodes the public test streams that tests/fetch_corpus.ps1
# puts into .scratch/corpus/dts and compares them with FFmpeg.
#
# Lossy formats are compared as floats; the limits are steps of 24 bits.
# Lossless ones are compared as integers with FFmpeg in bit exact mode, where
# 0 is the gate. FFmpeg leaves out the first frames of some files, so the ends
# are lined up.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
if (-not (Test-Path $ff)) {
  $found = Get-Command ffmpeg -ErrorAction SilentlyContinue
  if (-not $found) { Write-Host "SKIP: FFmpeg not found at $ff or on the path"; exit 0 }
  $ff = $found.Source
}
$corpus = Join-Path (Join-Path (Join-Path $root '.scratch') 'corpus') 'dts'
if (-not (Test-Path $corpus)) { Write-Host 'SKIP: run tests/fetch_corpus.ps1 first'; exit 0 }

Push-Location $root
try { cargo build --release -p oc-cli --bin ocaudio --bin ocprobe | Out-Null } finally { Pop-Location }
$bin = Join-Path (Join-Path $root 'target') 'release'
$exe = if (Test-Path (Join-Path $bin 'ocaudio.exe')) { '.exe' } else { '' }
$ocaudio = Join-Path $bin "ocaudio$exe"
$ocprobe = Join-Path $bin "ocprobe$exe"
if (-not (Test-Path $ocaudio)) { Write-Host 'FAIL: ocaudio was not built'; exit 1 }

$work = Join-Path (Join-Path $root '.scratch') 'dts'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$script:pass = 0; $script:fail = 0
function Check([string]$name, [bool]$ok, [string]$detail) {
  if ($ok) { $script:pass++; Write-Host "ok   $name $detail" }
  else { $script:fail++; Write-Host "FAIL $name $detail" }
}

Add-Type -TypeDefinition @'
using System;
using System.IO;
public static class DtsCompare {
  // Largest difference in steps of 24 bits, or -1 when there is nothing to
  // compare. The ends are lined up; the first `skip` bytes do not count.
  public static double Largest(string a, string b, bool isFloat, int skip) {
    byte[] x = File.ReadAllBytes(a), y = File.ReadAllBytes(b);
    int n = Math.Min(x.Length, y.Length) / 4 * 4 - skip;
    if (n <= 0) return -1;
    double most = 0;
    for (int i = 4; i <= n; i += 4) {
      double d = isFloat
        ? ((double)BitConverter.ToSingle(x, x.Length - i) - BitConverter.ToSingle(y, y.Length - i)) * 8388608.0
        : ((double)BitConverter.ToInt32(x, x.Length - i) - BitConverter.ToInt32(y, y.Length - i)) / 256.0;
      most = Math.Max(most, Math.Abs(d));
    }
    return most;
  }
}
'@

$cases = @(
  @{ f = 'dts.ts';                          says = 'DTS in MPEG-TS, 48000 Hz, 6 channel(s)';            limit = 8 },
  @{ f = 'dts_es.dts';                      says = 'DTS-ES in a raw stream, 48000 Hz, 7 channel(s)';         limit = 8 },
  @{ f = 'core_51_24_48_768_0.dtshd';       says = 'DTS in a raw stream, 48000 Hz, 6 channel(s)';            limit = 8 },
  @{ f = 'core_51_24_48_768_1.dtshd';       says = 'DTS in a raw stream, 48000 Hz, 6 channel(s)';            limit = 8 },
  @{ f = 'x96_51_24_96_1509.dtshd';         says = 'DTS 96/24 in a raw stream, 96000 Hz, 6 channel(s)';      limit = 8 },
  @{ f = 'x96_xch_61_24_96_3840.dtshd';     says = 'DTS-HD HRA in a raw stream, 96000 Hz, 7 channel(s)';     limit = 8 },
  @{ f = 'x96_xxch_71_24_96_3840.dtshd';    says = 'DTS-HD HRA in a raw stream, 96000 Hz, 8 channel(s)';     limit = 8 },
  @{ f = 'xbr_51_24_48_3840.dtshd';         says = 'DTS-HD HRA in a raw stream, 48000 Hz, 6 channel(s)';     limit = 8 },
  @{ f = 'xbr_xch_61_24_48_3840.dtshd';     says = 'DTS-HD HRA in a raw stream, 48000 Hz, 7 channel(s)';     limit = 8 },
  @{ f = 'xbr_xxch_71_24_48_3840.dtshd';    says = 'DTS-HD HRA in a raw stream, 48000 Hz, 8 channel(s)';     limit = 8 },
  @{ f = 'xch_61_24_48_768.dtshd';          says = 'DTS-ES in a raw stream, 48000 Hz, 7 channel(s)';                         limit = 8 },
  @{ f = 'xxch_71_24_48_2046.dtshd';        says = 'DTS-HD HRA in a raw stream, 48000 Hz, 8 channel(s)';     limit = 8 },
  @{ f = 'xll_51_24_48_768.dtshd';          says = 'DTS-HD MA of 24 bits (lossless)'; limit = 0 },
  @{ f = 'xll_51_24_48_none.dtshd';         says = 'DTS-HD MA of 24 bits (lossless)'; limit = 0 },
  @{ f = 'xll_71_24_48_768_0.dtshd';        says = 'DTS-HD MA of 24 bits (lossless)'; limit = 0 },
  # FFmpeg outputs silence for its first frame.
  @{ f = 'master_audio_7.1_24bit.dts';      says = 'DTS-HD MA of 24 bits (lossless)'; limit = 0; skip = 16384 },
  @{ f = 'dtsx_7.1.4_24bit.dts';            says = 'DTS:X';                                  limit = 0; skip = 16384 },
  @{ f = 'xll_71_24_48_768_1.dtshd';        says = 'DTS-HD MA of 24 bits (lossless)'; limit = 0 },
  @{ f = 'xll_71_24_96_768.dtshd';          says = 'DTS-HD MA of 24 bits (lossless)'; limit = 0 },
  @{ f = 'xll_x96_51_24_96_1509.dtshd';     says = 'DTS-HD MA of 24 bits (lossless)'; limit = 0 },
  @{ f = 'xll_51_16_192_768_0.dtshd';       says = 'DTS-HD MA of 16 bits (lossless)'; limit = 0 },
  # Its first frame starts without a state, which FFmpeg does not output.
  @{ f = 'xll_51_16_192_768_1.dtshd';       says = 'DTS-HD MA of 16 bits in a raw stream, 192000 Hz, 6 channel(s)';  limit = 0 },
  @{ f = 'xll_xch_61_24_48_768.dtshd';      says = 'DTS-HD MA of 24 bits (lossless)'; limit = 0 }
)
foreach ($c in $cases) {
  $file = Join-Path $corpus $c.f
  if (-not (Test-Path $file)) { Write-Host "skip $($c.f): not downloaded"; continue }
  $ours = Join-Path $work 'ours.raw'; $theirs = Join-Path $work 'theirs.raw'; $wav = Join-Path $work 'ours.wav'
  Remove-Item $ours, $theirs, $wav -ErrorAction SilentlyContinue
  $lossless = $c.f -match '^(xll|master|dtsx)'
  if ($lossless) {
    $log = (& $ocaudio $file $wav 2>&1) -join "`n"
    & $ff -hide_banner -loglevel error -y -i $wav -f s32le $ours 2>$null
    & $ff -hide_banner -loglevel error -y -flags bitexact -i $file -map 0:a:0 -f s32le $theirs 2>$null
  } else {
    $log = (& $ocaudio $file $ours --raw 2>&1) -join "`n"
    & $ff -hide_banner -loglevel error -y -i $file -map 0:a:0 -f f32le $theirs 2>$null
  }
  if (-not (Test-Path $ours) -or -not (Test-Path $theirs)) { Check $c.f $false $log; continue }
  $skip = if ($c.skip) { $c.skip } else { 0 }
  $most = [DtsCompare]::Largest($ours, $theirs, (-not $lossless), $skip)
  $note = "largest difference {0:0.0} of 2^23" -f $most
  Check $c.f ($most -ge 0 -and $most -le $c.limit -and $log.Contains($c.says)) $note
}

# Stereo with the coefficients of the stream, and the stereo mix inside one.
foreach ($c in @{ f = 'core_51_24_48_768_1.dtshd'; limit = 4 }, @{ f = 'xll_51_24_48_768.dtshd'; limit = 1 }, @{ f = 'xll_71_24_48_768_1.dtshd'; limit = 0 }) {
  $file = Join-Path $corpus $c.f
  if (-not (Test-Path $file)) { Write-Host "skip stereo of $($c.f): not downloaded"; continue }
  $ours = Join-Path $work 'ours.raw'; $theirs = Join-Path $work 'theirs.raw'
  Remove-Item $ours, $theirs -ErrorAction SilentlyContinue
  $log = (& $ocaudio $file $ours --raw --downmix stereo 2>&1) -join "`n"
  $flags = if ($c.f -match '^xll') { @('-flags', 'bitexact') } else { @() }
  & $ff -hide_banner -loglevel error -y @flags -downmix stereo -i $file -map 0:a:0 -f f32le $theirs 2>$null
  if (-not (Test-Path $ours) -or -not (Test-Path $theirs)) { Check "stereo $($c.f)" $false $log; continue }
  $most = [DtsCompare]::Largest($ours, $theirs, $true, 0)
  Check "stereo $($c.f)" ($most -ge 0 -and $most -le $c.limit) ("largest difference {0:0.0} of 2^23" -f $most)
}

$file = Join-Path $corpus 'dtsx_7.1.4_24bit.dts'
if (Test-Path $file) {
  $probe = (& $ocprobe $file 2>&1) -join "`n"
  Check 'ocprobe' ($probe -match 'DTS-HD MA, 24 bit, 48000 Hz, 8 ch' -and $probe -match 'DTS:X') $probe
}

# The same audio out of every container.
$source = Join-Path $corpus 'master_audio_7.1_24bit.dts'
if (Test-Path $source) {
  $hashes = @()
  foreach ($kind in @('dts', @()), @('mkv', @()), @('mp4', @()), @('ts', @()), @('m2ts', @('-mpegts_m2ts_mode', '1')), @('wav', @())) {
    $file = Join-Path $work "container.$($kind[0])"
    Remove-Item $file -ErrorAction SilentlyContinue
    $options = $kind[1]
    & $ff -hide_banner -loglevel error -y -i $source -t 2 -c copy @options $file 2>$null
    if ($LASTEXITCODE -ne 0) { Write-Host "skip $($kind[0]): FFmpeg could not write it"; continue }
    $out = Join-Path $work "container_$($kind[0]).wav"
    Remove-Item $out -ErrorAction SilentlyContinue
    & $ocaudio $file $out 2>$null
    $hash = if (Test-Path $out) { (Get-FileHash $out -Algorithm SHA256).Hash } else { 'none' }
    if ($kind[0] -eq 'dts') { $want = $hash }
    Check "container $($kind[0])" ($hash -ne 'none' -and $hash -eq $want) ''
  }
}

Write-Host "$($script:pass) passed, $($script:fail) failed"
if ($script:fail -gt 0) { exit 1 }
exit 0
