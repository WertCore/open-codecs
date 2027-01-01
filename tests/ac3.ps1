# AC-3 and E-AC-3: decodes files that FFmpeg encodes, and the public test streams
# that tests/fetch_corpus.ps1 puts into .scratch/corpus/ac3, and compares them with
# FFmpeg.
#
# Where an encoder asks for noise each decoder has its own, so the limits for the
# public streams are not small. Our encoded files have hardly any.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
if (-not (Test-Path $ff)) {
  $found = Get-Command ffmpeg -ErrorAction SilentlyContinue
  if (-not $found) { Write-Host "SKIP: FFmpeg not found at $ff or on the path"; exit 0 }
  $ff = $found.Source
}

Push-Location $root
try { cargo build --release -p oc-cli --bin ocaudio --bin ocprobe | Out-Null } finally { Pop-Location }
$bin = Join-Path (Join-Path $root 'target') 'release'
$exe = if (Test-Path (Join-Path $bin 'ocaudio.exe')) { '.exe' } else { '' }
$ocaudio = Join-Path $bin "ocaudio$exe"
$ocprobe = Join-Path $bin "ocprobe$exe"
if (-not (Test-Path $ocaudio)) { Write-Host 'FAIL: ocaudio was not built'; exit 1 }

$work = Join-Path (Join-Path $root '.scratch') 'ac3'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$script:pass = 0; $script:fail = 0
function Check([string]$name, [bool]$ok, [string]$detail) {
  if ($ok) { $script:pass++; Write-Host "ok   $name $detail" }
  else { $script:fail++; Write-Host "FAIL $name $detail" }
}

Add-Type -TypeDefinition @'
using System;
using System.IO;
public static class Ac3Compare {
  // Largest difference of two files of floats, or -1 if one has nothing or is more
  // than two frames of eight channels longer.
  public static double Largest(string a, string b) {
    byte[] x = File.ReadAllBytes(a), y = File.ReadAllBytes(b);
    int n = Math.Min(x.Length, y.Length) / 4 * 4;
    if (n == 0 || Math.Abs(x.Length - y.Length) > 2 * 1536 * 8 * 4) return -1;
    double most = 0;
    for (int i = 0; i < n; i += 4) {
      double d = (double)BitConverter.ToSingle(x, i) - BitConverter.ToSingle(y, i);
      most = Math.Max(most, Math.Abs(d));
    }
    return most;
  }
}
'@

function Compare-Sound([string]$name, [string]$file, [double]$limit, [string]$says, [string[]]$ours, [string[]]$theirs) {
  $a = Join-Path $work 'ours.f32'; $b = Join-Path $work 'theirs.f32'
  Remove-Item $a, $b -ErrorAction SilentlyContinue
  $log = (& $ocaudio $file $a --raw @ours 2>&1) -join "`n"
  & $ff -hide_banner -loglevel error -y @theirs -i $file -map 0:a:0 -f f32le $b 2>$null
  if (-not (Test-Path $a) -or -not (Test-Path $b)) { Check $name $false $log; return }
  $most = [Ac3Compare]::Largest($a, $b)
  Check $name ($most -ge 0 -and $most -le $limit -and $log.Contains($says)) ("largest difference {0:0.0e0}" -f $most)
}

# All channels have different tones, at a rate that leaves no bin without bits.
$tones = 'sine=frequency=300:sample_rate=48000,pan=5.1|FL=c0|FR=0.7*c0|FC=0.5*c0|LFE=0.4*c0|BL=0.3*c0|BR=0.2*c0'
foreach ($c in @(
    @{ codec = 'ac3'; rate = '640k'; says = 'AC-3 in a raw stream, 48000 Hz, 6 channel(s)' },
    @{ codec = 'eac3'; rate = '1536k'; says = 'E-AC-3 in a raw stream, 48000 Hz, 6 channel(s)' })) {
  $raw = Join-Path $work "tones.$($c.codec)"
  & $ff -hide_banner -loglevel error -y -f lavfi -i $tones -t 2 -c:a $c.codec -b:a $c.rate $raw 2>$null
  if ($LASTEXITCODE -ne 0) { Write-Host "skip $($c.codec): FFmpeg cannot encode it"; continue }
  Compare-Sound "$($c.codec)" $raw 1e-3 $c.says @() @()
  Compare-Sound "$($c.codec) full range" $raw 1e-3 $c.says @('--drc', 'off') @('-drc_scale', '0')
  # FFmpeg writes E-AC-3 without levels for a mix, and then uses others than we do.
  $limit = if ($c.codec -eq 'ac3') { 1e-3 } else { 0.02 }
  Compare-Sound "$($c.codec) stereo" $raw $limit '2 channel(s)' @('--downmix', 'stereo') @('-downmix', 'stereo')

  # The same sound out of every container.
  $out = Join-Path $work 'container.f32'
  & $ocaudio $raw $out --raw 2>$null
  $want = (Get-FileHash $out -Algorithm SHA256).Hash
  foreach ($kind in @('mkv', @()), @('mp4', @()), @('mov', @()), @('avi', @()), @('ts', @()), @('m2ts', @('-mpegts_m2ts_mode', '1')), @('vob', @('-f', 'vob')), @('spdif', @('-f', 'spdif'))) {
    $file = Join-Path $work "$($c.codec).$($kind[0])"
    Remove-Item $file, $out -ErrorAction SilentlyContinue
    $options = $kind[1]
    & $ff -hide_banner -loglevel error -y -i $raw -c copy @options $file 2>$null
    if ($LASTEXITCODE -ne 0) { Write-Host "skip $($c.codec) in $($kind[0]): FFmpeg could not write it"; continue }
    if ($kind[0] -eq 'spdif') {
      $wave = "$file.wav"
      & $ff -hide_banner -loglevel error -y -f s16le -ar 48000 -ac 2 -i $file -c copy $wave 2>$null
      $file = $wave
    }
    & $ocaudio $file $out --raw 2>$null
    $hash = if (Test-Path $out) { (Get-FileHash $out -Algorithm SHA256).Hash } else { 'none' }
    Check "$($c.codec) in $($kind[0])" ($hash -eq $want) ''
    $probe = (& $ocprobe $file 2>&1) -join "`n"
    Check "ocprobe $($c.codec) in $($kind[0])" ($probe -match 'AC-3, 48000 Hz, 6 ch') ''
  }

  # A damaged frame is silent, and the exit code says so.
  $bytes = [System.IO.File]::ReadAllBytes($raw)
  $bytes[[int]($bytes.Length / 2)] = $bytes[[int]($bytes.Length / 2)] -bxor 16
  $bad = Join-Path $work "damaged.$($c.codec)"
  [System.IO.File]::WriteAllBytes($bad, $bytes)
  $log = (& $ocaudio $bad $out --raw 2>&1) -join "`n"
  Check "$($c.codec) damaged" ($LASTEXITCODE -eq 3 -and $log.Contains('1 damaged packet(s)')) ''
}

$corpus = Join-Path (Join-Path (Join-Path $root '.scratch') 'corpus') 'ac3'
foreach ($c in @(
    @{ f = 'monsters_inc_2.0_192_small.ac3';              says = 'AC-3 in a raw stream, 48000 Hz, 2 channel(s)';   limit = 0.02 },
    @{ f = 'monsters_inc_5.1_448_small.ac3';              says = 'AC-3 in a raw stream, 48000 Hz, 6 channel(s)';   limit = 1e-4 },
    @{ f = 'millers_crossing_4.0.ac3';                    says = 'AC-3 in a raw stream, 48000 Hz, 4 channel(s)';   limit = 0.2 },
    @{ f = 'csi_miami_stereo_128_spx.eac3';               says = 'E-AC-3 in a raw stream, 48000 Hz, 2 channel(s)'; limit = 0.03 },
    @{ f = 'csi_miami_5.1_256_spx_small.eac3';            says = 'E-AC-3 in a raw stream, 48000 Hz, 6 channel(s)'; limit = 0.06 },
    @{ f = 'matrix2_commentary1_stereo_192_small.eac3';   says = 'E-AC-3 in a raw stream, 48000 Hz, 2 channel(s)'; limit = 0.02 },
    @{ f = 'serenity_english_5.1_1536_small.eac3';        says = 'E-AC-3 in a raw stream, 48000 Hz, 6 channel(s)'; limit = 1e-4 },
    @{ f = 'the_great_wall_7.1.eac3';                     says = 'E-AC-3 in a raw stream, 48000 Hz, 8 channel(s)'; limit = 0.01 })) {
  $file = Join-Path $corpus $c.f
  if (-not (Test-Path $file)) { Write-Host "skip $($c.f): not downloaded"; continue }
  Compare-Sound $c.f $file $c.limit $c.says @('--drc', 'off') @('-drc_scale', '0')
}

Write-Host "$($script:pass) passed, $($script:fail) failed"
if ($script:fail -gt 0) { exit 1 }
exit 0
