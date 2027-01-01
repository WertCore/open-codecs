# FLAC: encodes PCM with FFmpeg, and on a Mac with Apple's own afconvert, and
# decodes it with ocaudio.  The format is lossless, so the gate is the PCM that
# went in; FFmpeg's decoder is only a second opinion.  The official test files
# (https://github.com/ietf-wg-cellar/flac-test-files, 240 MB) are checked too if
# they are in .tools/flac-test-files.  Syntax that no encoder writes is in
# crates/oc-flac/tests.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
if (-not (Test-Path $ff)) {
  $found = Get-Command ffmpeg -ErrorAction SilentlyContinue
  if (-not $found) { Write-Host "SKIP: FFmpeg not found at $ff or on the path"; exit 0 }
  $ff = $found.Source
}
$apple = Get-Command afconvert -ErrorAction SilentlyContinue

Push-Location $root
try { cargo build --release -p oc-cli --bin ocaudio --bin ocprobe | Out-Null } finally { Pop-Location }
$bin = Join-Path (Join-Path $root 'target') 'release'
$exe = if (Test-Path (Join-Path $bin 'ocaudio.exe')) { '.exe' } else { '' }
$ocaudio = Join-Path $bin "ocaudio$exe"
$ocprobe = Join-Path $bin "ocprobe$exe"
if (-not (Test-Path $ocaudio)) { Write-Host 'FAIL: ocaudio was not built'; exit 1 }

$work = Join-Path (Join-Path $root '.scratch') 'flac'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$script:pass = 0; $script:fail = 0
function Check([string]$name, [bool]$ok, [string]$detail) {
  if ($ok) { $script:pass++; Write-Host "ok   $name" }
  else { $script:fail++; Write-Host "FAIL $name $detail" }
}
# The samples of the first audio track as raw PCM.
function Get-Pcm([string]$in, [string]$format, [string]$out) {
  Remove-Item $out -ErrorAction SilentlyContinue
  & $ff -hide_banner -loglevel error -y -i $in -map 0:a:0 -f $format $out 2>$null
  if (Test-Path $out) { return (Get-FileHash $out -Algorithm SHA256).Hash }
  return 'none'
}
$out = Join-Path $work 'out.wav'
$got = Join-Path $work 'got.raw'
function Convert-File([string]$file) {
  # Sound that changes its format goes on in out.part2.wav, and overwrites nothing.
  Get-ChildItem $work -Filter 'out*.wav' | Remove-Item
  $script:log = (& $ocaudio $file $out 2>&1) -join "`n"
  $script:code = $LASTEXITCODE
}

$pink = 'anoisesrc=color=pink:seed=2:amplitude=0.6'
$sources = @(
  @{ n = 'silence';  src = 'anullsrc';                             rate = 44100;  ch = 2; len = 9000 },
  @{ n = 'noise';    src = 'anoisesrc=color=white:seed=1:amplitude=1'; rate = 8000; ch = 1; len = 8191 },
  @{ n = 'pink';     src = $pink;                                  rate = 44100;  ch = 2; len = 20001 },
  @{ n = 'pink384';  src = $pink;                                  rate = 384000; ch = 2; len = 8193 },
  @{ n = 'odd';      src = $pink;                                  rate = 35467;  ch = 2; len = 5000 },
  @{ n = 'tone';     src = 'aevalsrc=0.9*sin(2*PI*997*t)|0.9*sin(2*PI*330*t)'; rate = 48000; ch = 2; len = 9797 },
  @{ n = 'square';   src = 'aevalsrc=2*gt(mod(n\,100)\,49)-1';     rate = 22050;  ch = 1; len = 12288 },
  @{ n = 'opposite'; src = 'aevalsrc=0.99*sin(n/90)|-0.99*sin(n/90)'; rate = 48000; ch = 2; len = 9999 },
  @{ n = 'surround'; src = $pink;                                  rate = 48000;  ch = 6; len = 9000 },
  @{ n = 'eight';    src = $pink;                                  rate = 48000;  ch = 8; len = 6000 }
)
$layouts = @{ 1 = 'mono'; 2 = 'stereo'; 6 = '5.1'; 8 = '7.1' }
$encoders = @(
  @{ n = 'l0';     opts = @('-compression_level', '0');  ext = @('flac') },
  @{ n = 'l5';     opts = @();                           ext = @('flac', 'oga', 'mka', 'mp4', 'caf', 'avi', 'wav') },
  @{ n = 'l12';    opts = @('-compression_level', '12'); ext = @('flac') },
  @{ n = 'left';   opts = @('-ch_mode', 'left_side');    ext = @('flac') },
  @{ n = 'right';  opts = @('-ch_mode', 'right_side');   ext = @('flac') },
  @{ n = 'mid';    opts = @('-ch_mode', 'mid_side');     ext = @('flac') },
  @{ n = 'b17';    opts = @('-frame_size', '17');        ext = @('flac') },
  @{ n = 'b65535'; opts = @('-frame_size', '65535');     ext = @('flac') },
  @{ n = 'fixed';  opts = @('-lpc_type', 'fixed');       ext = @('flac') },
  @{ n = 'o32';    opts = @('-min_prediction_order', '32', '-max_prediction_order', '32', '-strict', 'experimental'); ext = @('flac') }
)
foreach ($s in $sources) {
  foreach ($depth in 16, 24, 32) {
    $format = "s${depth}le"
    $wav = Join-Path $work "$($s.n)_$depth.wav"
    $graph = "aformat=sample_rates=$($s.rate):channel_layouts=$($layouts[$s.ch]),atrim=end_sample=$($s.len)"
    $graphIn = "$($s.src)"
    $graphIn += if ($graphIn.Contains('=')) { ':' } else { '=' }
    $graphIn += if ($graphIn.StartsWith('aevalsrc')) { "s=$($s.rate):d=1" } else { "r=$($s.rate)" }
    & $ff -hide_banner -loglevel error -y -f lavfi -i $graphIn -af $graph -c:a "pcm_$format" $wav 2>$null
    $want = Get-Pcm $wav $format (Join-Path $work 'want.raw')
    $deep = if ($depth -eq 16) { @() } else { @('-sample_fmt', 's32', '-bits_per_raw_sample', "$depth", '-strict', 'experimental') }
    foreach ($e in $encoders) {
      foreach ($ext in $e.ext) {
        $name = "$($s.n)_$($depth)_$($e.n)_$ext"
        $file = Join-Path $work "$name.$ext"
        Remove-Item $file -ErrorAction SilentlyContinue
        & $ff -hide_banner -loglevel error -y -i $wav -c:a flac @deep @($e.opts) $file 2>$null
        if ($LASTEXITCODE -ne 0) { Write-Host "skip ${name}: FFmpeg could not encode it"; continue }
        Convert-File $file
        $ours = if (Test-Path $out) { Get-Pcm $out $format $got } else { 'none' }
        Check $name ($code -eq 0 -and $ours -ne 'none' -and $ours -eq $want) $log
      }
    }
    if ($apple -and $depth -ne 32) {
      foreach ($type in @('flac', 'flac'), @('caff', 'caf'), @('m4af', 'm4a')) {
        $name = "$($s.n)_$($depth)_apple_$($type[1])"
        $file = Join-Path $work "$name.$($type[1])"
        Remove-Item $file -ErrorAction SilentlyContinue
        & $apple.Source -f $type[0] -d flac $wav $file 2>$null | Out-Null
        if (-not (Test-Path $file)) { Write-Host "skip ${name}: afconvert could not encode it"; continue }
        Convert-File $file
        $ours = if (Test-Path $out) { Get-Pcm $out $format $got } else { 'none' }
        Check $name ($code -eq 0 -and $ours -eq $want -and $log -match 'samples have the MD5') $log
      }
    }
  }
}
if (-not $apple) { Write-Host 'skip afconvert: only on a Mac' }

$probe = (& $ocprobe (Join-Path $work 'pink_24_l5_flac.flac') 2>&1) -join "`n"
Check 'ocprobe' ($probe -match 'FLAC, 24 bit, 44100 Hz, 2 ch' -and $probe -match 'MD5 is\s+right') $probe

# A part of the sound, in every container.
$wav = Join-Path $work 'pink_16.wav'
$want = Join-Path $work 'want.raw'
& $ff -hide_banner -loglevel error -y -i $wav -af 'atrim=start_sample=13230:end_sample=15435' -f s16le $want 2>$null
foreach ($ext in 'flac', 'oga', 'mka', 'mp4', 'caf', 'avi', 'wav') {
  $log = (& $ocaudio (Join-Path $work "pink_16_l5_$ext.$ext") $out --start 0.3 --length 0.05 2>&1) -join "`n"
  $ours = Get-Pcm $out 's16le' $got
  Check "part $ext" ($ours -eq (Get-FileHash $want -Algorithm SHA256).Hash) $log
}

# Damage: silence of the same length, and an exit code that says so.
function Get-Size([string]$file) { if (Test-Path $file) { (Get-Item $file).Length } else { 0 } }
$bytes = [System.IO.File]::ReadAllBytes((Join-Path $work 'pink_16_l5_flac.flac'))
$cut = Join-Path $work 'cut.flac'
$at = [int]($bytes.Length / 2)
$bytes[$at] = $bytes[$at] -bxor 0x10
[System.IO.File]::WriteAllBytes($cut, $bytes)
Convert-File $cut
Get-Pcm $out 's16le' $got | Out-Null
Get-Pcm $wav 's16le' $want | Out-Null
Check 'damaged' ($code -eq 3 -and $log -match '1 damaged packet' -and (Get-Size $got) -eq (Get-Size $want)) $log
foreach ($ext in 'flac', 'oga', 'mka', 'caf', 'wav') {
  $bytes = [System.IO.File]::ReadAllBytes((Join-Path $work "pink_16_l5_$ext.$ext"))
  $cut = Join-Path $work "cut.$ext"
  [System.IO.File]::WriteAllBytes($cut, $bytes[0..([int]($bytes.Length / 2))])
  Convert-File $cut
  $ok = $code -eq 3 -and (Test-Path $out)
  if ($ok) {
    Get-Pcm $out 's16le' $got | Out-Null
    $part = [System.IO.File]::ReadAllBytes($got); $all = [System.IO.File]::ReadAllBytes($want)
    $ok = $part.Length -gt 0 -and $part.Length -lt $all.Length -and
      [Convert]::ToBase64String($part) -eq [Convert]::ToBase64String($all, 0, $part.Length)
  }
  Check "cut $ext" $ok $log
}

# The official test files. Each has the MD5 of its samples, except those that
# change their format or have no metadata.
$corpus = Join-Path (Join-Path $root '.tools') 'flac-test-files'
if (Test-Path $corpus) {
  foreach ($file in Get-ChildItem $corpus -Recurse -Filter '*.flac' | Sort-Object FullName) {
    Convert-File $file.FullName
    $name = "$($file.Directory.Name) $($file.Name)"
    $without = $name -match '^uncommon (01|02|03|04|10|11) |^faulty 06 '
    Check $name ($code -eq 0 -and ($without -or $log -match 'samples have the MD5')) $log
  }
} else {
  Write-Host "skip the official test files: not in $corpus"
}

Write-Host "$($script:pass) passed, $($script:fail) failed"
if ($script:fail -gt 0) { exit 1 }
exit 0
