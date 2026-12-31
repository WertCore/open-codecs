# Apple Lossless: encodes PCM with FFmpeg, and on a Mac with Apple's own
# afconvert, and decodes it with ocaudio.  The format is lossless, so the gate
# is the PCM that went in; FFmpeg's decoder is only a second opinion.
# Decoder behaviour that no encoder shows is in crates/oc-alac/tests.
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

$work = Join-Path (Join-Path $root '.scratch') 'alac'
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

$noise = 'anoisesrc=color=white:seed=1:amplitude=1'
$pink = 'anoisesrc=color=pink:seed=2:amplitude=0.6'
$sources = @(
  @{ n = 'silence';  src = 'anullsrc';                             rate = 44100;  ch = 2; len = 9000 },
  @{ n = 'noise';    src = $noise;                                 rate = 8000;   ch = 1; len = 8191 },
  @{ n = 'pink';     src = $pink;                                  rate = 44100;  ch = 2; len = 20001 },
  @{ n = 'pink96';   src = $pink;                                  rate = 96000;  ch = 2; len = 12289 },
  @{ n = 'pink384';  src = $pink;                                  rate = 384000; ch = 2; len = 8193 },
  @{ n = 'tone';     src = 'aevalsrc=0.9*sin(2*PI*997*t)|0.9*sin(2*PI*330*t)'; rate = 48000; ch = 2; len = 4097 },
  @{ n = 'square';   src = 'aevalsrc=2*gt(mod(n\,100)\,49)-1';     rate = 22050;  ch = 1; len = 12288 },
  @{ n = 'impulse';  src = 'aevalsrc=not(mod(n\,701))';            rate = 48000;  ch = 1; len = 10000 },
  @{ n = 'opposite'; src = 'aevalsrc=0.99*sin(n/90)|-0.99*sin(n/90)'; rate = 48000; ch = 2; len = 9999 },
  @{ n = 'quad';     src = $pink;                                  rate = 48000;  ch = 4; len = 9000 },
  @{ n = 'surround'; src = $pink;                                  rate = 48000;  ch = 6; len = 9000 }
)
$encoders = @(
  @{ n = 'm4a';   ext = 'm4a'; opts = @() },
  @{ n = 'mov';   ext = 'mov'; opts = @() },
  @{ n = 'mkv';   ext = 'mkv'; opts = @('-min_prediction_order', '1', '-max_prediction_order', '8') },
  @{ n = 'caf';   ext = 'caf'; opts = @('-min_prediction_order', '9', '-max_prediction_order', '30') }
)
$layouts = @{ 1 = 'mono'; 2 = 'stereo'; 4 = '4.0'; 6 = '5.1' }
foreach ($s in $sources) {
  foreach ($depth in 16, 24) {
    $format = "s${depth}le"
    $wav = Join-Path $work "$($s.n)_$depth.wav"
    $graph = "aformat=sample_rates=$($s.rate):channel_layouts=$($layouts[$s.ch]),atrim=end_sample=$($s.len)"
    $graphIn = "$($s.src)"
    $graphIn += if ($graphIn.Contains('=')) { ':' } else { '=' }
    $graphIn += if ($graphIn.StartsWith('aevalsrc')) { "s=$($s.rate):d=1" } else { "r=$($s.rate)" }
    & $ff -hide_banner -loglevel error -y -f lavfi -i $graphIn -af $graph -c:a "pcm_$format" $wav 2>$null
    $want = Get-Pcm $wav $format (Join-Path $work 'want.raw')
    foreach ($e in $encoders) {
      $name = "$($s.n)_$($depth)_$($e.n)"
      $file = Join-Path $work "$name.$($e.ext)"
      Remove-Item $file -ErrorAction SilentlyContinue
      & $ff -hide_banner -loglevel error -y -i $wav -c:a alac @($e.opts) $file 2>$null
      if ($LASTEXITCODE -ne 0) { Write-Host "skip ${name}: FFmpeg could not encode it"; continue }
      $out = Join-Path $work 'out.wav'
      Remove-Item $out -ErrorAction SilentlyContinue
      $log = & $ocaudio $file $out 2>&1
      $got = if (Test-Path $out) { Get-Pcm $out $format (Join-Path $work 'got.raw') } else { 'none' }
      Check $name ($got -ne 'none' -and $got -eq $want) "$log"
      if ((Get-Pcm $file $format (Join-Path $work 'ff.raw')) -ne $want) {
        Write-Host "note ${name}: FFmpeg's own decode is not what went in"
      }
    }
  }
}

if ($apple) {
  foreach ($s in $sources) {
    foreach ($depth in 16, 20, 24, 32) {
      # Twenty bits come as the top ones of 24.
      $width = if ($depth -eq 20) { 24 } else { $depth }
      $format = "s${width}le"
      $wav = Join-Path $work "$($s.n)_24.wav"
      $flag = @{ 16 = 1; 20 = 2; 24 = 3; 32 = 4 }[$depth]
      foreach ($type in @('caff', 'caf'), @('m4af', 'm4a')) {
        $name = "$($s.n)_$($depth)_apple_$($type[1])"
        $file = Join-Path $work "$name.$($type[1])"
        $theirs = Join-Path $work 'theirs.wav'
        Remove-Item $file, $theirs -ErrorAction SilentlyContinue
        & $apple.Source -f $type[0] -d "alac/$flag" $wav $file 2>$null | Out-Null
        if (-not (Test-Path $file)) { Write-Host "skip ${name}: afconvert could not encode it"; continue }
        $out = Join-Path $work 'out.wav'
        Remove-Item $out -ErrorAction SilentlyContinue
        $log = & $ocaudio $file $out 2>&1
        $got = if (Test-Path $out) { Get-Pcm $out $format (Join-Path $work 'got.raw') } else { 'none' }
        if ($depth -ge 24) {
          $want = Get-Pcm $wav $format (Join-Path $work 'want.raw')
        } elseif ($s.ch -le 2) {
          # The encoder rounded, so ask Apple's decoder. It has another order
          # for more than two channels.
          & $apple.Source -f WAVE -d "LEI$width" $file $theirs 2>$null | Out-Null
          $want = Get-Pcm $theirs $format (Join-Path $work 'want.raw')
        } else { continue }
        Check $name ($got -ne 'none' -and $got -eq $want) "$log"
      }
    }
  }
} else {
  Write-Host 'skip afconvert: only on a Mac'
}

$probe = (& $ocprobe (Join-Path $work 'pink96_24_m4a.m4a') 2>&1) -join "`n"
Check 'ocprobe' ($probe -match 'Apple Lossless \(ALAC\), 24 bit, 96000 Hz, 2 ch') $probe

# Damage: an error, and no file that looks like the audio.
$bytes = [System.IO.File]::ReadAllBytes((Join-Path $work 'pink_16_m4a.m4a'))
$cut = Join-Path $work 'cut.m4a'
$start = [System.Text.Encoding]::GetEncoding(28591).GetString($bytes).IndexOf('mdat') + 4
for ($i = $start + 9000; $i -lt $start + 9040; $i++) { $bytes[$i] = 0xff }
[System.IO.File]::WriteAllBytes($cut, $bytes)
$out = Join-Path $work 'cut.wav'
Remove-Item $out -ErrorAction SilentlyContinue
$log = (& $ocaudio $cut $out 2>&1) -join "`n"
if ($LASTEXITCODE -ne 0) {
  Check 'damaged' ($log -match 'packet \d+' -and -not (Test-Path $out)) $log
} else {
  # Not every damage breaks the code. Then there is a whole file.
  Check 'damaged' (Test-Path $out) $log
}

Write-Host "$($script:pass) passed, $($script:fail) failed"
if ($script:fail -gt 0) { exit 1 }
exit 0
