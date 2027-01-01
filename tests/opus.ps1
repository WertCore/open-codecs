# Opus: encodes sound with FFmpeg's libopus and its own encoder, in all frame sizes,
# modes, channel counts and containers, and compares ocaudio with libopus (--raw).
# CELT has to be the same to f32 rounding. The filter that brings SILK to 48 kHz is
# our own (RFC 6716, 4.2.9), so there and in hybrid frames the error has to be 45 dB
# below the sound. With OC_OPUS_VECTORS set to the directory of the official test
# vectors (RFC 8251), those are checked too.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
if (-not (Test-Path $ff)) {
  $found = Get-Command ffmpeg -ErrorAction SilentlyContinue
  if (-not $found) { Write-Host "SKIP: FFmpeg not found at $ff or on the path"; exit 0 }
  $ff = $found.Source
}
if (-not ((& $ff -hide_banner -decoders 2>$null) -match '\blibopus\b')) {
  Write-Host 'SKIP: this FFmpeg has no libopus'; exit 0
}

Push-Location $root
try {
  cargo build --release -p oc-cli --bin ocaudio --bin ocprobe | Out-Null
  cargo build --release -p oc-opus --example opus_vectors | Out-Null
} finally { Pop-Location }
$bin = Join-Path (Join-Path $root 'target') 'release'
$exe = if (Test-Path (Join-Path $bin 'ocaudio.exe')) { '.exe' } else { '' }
$ocaudio = Join-Path $bin "ocaudio$exe"
$ocprobe = Join-Path $bin "ocprobe$exe"
if (-not (Test-Path $ocaudio)) { Write-Host 'FAIL: ocaudio was not built'; exit 1 }

$work = Join-Path (Join-Path $root '.scratch') 'opus'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$script:pass = 0; $script:fail = 0
function Check([string]$name, [bool]$ok, [string]$detail) {
  if ($ok) { $script:pass++; Write-Host "ok   $name" }
  else { $script:fail++; Write-Host "FAIL $name $detail" }
}
function Read-Floats([string]$path) {
  if (-not (Test-Path $path)) { return ,[single[]]@() }
  $bytes = [System.IO.File]::ReadAllBytes($path)
  $floats = New-Object 'single[]' ([math]::Floor($bytes.Length / 4))
  [System.Buffer]::BlockCopy($bytes, 0, $floats, 0, $floats.Length * 4)
  return ,$floats
}
# Every 11th sample is enough to see any difference.
function Compare-Sound([string]$name, [string]$file, [bool]$celt) {
  $ours = Join-Path $work 'ours.f32'; $want = Join-Path $work 'want.f32'
  Remove-Item $ours, $want -ErrorAction SilentlyContinue
  & $ocaudio $file $ours --raw 2>$null
  & $ff -hide_banner -loglevel error -y -request_sample_fmt flt -c:a libopus -i $file -f f32le $want 2>$null
  $a = Read-Floats $ours; $b = Read-Floats $want
  if ($a.Length -eq 0 -or $a.Length -ne $b.Length) {
    Check $name $false "$($a.Length) samples, not $($b.Length)"; return
  }
  $most = 0.0; $error2 = 0.0; $power = 0.0
  for ($i = 0; $i -lt $a.Length; $i += 11) {
    $d = [math]::Abs([double]$a[$i] - $b[$i])
    if ($d -gt $most) { $most = $d }
    $error2 += $d * $d; $power += [double]$b[$i] * $b[$i]
  }
  $ok = if ($celt) { $most -lt 1e-6 } else { $error2 -lt $power * 3.2e-5 }
  Check $name $ok "largest difference $most, error $error2 of $power"
}

$sound = 'aevalsrc=0.3*sin(2*PI*220*t)*(1+sin(2*PI*3*t))/2+0.1*sin(2*PI*(500+400*t)*t)|0.2*sin(2*PI*330*t):s=48000:d=3'
$noise = 'anoisesrc=color=pink:seed=3:amplitude=0.2:r=48000:d=3'
$graph = '[0:a][1:a]amix=inputs=2:normalize=0,aformat=channel_layouts=stereo[out]'
$wav = Join-Path $work 'source.wav'
& $ff -hide_banner -loglevel error -y -f lavfi -i $sound -f lavfi -i $noise -filter_complex $graph -map '[out]' $wav 2>$null
function Encode([string]$name, [string]$ext, [string[]]$options) {
  $file = Join-Path $work "$name.$ext"
  Remove-Item $file -ErrorAction SilentlyContinue
  & $ff -hide_banner -loglevel error -y -i $wav @options $file 2>$null
  if (Test-Path $file) { return $file }
  return $null
}

foreach ($ms in '2.5', '5', '10', '20', '40', '60', '120') {
  foreach ($ch in 1, 2) {
    $file = Encode "celt_${ms}_$ch" 'opus' @('-ac', $ch, '-c:a', 'libopus', '-application', 'lowdelay', '-b:a', '96k', '-frame_duration', $ms)
    Compare-Sound "celt $ms ms $ch ch" $file $true
    if ([double]$ms -ge 10) {
      foreach ($rate in '10k', '16k', '28k') {
        $file = Encode "voip_${ms}_${ch}_$rate" 'opus' @('-ac', $ch, '-c:a', 'libopus', '-application', 'voip', '-b:a', $rate, '-frame_duration', $ms)
        Compare-Sound "voip $ms ms $ch ch $rate" $file $false
      }
    }
  }
}
foreach ($rate in '32k', '128k', '510k') {
  Compare-Sound "FFmpeg's encoder $rate" (Encode "native_$rate" 'opus' @('-c:a', 'opus', '-strict', '-2', '-b:a', $rate)) $true
}
$layouts = @{ 3 = '3.0'; 4 = 'quad'; 5 = '5.0'; 6 = '5.1'; 7 = '6.1'; 8 = '7.1' }
foreach ($ch in 3..8) {
  $options = @('-af', "aformat=channel_layouts=$($layouts[$ch])", '-c:a', 'libopus', '-mapping_family', '1', '-b:a', "$(64 * $ch)k")
  Compare-Sound "surround $ch ch" (Encode "surround_$ch" 'opus' $options) $false
}
$options = @('-af', 'pan=ambisonic 1|c0=c0|c1=c1|c2=0.5*c0|c3=0.5*c1', '-c:a', 'libopus', '-mapping_family', '2', '-b:a', '256k')
$file = Encode 'ambisonic' 'opus' $options
if ($file) { Compare-Sound 'ambisonics' $file $false }

# The same packets in other containers are the same sound.
$file = Encode 'containers' 'opus' @('-c:a', 'libopus', '-b:a', '96k')
$first = Join-Path $work 'first.f32'
& $ocaudio $file $first --raw 2>$null
$want = (Get-FileHash $first).Hash
foreach ($ext in 'mp4', 'webm', 'mka', 'ts') {
  $copy = Join-Path $work "containers.$ext"
  & $ff -hide_banner -loglevel error -y -i $file -c copy $copy 2>$null
  $ours = Join-Path $work 'copy.f32'
  Remove-Item $ours -ErrorAction SilentlyContinue
  & $ocaudio $copy $ours --raw 2>$null
  Check "container $ext" ((Test-Path $ours) -and (Get-FileHash $ours).Hash -eq $want) 'other samples'
  $report = & $ocprobe $copy 2>$null | Out-String
  Check "ocprobe $ext" ($report -match 'Opus, 48000 Hz, 2 ch') 'does not name Opus'
}

if ($env:OC_OPUS_VECTORS) {
  $vectors = Join-Path (Join-Path $bin 'examples') "opus_vectors$exe"
  & $vectors $env:OC_OPUS_VECTORS
  Check 'official test vectors' ($LASTEXITCODE -eq 0) ''
} else { Write-Host 'skip official test vectors: OC_OPUS_VECTORS is not set' }

Write-Host "$script:pass passed, $script:fail failed"
if ($script:fail -gt 0) { exit 1 }
