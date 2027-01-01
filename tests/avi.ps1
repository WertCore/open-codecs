# AVI demuxing conformance: FFmpeg generates RIFF/AVI files (HEVC, AVC,
# VP8, VP9, AV1, AAC, MP3, PCM and a two-track HEVC+MP3 file) and our CLIs
# must demux and decode them through oc-avi.  Video cases compare
# byte-exact against FFmpeg's decode; audio cases compare sample-for-sample
# (PCM bit-exact, AAC/MP3 to f32 rounding, no lag search).  Named rejections
# cover unsupported codecs and unsupported RIFF features (OpenDML AVIX,
# RF64, truncated files) and ocprobe must list the AVI tracks and index.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$avi = Join-Path $root 'tests\clips\_avi'
New-Item -ItemType Directory -Force -Path $avi | Out-Null
$pass = 0; $fail = 0
function First($text) { (($text -split "`n")[0]).Trim() }
function Same-Bytes($a, $b) {
  if (-not (Test-Path $a) -or -not (Test-Path $b)) { return $false }
  return (Get-FileHash $a -Algorithm MD5).Hash -eq (Get-FileHash $b -Algorithm MD5).Hash
}
function Read-F32($path) {
  $bytes = [System.IO.File]::ReadAllBytes($path)
  $n = [int]($bytes.Length / 4)
  $out = New-Object 'float[]' $n
  for ($i = 0; $i -lt $n; $i++) { $out[$i] = [BitConverter]::ToSingle($bytes, $i * 4) }
  return $out
}
function Audio-Match($oursPath, $ffPath) {
  $a = Read-F32 $oursPath
  $b = Read-F32 $ffPath
  if ($a.Length -ne $b.Length) {
    Write-Output ("  length mismatch: ours {0}, ref {1}" -f $a.Length, $b.Length)
    return $false
  }
  if ($b.Length -eq 0) { return $false }
  $sum = 0.0; $max = 0.0
  for ($i = 0; $i -lt $b.Length; $i++) {
    $d = [Math]::Abs([double]$a[$i] - [double]$b[$i])
    $sum += $d
    if ($d -gt $max) { $max = $d }
  }
  $mae = $sum / $b.Length
  Write-Output ("  samples {0}, mae {1:e2}, max {2:e2}" -f $b.Length, $mae, $max)
  return $mae -lt 1e-4
}
function Expect-Fail($label, [string[]]$command, $needle) {
  $exe = $command[0]
  $rest = @($command[1..($command.Length - 1)])
  $out = & $exe @rest 2>&1 | Out-String
  $code = $LASTEXITCODE
  $flat = ($out -replace '\s+', ' ')
  if ($code -ne 0 -and $flat -match [regex]::Escape($needle)) {
    $script:pass++; Write-Output ('PASS {0}' -f $label)
  } else {
    $script:fail++; Write-Output ('FAIL {0} :: exit {1}, output: {2}' -f $label, $code, (First $out))
  }
}

$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$avcdec = Join-Path $root 'target\release\ocavcdecode.exe'
$vp9dec = Join-Path $root 'target\release\ocvp9decode.exe'
$vp8dec = Join-Path $root 'target\release\ocvp8decode.exe'
$av1dec = Join-Path $root 'target\release\ocav1decode.exe'
$aud = Join-Path $root 'target\release\ocaudio.exe'
$probe = Join-Path $root 'target\release\ocprobe.exe'
if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }
foreach ($t in @($ocdec, $avcdec, $vp9dec, $vp8dec, $av1dec, $aud, $probe)) {
  if (-not (Test-Path $t)) { Write-Output "SKIP $(Split-Path $t -Leaf) not built"; exit 0 }
}

# --- generate test AVIs with FFmpeg ---
$hevc = Join-Path $avi 'hevc.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libx265 -preset ultrafast -tag:v hvc1 $hevc 2>$null
$avc = Join-Path $avi 'avc.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libx264 -preset ultrafast $avc 2>$null
$vp9 = Join-Path $avi 'vp9.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libvpx-vp9 -b:v 200k $vp9 2>$null
$vp8 = Join-Path $avi 'vp8.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libvpx -b:v 200k $vp8 2>$null
$av1 = Join-Path $avi 'av1.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 2 -pix_fmt yuv420p -c:v libaom-av1 -cpu-used 8 -crf 40 $av1 2>$null
$aac = Join-Path $avi 'aac.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=48000' -t 1 -c:a aac $aac 2>$null
$mp3 = Join-Path $avi 'mp3.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=44100' -t 1 -c:a libmp3lame $mp3 2>$null
$pcm = Join-Path $avi 'pcm.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=44100' -t 0.2 -c:a pcm_s16le $pcm 2>$null
$av = Join-Path $avi 'av.avi'
& $ff -hide_banner -loglevel error -y -i $hevc -i $mp3 -map 0:v:0 -map 1:a:0 -c copy $av 2>$null

$videoCases = @(
  @{ name='hevc'; file=$hevc; tool=$ocdec },
  @{ name='avc';  file=$avc;  tool=$avcdec },
  @{ name='vp9';  file=$vp9;  tool=$vp9dec },
  @{ name='vp8';  file=$vp8;  tool=$vp8dec },
  @{ name='av1';  file=$av1;  tool=$av1dec },
  @{ name='av-mux'; file=$av; tool=$ocdec }
)
foreach ($c in $videoCases) {
  if (-not (Test-Path $c.file)) { $fail++; Write-Output ('FAIL {0} :: generation failed' -f $c.name); continue }
  $ref = Join-Path $avi ($c.name + '.ref.yuv')
  $oc = Join-Path $avi ($c.name + '.oc.yuv')
  & $ff -hide_banner -loglevel error -y -i $c.file -map 0:v:0 -fps_mode passthrough -f rawvideo -pix_fmt yuv420p $ref 2>$null
  $out = & $c.tool $c.file $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: decoder failed: {1}' -f $c.name, (First $out)); continue }
  if (Same-Bytes $ref $oc) { $pass++; Write-Output ('PASS {0}' -f $c.name) }
  else { $fail++; Write-Output ('FAIL {0} :: pixels differ from FFmpeg' -f $c.name) }
}

foreach ($name in @('aac', 'mp3')) {
  $file = Join-Path $avi ($name + '.avi')
  $oc = Join-Path $avi ($name + '.oc.f32')
  $ref = Join-Path $avi ($name + '.ref.f32')
  $out = & $aud $file $oc --raw 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: ocaudio failed: {1}' -f $name, (First $out)); continue }
  & $ff -hide_banner -loglevel error -y -i $file -map 0:a:0 -f f32le -ac 1 $ref 2>$null
  if (Audio-Match $oc $ref) { $pass++; Write-Output ('PASS {0}' -f $name) }
  else { $fail++; Write-Output ('FAIL {0} :: samples differ from FFmpeg' -f $name) }
}

& $ff -hide_banner -loglevel error -y -i $av -map 0:a:0 -f f32le -ac 1 (Join-Path $avi 'av.ref.f32') 2>$null
$out = & $aud $av (Join-Path $avi 'av.oc.f32') --raw 2>&1 | Out-String
if ($LASTEXITCODE -eq 0 -and (Audio-Match (Join-Path $avi 'av.oc.f32') (Join-Path $avi 'av.ref.f32'))) {
  $pass++; Write-Output 'PASS av-mux-audio'
} else {
  $fail++; Write-Output ('FAIL av-mux-audio :: {0}' -f (First $out))
}

& $ff -hide_banner -loglevel error -y -i $pcm -map 0:a:0 -f f32le -ac 1 (Join-Path $avi 'pcm.ref.f32') 2>$null
$out = & $aud $pcm (Join-Path $avi 'pcm.oc.f32') --raw 2>&1 | Out-String
if ($LASTEXITCODE -eq 0 -and (Same-Bytes (Join-Path $avi 'pcm.oc.f32') (Join-Path $avi 'pcm.ref.f32'))) {
  $pass++; Write-Output 'PASS pcm'
} else {
  $fail++; Write-Output ('FAIL pcm :: {0}' -f (First $out))
}

# --- ocprobe recognizes the container, tracks and index ---
$out = & $probe $av 2>&1 | Out-String
if ($LASTEXITCODE -eq 0 -and $out -match 'RIFF AVI' -and $out -match 'hevc' -and $out -match 'mp3' -and $out -match 'index \(idx1\)' -and $out -match 'tracks') {
  $pass++; Write-Output 'PASS ocprobe-avi'
} else {
  $fail++; Write-Output ('FAIL ocprobe-avi :: exit {0}, output: {1}' -f $LASTEXITCODE, (First $out))
}

# --- named rejections ---
$mjpg = Join-Path $avi 'mjpg.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 2 -pix_fmt yuv420p -c:v mjpeg $mjpg 2>$null
# ocdecode decodes HEVC only; MJPEG AVI files decode through ocmjpegdecode
# (tests/mjpeg.ps1).
Expect-Fail 'reject-mjpeg-video' @($ocdec, $mjpg, (Join-Path $avi 'unused.yuv')) 'unsupported AVI video codec MJPG'
$adpcm = Join-Path $avi 'adpcm.avi'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=48000' -t 0.3 -c:a adpcm_ms $adpcm 2>$null
Expect-Fail 'reject-adpcm-audio' @($aud, $adpcm, (Join-Path $avi 'unused.f32'), '--raw') 'unsupported AVI audio codec ADPCM'
$avix = Join-Path $avi 'avix.avi'
[System.IO.File]::WriteAllBytes($avix, [byte[]]@(0x52,0x49,0x46,0x46,0x04,0x00,0x00,0x00,0x41,0x56,0x49,0x58))
Expect-Fail 'reject-opendml-avix' @($probe, $avix) 'OpenDML AVIX segments'
$rf64 = Join-Path $avi 'rf64.avi'
[System.IO.File]::WriteAllBytes($rf64, [byte[]]@(0x52,0x46,0x36,0x34,0x04,0x00,0x00,0x00,0x41,0x56,0x49,0x20))
Expect-Fail 'reject-rf64' @($probe, $rf64) 'RF64 64-bit RIFF'
$trunc = Join-Path $avi 'hevc.truncated.avi'
$bytes = [System.IO.File]::ReadAllBytes($hevc)
$keep = [Math]::Max(0, $bytes.Length - 50)
$outBytes = New-Object 'byte[]' $keep
[Array]::Copy($bytes, $outBytes, $keep)
[System.IO.File]::WriteAllBytes($trunc, $outBytes)
Expect-Fail 'reject-truncated' @($ocdec, $trunc, (Join-Path $avi 'unused2.yuv')) 'truncated'

Write-Output ("avi: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
