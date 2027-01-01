# Matroska/WebM demuxing conformance: FFmpeg generates .mkv files
# (HEVC, VP9, VP8, AV1, AAC, MP3); our CLIs must decode them through
# oc-mkv.  Video cases compare byte-exact against FFmpeg's decode;
# audio cases compare f32 samples after aligning out the encoder
# delay (AAC priming / MP3 gapless offset), tolerance 1e-4.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
if (-not (Test-Path $ff)) {
    $fallback = [System.IO.Path]::GetFullPath((Join-Path $root '..\..\.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'))
    if (Test-Path $fallback) { $ff = $fallback }
}
$mk = Join-Path $root 'tests\clips\_mkv'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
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
  if ($a.Length -lt $b.Length) { return $false }
  $bestOff = 0; $bestMae = [double]::MaxValue
  $cands = @(0, 576, 1024, 1105, 1152, 2048)
  foreach ($base in $cands) {
    foreach ($d in -64..64) {
      $off = $base + $d
      if ($off -lt 0 -or $off + $b.Length -gt $a.Length) { continue }
      $sum = 0.0; $cnt = 0
      for ($i = 0; $i -lt $b.Length; $i += 37) { $sum += [Math]::Abs([double]$a[$off + $i] - [double]$b[$i]); $cnt++ }
      $mae = $sum / [Math]::Max(1, $cnt)
      if ($mae -lt $bestMae) { $bestMae = $mae; $bestOff = $off }
    }
  }
  $sum = 0.0
  for ($i = 0; $i -lt $b.Length; $i++) { $sum += [Math]::Abs([double]$a[$bestOff + $i] - [double]$b[$i]) }
  $mae = $sum / [Math]::Max(1, $b.Length)
  Write-Output ("  alignment offset {0}, mae {1:e2}" -f $bestOff, $mae)
  return $mae -lt 1e-4
}

$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$vp9dec = Join-Path $root 'target\release\ocvp9decode.exe'
$vp8dec = Join-Path $root 'target\release\ocvp8decode.exe'
$av1dec = Join-Path $root 'target\release\ocav1decode.exe'
$aud = Join-Path $root 'target\release\ocaudio.exe'
if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }
foreach ($t in @($ocdec, $vp9dec, $vp8dec, $av1dec, $aud)) {
  if (-not (Test-Path $t)) { Write-Output "SKIP $(Split-Path $t -Leaf) not built"; exit 0 }
}

# --- generate test MKVs with FFmpeg ---
$hevc = Join-Path $mk 'hevc.mkv'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libx265 -preset ultrafast -tag:v hvc1 $hevc 2>$null
$vp9 = Join-Path $mk 'vp9.mkv'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libvpx-vp9 -b:v 200k $vp9 2>$null
$vp8 = Join-Path $mk 'vp8.mkv'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libvpx -b:v 200k $vp8 2>$null
$av1 = Join-Path $mk 'av1.mkv'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 2 -pix_fmt yuv420p -c:v libaom-av1 -cpu-used 8 -crf 40 $av1 2>$null
$aac = Join-Path $mk 'aac.mkv'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=48000' -t 1 -c:a aac $aac 2>$null
$mp3 = Join-Path $mk 'mp3.mkv'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=44100' -t 1 -c:a libmp3lame $mp3 2>$null

$videoCases = @(
  @{ name='hevc'; file=$hevc; tool=$ocdec },
  @{ name='vp9';  file=$vp9;  tool=$vp9dec },
  @{ name='vp8';  file=$vp8;  tool=$vp8dec },
  @{ name='av1';  file=$av1;  tool=$av1dec }
)
foreach ($c in $videoCases) {
  if (-not (Test-Path $c.file)) { $fail++; Write-Output ('FAIL {0} :: generation failed' -f $c.name); continue }
  $ref = Join-Path $mk ($c.name + '.ref.yuv')
  $oc = Join-Path $mk ($c.name + '.oc.yuv')
  & $ff -hide_banner -loglevel error -y -i $c.file -f rawvideo -pix_fmt yuv420p $ref 2>$null
  $out = & $c.tool $c.file $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: decoder failed: {1}' -f $c.name, (First $out)); continue }
  if (Same-Bytes $ref $oc) { $pass++; Write-Output ('PASS {0}' -f $c.name) }
  else { $fail++; Write-Output ('FAIL {0} :: pixels differ from FFmpeg' -f $c.name) }
}

foreach ($pair in @(@{name='aac'; file=$aac}, @{name='mp3'; file=$mp3})) {
  $oc = Join-Path $mk ($pair.name + '.oc.f32')
  $ref = Join-Path $mk ($pair.name + '.ref.f32')
  $out = & $aud $pair.file $oc --raw 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: ocaudio failed: {1}' -f $pair.name, (First $out)); continue }
  & $ff -hide_banner -loglevel error -y -i $pair.file -f f32le -ac 1 $ref 2>$null
  if (Audio-Match $oc $ref) { $pass++; Write-Output ('PASS {0}' -f $pair.name) }
  else { $fail++; Write-Output ('FAIL {0} :: samples differ from FFmpeg' -f $pair.name) }
}
Write-Output ("mkv: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
