# MPEG-TS demuxing conformance: FFmpeg generates 188-byte .ts files
# (HEVC, AVC, VP9, AV1, AAC, MP3, plus a two-track HEVC+AAC program) and
# our CLIs must demux and decode them through oc-ts.
# Video cases compare byte-exact against FFmpeg's decode.  FFmpeg's TS
# demuxer cannot identify private-data VP9/AV1 tracks, so those are
# remuxed bit-for-bit from MKVs with FFmpeg and the MKV decode is the
# oracle.  Audio cases compare f32 samples after alignment (AAC priming /
# MP3 delay), tolerance 1e-4.  192-byte M2TS packets must decode like the
# plain ones.  Named rejections cover 204-byte Reed-Solomon framing, truncation and an unsupported audio codec.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$ts = Join-Path $root 'tests\clips\_ts'
New-Item -ItemType Directory -Force -Path $ts | Out-Null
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
function New-M2ts($src, $dst) {
  $b = [System.IO.File]::ReadAllBytes($src)
  $n = $b.Length - ($b.Length % 188)
  $ms = New-Object System.IO.MemoryStream
  $prefix = [byte[]](0, 0, 0, 0)
  for ($i = 0; $i -lt $n; $i += 188) { $ms.Write($prefix, 0, 4); $ms.Write($b, $i, 188) }
  [System.IO.File]::WriteAllBytes($dst, $ms.ToArray())
}
function New-Ts204($src, $dst) {
  $b = [System.IO.File]::ReadAllBytes($src)
  $n = $b.Length - ($b.Length % 188)
  $ms = New-Object System.IO.MemoryStream
  $parity = New-Object 'byte[]' 16
  for ($i = 0; $i -lt $n; $i += 188) { $ms.Write($b, $i, 188); $ms.Write($parity, 0, 16) }
  [System.IO.File]::WriteAllBytes($dst, $ms.ToArray())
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
$av1dec = Join-Path $root 'target\release\ocav1decode.exe'
$aud = Join-Path $root 'target\release\ocaudio.exe'
$probe = Join-Path $root 'target\release\ocprobe.exe'
if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }
foreach ($t in @($ocdec, $avcdec, $vp9dec, $av1dec, $aud, $probe)) {
  if (-not (Test-Path $t)) { Write-Output "SKIP $(Split-Path $t -Leaf) not built"; exit 0 }
}

# --- generate test TS files with FFmpeg ---
$hevc = Join-Path $ts 'hevc.ts'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libx265 -preset ultrafast -f mpegts $hevc 2>$null
$avc = Join-Path $ts 'avc.ts'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libx264 -preset ultrafast -f mpegts $avc 2>$null
$vp9mkv = Join-Path $ts 'vp9.mkv'
$vp9 = Join-Path $ts 'vp9.ts'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 3 -pix_fmt yuv420p -c:v libvpx-vp9 -b:v 200k $vp9mkv 2>$null
& $ff -hide_banner -loglevel error -y -i $vp9mkv -c copy -f mpegts $vp9 2>$null
$av1mkv = Join-Path $ts 'av1.mkv'
$av1 = Join-Path $ts 'av1.ts'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'mandelbrot=size=128x128:rate=5' -frames:v 2 -pix_fmt yuv420p -c:v libaom-av1 -cpu-used 8 -crf 40 $av1mkv 2>$null
& $ff -hide_banner -loglevel error -y -i $av1mkv -c copy -f mpegts $av1 2>$null
$aac = Join-Path $ts 'aac.ts'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=48000' -t 1 -c:a aac -f mpegts $aac 2>$null
$mp3 = Join-Path $ts 'mp3.ts'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=44100' -t 1 -c:a libmp3lame -f mpegts $mp3 2>$null
$av = Join-Path $ts 'av.ts'
& $ff -hide_banner -loglevel error -y -i $hevc -i $aac -map 0:v:0 -map 1:a:0 -c copy -f mpegts $av 2>$null

$videoCases = @(
  @{ name='hevc'; file=$hevc; ref=$hevc; tool=$ocdec },
  @{ name='avc';  file=$avc;  ref=$avc;  tool=$avcdec },
  @{ name='vp9';  file=$vp9;  ref=$vp9mkv; tool=$vp9dec },
  @{ name='av1';  file=$av1;  ref=$av1mkv; tool=$av1dec },
  @{ name='av-mux'; file=$av; ref=$av; tool=$ocdec }
)
foreach ($c in $videoCases) {
  if (-not (Test-Path $c.file)) { $fail++; Write-Output ('FAIL {0} :: generation failed' -f $c.name); continue }
  $ref = Join-Path $ts ($c.name + '.ref.yuv')
  $oc = Join-Path $ts ($c.name + '.oc.yuv')
  & $ff -hide_banner -loglevel error -y -i $c.ref -map 0:v:0 -f rawvideo -pix_fmt yuv420p $ref 2>$null
  $out = & $c.tool $c.file $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: decoder failed: {1}' -f $c.name, (First $out)); continue }
  if (Same-Bytes $ref $oc) { $pass++; Write-Output ('PASS {0}' -f $c.name) }
  else { $fail++; Write-Output ('FAIL {0} :: pixels differ from FFmpeg' -f $c.name) }
}

foreach ($pair in @(@{name='aac'; file=$aac}, @{name='mp3'; file=$mp3}, @{name='av-mux-audio'; file=$av})) {
  $oc = Join-Path $ts ($pair.name + '.oc.f32')
  $ref = Join-Path $ts ($pair.name + '.ref.f32')
  $out = & $aud $pair.file $oc --raw 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: ocaudio failed: {1}' -f $pair.name, (First $out)); continue }
  & $ff -hide_banner -loglevel error -y -i $pair.file -map 0:a:0 -f f32le -ac 1 $ref 2>$null
  if (Audio-Match $oc $ref) { $pass++; Write-Output ('PASS {0}' -f $pair.name) }
  else { $fail++; Write-Output ('FAIL {0} :: samples differ from FFmpeg' -f $pair.name) }
}

# --- ocprobe recognizes the container and tracks ---
$out = & $probe $av 2>&1 | Out-String
if ($LASTEXITCODE -eq 0 -and $out -match 'MPEG-2 transport stream' -and $out -match 'hevc' -and $out -match 'aac' -and $out -match 'pcr entries') {
  $pass++; Write-Output 'PASS ocprobe-ts'
} else {
  $fail++; Write-Output ('FAIL ocprobe-ts :: exit {0}, output: {1}' -f $LASTEXITCODE, (First $out))
}

# --- 192-byte packets ---
$m2ts = Join-Path $ts 'hevc.m2ts'
New-M2ts $hevc $m2ts
$oc = Join-Path $ts 'm2ts.oc.yuv'
$out = & $ocdec $m2ts $oc 2>&1 | Out-String
if ($LASTEXITCODE -eq 0 -and (Same-Bytes (Join-Path $ts 'hevc.ref.yuv') $oc)) { $pass++; Write-Output 'PASS m2ts-192' }
else { $fail++; Write-Output ('FAIL m2ts-192 :: {0}' -f (First $out)) }
$out = & $probe $m2ts 2>&1 | Out-String
if ($LASTEXITCODE -eq 0 -and $out -match '192-byte packets') { $pass++; Write-Output 'PASS m2ts-probe' }
else { $fail++; Write-Output ('FAIL m2ts-probe :: {0}' -f (First $out)) }

# --- named rejections ---
$rs204 = Join-Path $ts 'aac.rs204.ts'
New-Ts204 $aac $rs204
Expect-Fail 'reject-rs-204' @($probe, $rs204) '204-byte packets (Reed-Solomon parity)'
$trunc = Join-Path $ts 'aac.truncated.ts'
$bytes = [System.IO.File]::ReadAllBytes($aac)
[System.IO.File]::WriteAllBytes($trunc, $bytes[0..($bytes.Length - 101)])
Expect-Fail 'reject-truncated' @($probe, $trunc) 'truncated transport packet'
# ocaudio plays both, and says that something is missing of the second.
& $aud $rs204 (Join-Path $ts 'rs204.f32') --raw 2>$null
if ($LASTEXITCODE -eq 0) { $pass++; Write-Output 'PASS rs-204-sound' } else { $fail++; Write-Output 'FAIL rs-204-sound' }
& $aud $trunc (Join-Path $ts 'truncated.f32') --raw 2>$null
if ($LASTEXITCODE -eq 3) { $pass++; Write-Output 'PASS truncated-sound' } else { $fail++; Write-Output 'FAIL truncated-sound' }
$s302 = Join-Path $ts 's302m.ts'
& $ff -hide_banner -loglevel error -y -f lavfi -i 'sine=frequency=440:sample_rate=48000' -t 0.5 -strict -2 -ac 2 -c:a s302m -f mpegts $s302 2>$null
Expect-Fail 'reject-s302m-audio' @($aud, $s302, (Join-Path $ts 'unused3.f32'), '--raw') 'MPEG-TS has no audio track'

Write-Output ("ts: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
