# Separate colour plane conformance: hand-built streams from
# tests\pcm_gen.py carry one monochrome slice per plane (plane 0 is a
# PCM unit with a known sample pattern; planes 1/2 are intra-skip slices
# whose planar prediction over unavailable references is the DC fill).
# Expected samples follow from the spec semantics directly; FFmpeg is
# deliberately not the oracle here because it mis-decodes the plane-0
# PCM slice and fills its DC references with 126 instead of 128
# (libde265 agrees with the spec value 128 on the intra planes).
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$mk = Join-Path $root 'tests\clips\_pcm'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0
function First($text) { (($text -split "`n")[0]).Trim() }

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { Write-Output 'SKIP python not found'; exit 0 }
if (-not (Test-Path $ff)) { Write-Output 'SKIP ffmpeg not found'; exit 0 }

& python (Join-Path $root 'tests\pcm_gen.py') $mk 2>&1 | Out-String | Out-Null
$exp = Join-Path $mk 'sep.expected.yuv'
foreach ($name in @('sep','sep_db')) {
  $ann = Join-Path $mk ($name + '.265')
  $mp4 = $ann + '.mp4'
  $oc = $ann + '.oc.yuv'
  & $ff -hide_banner -loglevel error -y -i $ann -c:v copy -tag:v hvc1 $mp4 2>$null
  $out = & $ocdec $mp4 $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: ocdecode failed: {1}' -f $name, (First $out)); continue }
  $same = First (& $diff $exp $oc 8 64 64 1 2>&1 | Out-String)
  if ($same -match 'differing 0 ') { $pass++; Write-Output ('PASS {0}' -f $name) }
  else { $fail++; Write-Output ('FAIL {0} :: {1}' -f $name, $same) }
}
Write-Output ("separate: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
