# PCM coding conformance: hand-built streams from tests\pcm_gen.py carry a
# PCM coding unit (raw byte-aligned samples inside the CABAC substream).
# FFmpeg is the oracle; our decoder must match it sample for sample on
# every variant, and match the known sample pattern where the picture is
# a single PCM unit.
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

& python (Join-Path $root 'tests\pcm_gen.py') $mk 2>&1 | Out-String | Write-Output

$cases = @(
  @{ name='base';  w=64;  h=64; bd=8;  pix='yuv420p' },
  @{ name='lf1';   w=128; h=64; bd=8;  pix='yuv420p' },
  @{ name='lf0';   w=128; h=64; bd=8;  pix='yuv420p' },
  @{ name='pcm10'; w=64;  h=64; bd=10; pix='yuv420p10le' }
)
foreach ($c in $cases) {
  $ann = Join-Path $mk ('pcm_' + $c.name + '.265')
  $mp4 = $ann + '.mp4'
  $ref = $ann + '.ref.yuv'
  $oc = $ann + '.oc.yuv'
  & $ff -hide_banner -loglevel error -y -i $ann -c:v copy -tag:v hvc1 $mp4 2>$null
  & $ff -hide_banner -loglevel error -y -i $ann -f rawvideo -pix_fmt $c.pix $ref 2>$null
  $out = & $ocdec $mp4 $oc 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: ocdecode failed: {1}' -f $c.name, (First $out)); continue }
  $same = First (& $diff $ref $oc $c.bd $c.w $c.h 1 2>&1 | Out-String)
  $ok = $same -match 'differing 0 '
  if ($c.name -eq 'base') {
    $exp = Join-Path $mk 'pcm_base.expected.yuv'
    $sameExp = First (& $diff $exp $oc 8 64 64 1 2>&1 | Out-String)
    $ok = $ok -and ($sameExp -match 'differing 0 ')
    if ($sameExp -notmatch 'differing 0 ') { $same = $sameExp }
  }
  if ($ok) { $pass++; Write-Output ('PASS {0}' -f $c.name) }
  else { $fail++; Write-Output ('FAIL {0} :: {1}' -f $c.name, $same) }
}
Write-Output ("pcm: {0} passed, {1} failed" -f $pass, $fail)
if ($fail -gt 0) { exit 1 }
