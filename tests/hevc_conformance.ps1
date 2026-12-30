# H.265 conformance streams through ocdecode.
#
# Uses the JCT-VC bitstreams as mirrored by FFmpeg's FATE suite
# (https://fate-suite.ffmpeg.org/hevc-conformance/). Download that directory
# to tests\clips\hevc-conformance first, or pass its location as the first
# argument.
#
# Every stream must decode to exactly the bytes of FFmpeg's decode. The only
# exceptions are the two below, for which FFmpeg produces no pictures.
param([string]$dir = '')
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
if ($dir -eq '') { $dir = Join-Path $root 'tests\clips\hevc-conformance' }
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec = Join-Path $root 'target\release\ocdecode.exe'
$tmp = Join-Path $root 'tests\clips\_hevc_conformance'
foreach ($tool in @($ff, $dec)) {
  if (-not (Test-Path $tool)) { Write-Output ('SKIP {0} not found' -f $tool); exit 0 }
}
if (-not (Test-Path $dir)) { Write-Output ('SKIP conformance streams not found in {0}' -f $dir); exit 0 }
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

# Stream -> text its rejection must contain, or '' where ours decodes.
$noOracle = @{
  'TSUNEQBD_A_MAIN10_Technicolor_2.bit' = 'different luma and chroma bit depths'
  'EXT_A_ericsson_3.bit' = ''
}

$pass = 0; $fail = 0
$streams = Get-ChildItem -Path $dir -File | Where-Object { $_.Extension -in '.bit', '.bin', '.hevc' } | Sort-Object Name
foreach ($stream in $streams) {
  $ours = Join-Path $tmp 'ours.yuv'; $ref = Join-Path $tmp 'ref.yuv'
  Remove-Item -Force -ErrorAction SilentlyContinue $ours, $ref
  $text = (& $dec $stream.FullName $ours 2>&1 | ForEach-Object { [string]$_ }) -join "`n"
  $code = $LASTEXITCODE
  $detail = ''
  if ($noOracle.ContainsKey($stream.Name)) {
    $wanted = $noOracle[$stream.Name]
    if ($wanted -eq '') { $ok = $code -eq 0 } else { $ok = $code -ne 0 -and $text.Contains($wanted) }
    $detail = 'no reference decode'
  } elseif ($code -ne 0) {
    $ok = $false; $detail = $text
  } else {
    & $ff -nostdin -v error -y -i $stream.FullName -map 0:v:0 -fps_mode passthrough -f rawvideo $ref 2>&1 | Out-Null
    $ok = (Test-Path $ours) -and (Test-Path $ref) -and (Get-Item $ref).Length -gt 0 -and
      (Get-FileHash $ours).Hash -eq (Get-FileHash $ref).Hash
    if (-not $ok) { $detail = 'output differs from FFmpeg' }
  }
  if ($ok) { $pass++; Write-Output ('PASS {0} {1}' -f $stream.Name, $detail) }
  else { $fail++; Write-Output ('FAIL {0} :: {1}' -f $stream.Name, $detail) }
}
Remove-Item -Recurse -Force $tmp
Write-Output ('pass={0} fail={1}' -f $pass, $fail)
if ($streams.Count -eq 0) { Write-Output 'no streams found'; exit 1 }
exit $fail
