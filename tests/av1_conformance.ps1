# AV1 decoder checks: ocav1decode vs FFmpeg (libdav1d) on the libaom test
# vectors. Every output byte must match.
#
# The vectors are not committed. They are public files at
#   https://storage.googleapis.com/aom-test-data/<name>
# and -Fetch downloads the ones listed here into tests\clips\av1. Set
# $env:AV1_VECTOR_DIR to use another directory. FFmpeg is looked up under
# .tools\ff\*\bin\ffmpeg.exe, then on the PATH; it unwraps the IVF and
# Matroska files into OBU streams and is the reference decoder.
param([switch]$Fetch)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$dec = Join-Path $root 'target\release\ocav1decode.exe'
if (-not (Test-Path $dec)) { Write-Output 'SKIP ocav1decode not built (cargo build --release -p oc-cli)'; exit 0 }
$ff = Get-ChildItem -Path (Join-Path $root '.tools\ff\*\bin\ffmpeg.exe') -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
if (-not $ff) { $ff = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source }
if (-not $ff) { Write-Output 'SKIP no ffmpeg to compare with'; exit 0 }

$dir = $env:AV1_VECTOR_DIR
if (-not $dir) { $dir = Join-Path $root 'tests\clips\av1' }
$names = @()
foreach ($w in 16, 18, 32, 34, 64, 66) { foreach ($h in 16, 18, 32, 34, 64, 66) { $names += "av1-1-b8-01-size-${w}x${h}.ivf" } }
foreach ($s in '196x196', '198x202', '200x208', '202x210', '208x226', '210x196', '224x200', '226x198') { $names += "av1-1-b8-01-size-$s.ivf" }
$names += 'av1-1-b8-02-allintra.ivf', 'av1-1-b8-03-sizeup.mkv', 'av1-1-b8-03-sizedown.mkv', 'av1-1-b8-05-mv.ivf',
  'av1-1-b8-06-mfmv.ivf', 'av1-1-b8-22-svc-L1T2.ivf', 'av1-1-b8-22-svc-L2T1.ivf', 'av1-1-b8-22-svc-L2T2.ivf',
  'av1-1-b8-23-film_grain-50.ivf', 'av1-1-b10-23-film_grain-50.ivf'

if ($Fetch) {
  $null = New-Item -ItemType Directory -Force $dir
  foreach ($name in $names) {
    $path = Join-Path $dir $name
    if (-not (Test-Path $path)) { Invoke-WebRequest "https://storage.googleapis.com/aom-test-data/$name" -OutFile $path -UseBasicParsing }
  }
}

if (-not (Test-Path $dir)) { Write-Output ('SKIP vectors not found in {0} (-Fetch downloads them)' -f $dir); exit 0 }

$work = Join-Path $root '.scratch\av1conf'
$null = New-Item -ItemType Directory -Force $work
$obu = Join-Path $work 'in.obu'; $ours = Join-Path $work 'ours.yuv'; $ref = Join-Path $work 'ref.yuv'
$pass = 0; $fail = 0; $skip = 0
foreach ($name in $names) {
  $path = Join-Path $dir $name
  if (-not (Test-Path $path)) { $skip++; Write-Output "MISSING $name"; continue }
  Remove-Item $obu, $ours, $ref -ErrorAction SilentlyContinue
  & $ff -nostdin -v error -y -i $path -c copy -f obu $obu
  # Frames of a stream that changes size must keep their own size.
  & $ff -nostdin -v error -y -i $path -noautoscale -fps_mode passthrough -f rawvideo $ref
  $text = & $dec $obu $ours 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: {1}' -f $name, $text.Trim()); continue }
  if (-not (Test-Path $ref) -or (Get-Item $ref).Length -eq 0) { $fail++; Write-Output "FAIL $name :: no reference output"; continue }
  if ((Get-FileHash $ours).Hash -eq (Get-FileHash $ref).Hash) { $pass++ } else { $fail++; Write-Output "FAIL $name :: output differs" }
}
Remove-Item $obu, $ours, $ref -ErrorAction SilentlyContinue
Write-Output ('{0} passed, {1} failed, {2} not found under {3}' -f $pass, $fail, $skip, $dir)
# A run that leaves out vectors must not look like one that passed.
if ($fail -gt 0 -or $skip -gt 0) { exit 1 }
