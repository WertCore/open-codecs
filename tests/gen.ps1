$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ffmpeg = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec265 = Join-Path $root '.tools\build-de265\dec265\dec265.exe'
$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$mk = Join-Path $root 'tests\clips\_reg'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
foreach ($f in Get-ChildItem (Join-Path $root 'tests\clips\*.mp4')) {
  $name = $f.BaseName
  $hevc = Join-Path $mk ($name + '.hevc')
  $ref = Join-Path $mk ($name + '.ref.yuv')
  $oc = Join-Path $mk ($name + '.oc.yuv')
  & $ffmpeg -y -loglevel error -i $f.FullName -c copy -bsf:v hevc_mp4toannexb -f hevc $hevc 2>$null
  $null = & $dec265 -t 0 -f 6 -o $ref $hevc 2>&1 | Out-String
  $null = & $ocdec $f.FullName $oc --frames 6 2>&1 | Out-String
  $rl = 0; if (Test-Path $ref) { $rl = (Get-Item $ref).Length }
  $ol = 0; if (Test-Path $oc) { $ol = (Get-Item $oc).Length }
  Write-Output ('{0} {1} {2}' -f $name, $rl, $ol)
}