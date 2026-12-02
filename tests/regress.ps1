$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ffmpeg = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec265 = Join-Path $root '.tools\build-de265\dec265\dec265.exe'
$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$ocprobe = Join-Path $root 'target\release\ocprobe.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$mk = Join-Path $root 'tests\clips\_reg'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0
foreach ($f in Get-ChildItem (Join-Path $root 'tests\clips\*.mp4') | Sort-Object Name) {
  $name = $f.BaseName
  $hevc = Join-Path $mk ($name + '.hevc')
  $ref = Join-Path $mk ($name + '.ref.yuv')
  $oc = Join-Path $mk ($name + '.oc.yuv')
  & $ffmpeg -y -loglevel error -i $f.FullName -c copy -bsf:v hevc_mp4toannexb -f hevc $hevc 2>$null
  $null = & $dec265 -t 0 -f 6 -o $ref $hevc 2>&1 | Out-String
  $null = & $ocdec $f.FullName $oc --frames 6 2>&1 | Out-String
  $probe = & $ocprobe $f.FullName 2>&1 | Out-String
  $bd = 8; if ($probe -match 'bit depth\s+luma (\d+)') { $bd = [int]$Matches[1] }
  $w = 0; $h = 0
  if ($probe -match 'cropped size\s+(\d+)x(\d+)') { $w = [int]$Matches[1]; $h = [int]$Matches[2] }
  $out = & $diff $ref $oc $bd $w $h 6 2>&1 | Out-String
  $first = ($out -split "`n")[0].Trim()
  if ($first -match 'differing 0 ') { $pass++; Write-Output ('PASS {0,-14} bd{1} {2}x{3}' -f $name, $bd, $w, $h) }
  else { $fail++; Write-Output ('FAIL {0,-14} bd{1} {2}x{3} :: {4}' -f $name, $bd, $w, $h, $first) }
}
Write-Output ('--- pass {0} fail {1}' -f $pass, $fail)