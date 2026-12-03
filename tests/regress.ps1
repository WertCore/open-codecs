# Regression suite: every clip in tests\clips is decoded by our decoder and by
# libde265, and the two outputs must match sample for sample. The conversion
# to Annex-B uses our own demuxer, so the only external tool is the oracle.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$dec265 = Join-Path $root '.tools\build-de265\dec265\dec265.exe'
$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$ocprobe = Join-Path $root 'target\release\ocprobe.exe'
$ocann = Join-Path $root 'target\release\ocannexb.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$mk = Join-Path $root 'tests\clips\_reg'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0
foreach ($f in Get-ChildItem (Join-Path $root 'tests\clips\*.mp4') | Sort-Object Name) {
  $name = $f.BaseName
  $hevc = Join-Path $mk ($name + '.hevc')
  $ref = Join-Path $mk ($name + '.ref.yuv')
$oc = Join-Path $mk ($name + '.oc.yuv')
$probe = & $ocprobe $f.FullName 2>&1 | Out-String
$bd = 8
if ($probe -match 'bit depth\s+luma (\d+)') { $bd = [int]$Matches[1] }
else { Write-Output ('SKIP {0} (not HEVC)' -f $name); continue }
& $ocann $f.FullName $hevc 2>$null
$null = & $dec265 -t 0 -f 6 -o $ref $hevc 2>&1 | Out-String
$null = & $ocdec $f.FullName $oc --frames 6 2>&1 | Out-String
$w = 0; $h = 0
if ($probe -match 'cropped size\s+(\d+)x(\d+)') { $w = [int]$Matches[1]; $h = [int]$Matches[2] }
  $out = & $diff $ref $oc $bd $w $h 6 2>&1 | Out-String
  $first = ($out -split "`n")[0].Trim()
  if ($first -match 'differing 0 ') { $pass++; Write-Output ('PASS {0,-14} bd{1} {2}x{3}' -f $name, $bd, $w, $h) }
  else { $fail++; Write-Output ('FAIL {0,-14} bd{1} {2}x{3} :: {4}' -f $name, $bd, $w, $h, $first) }
}
Write-Output ('--- pass {0} fail {1}' -f $pass, $fail)
