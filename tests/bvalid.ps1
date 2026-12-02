$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec265 = Join-Path $root '.tools\build-de265\dec265\dec265.exe'
$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$probe = Join-Path $root 'target\release\ocprobe.exe'
$mk = Join-Path $root 'tests\clips\_reg'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$names = @('bpyramid','bdeep','buni','b10','bodd','bctb16','bctb64','bwp','bamp','bmix','bqp')
$pass=0; $fail=0
foreach ($n in $names) {
  $mp4 = Join-Path $root ('tests\clips\' + $n + '.mp4')
  $hevc = Join-Path $mk ($n + '.hevc')
  $ref = Join-Path $mk ($n + '.ref.yuv')
  $oc = Join-Path $mk ($n + '.oc.yuv')
  & $ff -y -loglevel error -i $mp4 -c copy -bsf:v hevc_mp4toannexb -f hevc $hevc 2>$null
  $null = & $dec265 -t 0 -o $ref $hevc 2>&1 | Out-String
  $null = & $ocdec $mp4 $oc 2>&1 | Out-String
  $pr = & $probe $mp4 2>&1 | Out-String
  $bd = 8; if ($pr -match 'bit depth\s+luma (\d+)') { $bd = [int]$Matches[1] }
  $w=0;$h=0; if ($pr -match 'cropped size\s+(\d+)x(\d+)') { $w=[int]$Matches[1]; $h=[int]$Matches[2] }
  $rl = (Get-Item $ref).Length; $ol = (Get-Item $oc).Length
  $out = & $diff $ref $oc $bd $w $h 2>&1 | Out-String
  $first = ($out -split "`n")[0].Trim()
  if (($rl -eq $ol) -and ($first -match 'differing 0 ')) { $pass++; Write-Output ('PASS {0,-10} {1}' -f $n, $first) }
  else { $fail++; Write-Output ('FAIL {0,-10} ref={1} oc={2} :: {3}' -f $n, $rl, $ol, $first) }
}
Write-Output ('--- pass {0} fail {1}' -f $pass, $fail)