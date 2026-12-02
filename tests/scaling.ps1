# Scaling list conformance: patch real streams so that their SPS or their PPS
# carries scaling_list_data(), then require a pixel exact match against
# libde265 for every list mode.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$dec265 = Join-Path $root '.tools\build-de265\dec265\dec265.exe'
$ocdec = Join-Path $root 'target\release\ocdecode.exe'
$ocprobe = Join-Path $root 'target\release\ocprobe.exe'
$ocann = Join-Path $root 'target\release\ocannexb.exe'
$slpatch = Join-Path $root 'target\release\ocslpatch.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$mk = Join-Path $root 'tests\clips\_sl'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0
function First($text) { (($text -split "`n")[0]).Trim() }
foreach ($name in @('bmix','h128','bctb64','b10')) {
  $src = Join-Path $root ('tests\clips\' + $name + '.mp4')
  if (!(Test-Path $src)) { Write-Output ('SKIP ' + $name); continue }
  $hevc = Join-Path $mk ($name + '.hevc')
  & $ocann $src $hevc 2>$null
  $probe = & $ocprobe $src 2>&1 | Out-String
  $bd = 8; if ($probe -match 'bit depth\s+luma (\d+)') { $bd = [int]$Matches[1] }
  $w = 0; $h = 0
  if ($probe -match 'cropped size\s+(\d+)x(\d+)') { $w = [int]$Matches[1]; $h = [int]$Matches[2] }
  $orig = Join-Path $mk ($name + '.orig.yuv')
  $null = & $dec265 -t 0 -f 6 -o $orig $hevc 2>&1 | Out-String
  foreach ($target in @('sps','pps')) {
    foreach ($mode in @('explicit','default','mixed','noop')) {
      $tag = $name + '_' + $target + '_' + $mode
      $patched = Join-Path $mk ($tag + '.hevc')
      $ref = Join-Path $mk ($tag + '.ref.yuv')
      $oc = Join-Path $mk ($tag + '.oc.yuv')
      $null = & $slpatch $hevc $patched $mode $target 2>&1 | Out-String
      if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: patch failed' -f $tag); continue }
      $null = & $dec265 -t 0 -f 6 -o $ref $patched 2>&1 | Out-String
      if ($LASTEXITCODE -ne 0) { $fail++; Write-Output ('FAIL {0} :: dec265 rejected the patched stream' -f $tag); continue }
      $null = & $ocdec $patched $oc --frames 6 2>&1 | Out-String
      $same = First (& $diff $ref $oc $bd $w $h 6 2>&1 | Out-String)
      # The strongly non flat lists must really change the picture, so that a
      # silently ignored scaling list cannot pass the comparison above.
      $changed = $true
      if ($mode -eq 'explicit') {
        $moved = First (& $diff $orig $ref $bd $w $h 6 2>&1 | Out-String)
        $changed = $moved -notmatch 'differing 0 '
      }
      if ($same -match 'differing 0 ' -and $changed) {
        $pass++
        Write-Output ('PASS {0,-20} bd{1} {2}x{3}' -f $tag, $bd, $w, $h)
      } else {
        $fail++
        Write-Output ('FAIL {0,-20} bd{1} {2}x{3} :: {4} changed={5}' -f $tag, $bd, $w, $h, $same, $changed)
      }
    }
  }
}
Write-Output ('--- pass {0} fail {1}' -f $pass, $fail)
