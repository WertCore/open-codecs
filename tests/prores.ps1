# Apple ProRes decoder conformance: ocproresdecode must parse the
# frame headers and slice tables of prores_ks oracle streams
# (Proxy/LT/Standard/HQ 4:2:2, 4444/4444XQ 4:4:4) and reconstruct
# samples bit-exactly (zero differing samples vs the FFmpeg
# prores decoder) on the solid-colour clips below, which exercise
# DC prediction, dequantisation with each profile's embedded
# matrices and quantiser, and reconstruction. Streams using
# unimplemented features (alpha planes, no embedded matrices)
# must be rejected by name with no output file written.
$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec = Join-Path $root 'target\release\ocproresdecode.exe'
$mk = Join-Path $root 'tests\clips\_prores'
New-Item -ItemType Directory -Force -Path $mk | Out-Null
$pass = 0; $fail = 0; $skip = 0
function First($text) { (($text -split "`n")[0]).Trim() }

if (-not (Test-Path $ff)) { Write-Output 'prores: SKIP ffmpeg not found'; exit 0 }
if (-not (Test-Path $dec)) { Write-Output 'prores: SKIP ocproresdecode not built'; exit 0 }

function Count-Differing($aPath, $bPath) {
  $a = [System.IO.File]::ReadAllBytes($aPath)
  $b = [System.IO.File]::ReadAllBytes($bPath)
  if ($a.Length -ne $b.Length) { return -1 }
  $diff = 0
  for ($i = 0; $i -lt $a.Length; $i += 2) {
    if ($a[$i] -ne $b[$i] -or $a[$i+1] -ne $b[$i+1]) { $diff++ }
  }
  return $diff
}

# Encode one solid oracle stream, decode it with FFmpeg (oracle)
# and with ocproresdecode, and require zero differing samples.
function Test-Pixel($name, $profile, $pixFmt) {
  $mov = Join-Path $mk ($name + '.mov')
  $oc = $mov + '.oc.yuv'
  $ref = $mov + '.ref.yuv'
  foreach ($p in @($oc, $ref)) { if (Test-Path $p) { Remove-Item $p } }
  & $ff -hide_banner -loglevel error -y -f lavfi -i 'color=c=white:size=64x48:rate=2:duration=1' -frames:v 1 -c:v prores_ks -profile:v $profile -pix_fmt $pixFmt $mov 2>$null | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $mov)) { $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return }
  $out = & $dec $mov $oc --frames 1 2>&1 | Out-String
  $code = $LASTEXITCODE
  if ($code -ne 0 -or -not (Test-Path $oc)) { $script:fail++; Write-Output ("FAIL {0} :: decode exit={1} out={2}" -f $name, $code, (First $out)); return }
  & $ff -hide_banner -loglevel error -y -i $mov -frames:v 1 -f rawvideo -pix_fmt $pixFmt $ref 2>$null | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ref)) { $script:fail++; Write-Output ("FAIL {0} :: oracle decode failed" -f $name); return }
  $diff = Count-Differing $oc $ref
  if ($diff -eq 0 -and $out -match '64x48' -and $out -match 'colour=') {
    $script:pass++; Write-Output ('PASS ' + $name + ' (differing=0)')
  } else {
    $script:fail++; Write-Output ("FAIL {0} :: differing={1} out={2}" -f $name, $diff, (First $out))
  }
}

# Encode one oracle stream and check the decoder rejects sample
# reconstruction by name (expected substring) with no output file.
function Test-Reject($name, $encArgs, $needle) {
  $mov = Join-Path $mk ($name + '.mov')
  $oc = $mov + '.oc.yuv'
  if (Test-Path $oc) { Remove-Item $oc }
  $encArgs2 = $encArgs -replace '%MOV%', $mov
  Invoke-Expression ("& `"$ff`" " + $encArgs2 + " 2>`$null") | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $mov)) { $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return }
  $out = & $dec $mov $oc --frames 1 2>&1 | Out-String
  $code = $LASTEXITCODE
  if ($code -ne 0 -and $out -match '64x48' -and $out -match [regex]::Escape($needle) -and -not (Test-Path $oc)) {
    $script:pass++; Write-Output ('PASS ' + $name + ' (rejected: ' + $needle + ')')
  } else {
    $script:fail++; Write-Output ('FAIL {0} :: exit={1} out={2}' -f $name, $code, (First $out))
  }
}

Test-Pixel 'solid_proxy'    'proxy'    'yuv422p10le'
Test-Pixel 'solid_lt'       'lt'       'yuv422p10le'
Test-Pixel 'solid_standard' 'standard' 'yuv422p10le'
Test-Pixel 'solid_hq'       'hq'       'yuv422p10le'
Test-Pixel 'solid_4444'     '4444'     'yuv444p10le'
Test-Pixel 'solid_4444xq'   '4444xq'   'yuv444p10le'

$src = "-hide_banner -loglevel error -y -f lavfi -i `"testsrc2=size=64x48:rate=2:duration=1`" -frames:v 2 -c:v prores_ks"
Test-Reject 'alpha4444'   "$src -profile:v 4444     -pix_fmt yuva444p10le -alpha_bits 16 `%MOV%" 'alpha'
Test-Reject 'alpha8'      "$src -profile:v 4444     -pix_fmt yuva444p10le -alpha_bits 8  `%MOV%" 'alpha'
Test-Reject 'nomatrices'  "$src -profile:v standard -pix_fmt yuv422p10le -quant_mat default `%MOV%" 'quantization matrices are not embedded'

# Regression for review 6311512242: frame byte 22 is colourPrimaries,
# not a bit-depth code. Patch it to 1 (BT.709) in every frame of a
# solid HQ oracle stream; the header must report colour=1,2,2 and
# the reconstructed samples must still match the oracle exactly
# (colour description does not affect reconstruction).
function Test-ColourPixel($name, $primaries) {
  $mov = Join-Path $mk ($name + '.mov')
  $oc = $mov + '.oc.yuv'
  $ref = $mov + '.ref.yuv'
  foreach ($p in @($oc, $ref)) { if (Test-Path $p) { Remove-Item $p } }
  & $ff -hide_banner -loglevel error -y -f lavfi -i 'color=c=white:size=64x48:rate=2:duration=1' -frames:v 1 -c:v prores_ks -profile:v hq -pix_fmt yuv422p10le $mov 2>$null | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $mov)) { $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return }
  $bytes = [System.IO.File]::ReadAllBytes($mov)
  for ($i = 4; $i -lt $bytes.Length - 3; $i++) {
    if ($bytes[$i] -eq 0x69 -and $bytes[$i+1] -eq 0x63 -and $bytes[$i+2] -eq 0x70 -and $bytes[$i+3] -eq 0x66) {
      $bytes[$i - 4 + 22] = $primaries
    }
  }
  [System.IO.File]::WriteAllBytes($mov, $bytes)
  $out = & $dec $mov $oc --frames 1 2>&1 | Out-String
  $code = $LASTEXITCODE
  & $ff -hide_banner -loglevel error -y -i $mov -frames:v 1 -f rawvideo -pix_fmt yuv422p10le $ref 2>$null | Out-Null
  $diff = -1
  if ($code -eq 0 -and (Test-Path $oc) -and (Test-Path $ref)) { $diff = Count-Differing $oc $ref }
  $needle = 'colour=' + $primaries + ',2,2'
  if ($diff -eq 0 -and $out -match [regex]::Escape($needle)) {
    $script:pass++; Write-Output ('PASS ' + $name + ' (differing=0, ' + $needle + ')')
  } else {
    $script:fail++; Write-Output ('FAIL {0} :: exit={1} differing={2} out={3}' -f $name, $code, $diff, (First $out))
  }
}
Test-ColourPixel 'colourbt709' 1
Test-ColourPixel 'colourbt2020' 9

Write-Output ("prores: {0} passed, {1} failed, {2} skipped" -f $pass, $fail, $skip)
if ($fail -gt 0) { exit 1 }
