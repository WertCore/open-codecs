# Apple ProRes parser conformance: ocproresdecode must parse the
# frame headers and slice tables of prores_ks oracle streams
# (Proxy/LT/Standard/HQ 4:2:2, 4444/4444XQ 4:4:4, with and without
# alpha) and must then reject sample reconstruction by name
# ("coefficient decoding is not yet implemented") rather than
# misdecoding. Streams written without embedded quantisation
# matrices (headerSize=20, -quant_mat default) must be rejected
# by name as well ("quantization matrices are not embedded").
# No bit-exact sample comparison is claimed yet: coefficient
# decoding (DC/AC VLC, dequantisation, IDCT) is pending.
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

# Encode one oracle stream and check the decoder parses its header
# (64x48 in the report) and rejects with the expected named error.
function Test-Reject($name, $encArgs, $needle) {
  $mov = Join-Path $mk ($name + '.mov')
  $oc = $mov + '.oc.yuv'
  if (Test-Path $oc) { Remove-Item $oc }
  $encArgs2 = $encArgs -replace '%MOV%', $mov
  Invoke-Expression ("& `"$ff`" " + $encArgs2 + " 2>`$null") | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $mov)) { $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return }
  $out = & $dec $mov $oc 2>&1 | Out-String
  $code = $LASTEXITCODE
  if ($code -ne 0 -and $out -match '64x48' -and $out -match [regex]::Escape($needle) -and -not (Test-Path $oc)) {
    $script:pass++; Write-Output ('PASS ' + $name + ' (rejected: ' + $needle + ')')
  } else {
    $script:fail++; Write-Output ('FAIL {0} :: exit={1} out={2}' -f $name, $code, (First $out))
  }
}

$src = "-hide_banner -loglevel error -y -f lavfi -i `"testsrc2=size=64x48:rate=2:duration=1`" -frames:v 2 -c:v prores_ks"
Test-Reject 'proxy422'    "$src -profile:v proxy    -pix_fmt yuv422p10le `%MOV%" 'coefficient decoding is not yet implemented'
Test-Reject 'lt422'       "$src -profile:v lt       -pix_fmt yuv422p10le `%MOV%" 'coefficient decoding is not yet implemented'
Test-Reject 'standard422' "$src -profile:v standard -pix_fmt yuv422p10le `%MOV%" 'coefficient decoding is not yet implemented'
Test-Reject 'hq422'       "$src -profile:v hq       -pix_fmt yuv422p10le `%MOV%" 'coefficient decoding is not yet implemented'
Test-Reject 'p4444_444'   "$src -profile:v 4444     -pix_fmt yuv444p10le  `%MOV%" 'coefficient decoding is not yet implemented'
Test-Reject 'p4444xq_444' "$src -profile:v 4444xq   -pix_fmt yuv444p10le  `%MOV%" 'coefficient decoding is not yet implemented'
Test-Reject 'alpha4444'   "$src -profile:v 4444     -pix_fmt yuva444p10le -alpha_bits 16 `%MOV%" 'coefficient decoding is not yet implemented'
Test-Reject 'alpha8'      "$src -profile:v 4444     -pix_fmt yuva444p10le -alpha_bits 8  `%MOV%" 'coefficient decoding is not yet implemented'
Test-Reject 'nomatrices'  "$src -profile:v standard -pix_fmt yuv422p10le -quant_mat default `%MOV%" 'quantization matrices are not embedded'

# Regression for review 6311512242: frame byte 22 is colourPrimaries,
# not a bit-depth code. Patch it to 1 (BT.709) in every frame of an
# HQ oracle stream; the header must still parse (colour=1,2,2 in the
# report) and only then fail at the coefficient stage.
function Test-RejectColour($name, $primaries) {
  $mov = Join-Path $mk ($name + '.mov')
  $oc = $mov + '.oc.yuv'
  if (Test-Path $oc) { Remove-Item $oc }
  $enc = "$src -profile:v hq -pix_fmt yuv422p10le " + $mov
  Invoke-Expression ("& `"$ff`" " + $enc + " 2>`$null") | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $mov)) { $script:fail++; Write-Output ("FAIL {0} :: encode failed" -f $name); return }
  $bytes = [System.IO.File]::ReadAllBytes($mov)
  for ($i = 4; $i -lt $bytes.Length - 3; $i++) {
    if ($bytes[$i] -eq 0x69 -and $bytes[$i+1] -eq 0x63 -and $bytes[$i+2] -eq 0x70 -and $bytes[$i+3] -eq 0x66) {
      $bytes[$i - 4 + 22] = $primaries
    }
  }
  [System.IO.File]::WriteAllBytes($mov, $bytes)
  $out = & $dec $mov $oc 2>&1 | Out-String
  $code = $LASTEXITCODE
  $needle = 'coefficient decoding is not yet implemented'
  if ($code -ne 0 -and $out -match '64x48' -and $out -match [regex]::Escape($needle) -and -not (Test-Path $oc)) {
    $script:pass++; Write-Output ('PASS ' + $name + ' (rejected: ' + $needle + ')')
  } else {
    $script:fail++; Write-Output ('FAIL {0} :: exit={1} out={2}' -f $name, $code, (First $out))
  }
}
Test-RejectColour 'colourbt709' 1
Test-RejectColour 'colourbt2020' 9

Write-Output ("prores: {0} passed, {1} failed, {2} skipped" -f $pass, $fail, $skip)
if ($fail -gt 0) { exit 1 }
