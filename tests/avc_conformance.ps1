# ITU-T H.264.1 conformance streams through ocavcdecode.
#
# Uses the conformance bitstreams as mirrored by FFmpeg's FATE suite
# (https://fate-suite.ffmpeg.org/h264-conformance/, including FRext/).
# Download that directory to tests\clips\h264-conformance first, or pass
# its location as the first argument. Bitstreams only; no reference code.
#
# Every stream ocavcdecode accepts must match FFmpeg's decode with zero
# differing samples. Every stream it rejects must be one listed below
# and must fail naming that feature. Anything else - a listed stream
# that now decodes, or an unlisted stream that is rejected - fails, so
# the table has to be updated together with the decoder.
#
# Second oracle, optional: pass -jm <directory> holding the ITU packages
# (https://www.itu.int/wftp3/av-arch/jvt-site/draft_conformance/), each
# extracted into its own subdirectory. A decoded stream whose bitstream is
# byte-identical to one in a package is then also compared with the JM
# reference YUV beside it. Without -jm only FFmpeg is checked, and the
# summary says so.
#
# Measured: 101 streams bit-exact against FFmpeg, 94 rejected by name.
# By the -jm rule 93 of the 101 match a JM reference YUV and none differs.
# The two 4:0:0 streams (HPCAMOLQ, HPCVMOLQ) match in luma, but JM writes
# neutral chroma planes too, so they are listed as having no reference
# here. The other six have no package with a byte-identical bitstream.
param([string]$dir = '', [string]$jm = '')
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
if ($dir -eq '') { $dir = Join-Path $root 'tests\clips\h264-conformance' }
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$probe = Join-Path (Split-Path $ff) 'ffprobe.exe'
$dec = Join-Path $root 'target\release\ocavcdecode.exe'
$diff = Join-Path $root 'target\release\ocyuvdiff.exe'
$tmp = Join-Path $root 'tests\clips\_avc_conformance'
foreach ($tool in @($ff, $probe, $dec, $diff)) {
  if (-not (Test-Path $tool)) { Write-Output ('SKIP {0} not found' -f $tool); exit 0 }
}
if (-not (Test-Path $dir)) { Write-Output ('SKIP conformance streams not found in {0}' -f $dir); exit 0 }
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
function First($text) { (($text -split "`n")[0]).Trim() }
# Run ocavcdecode; $LASTEXITCODE is its exit code. Each output line is
# turned into plain text: Windows PowerShell wraps stderr lines in error
# records, and formatting those breaks long messages over several lines.
function Invoke-Decoder($in, $yuv) { (& $dec $in $yuv 2>&1 | ForEach-Object { [string]$_ }) -join "`n" }

# Bitstream hash -> the package directory it came from.
$packages = @{}
if ($jm -ne '') {
  if (-not (Test-Path $jm)) { Write-Output ('FAIL JM packages not found in {0}' -f $jm); exit 1 }
  foreach ($f in (Get-ChildItem -Path $jm -Recurse -File | Where-Object { $_.Extension -notmatch '^\.(yuv|zip|txt|doc|pdf)$' })) {
    $packages[(Get-FileHash -Algorithm SHA256 -Path $f.FullName).Hash] = $f.DirectoryName
  }
}
# Compare $oc with the reference YUV of the package the bitstream is from:
# 'exact', 'none' (no package, or no file of that size in it) or 'differs'.
function Compare-JM($stream, $oc) {
  $package = $packages[(Get-FileHash -Algorithm SHA256 -Path $stream).Hash]
  if (-not $package) { return 'none' }
  $size = (Get-Item $oc).Length
  $refs = @(Get-ChildItem -Path $package -File | Where-Object { $_.Length -eq $size })
  if ($refs.Count -eq 0) { return 'none' }
  $hash = (Get-FileHash -Algorithm SHA256 -Path $oc).Hash
  foreach ($r in $refs) { if ((Get-FileHash -Algorithm SHA256 -Path $r.FullName).Hash -eq $hash) { return 'exact' } }
  return 'differs'
}

# Streams that use a feature oc-avc rejects, with the feature it names.
$rejected = @{
  'CABREF3_Sand_D.264' = 'field pictures'
  'CAFI1_SVA_C.264' = 'field pictures'
  'CAMA1_Sony_C.jsv' = 'MBAFF frames'
  'CAMA1_TOSHIBA_B.264' = 'MBAFF frames'
  'cama1_vtc_c.avc' = 'field pictures'
  'cama2_vtc_b.avc' = 'field pictures'
  'CAMA3_Sand_E.264' = 'MBAFF frames'
  'cama3_vtc_b.avc' = 'field pictures'
  'CAMACI3_Sony_C.jsv' = 'MBAFF frames'
  'CAMANL1_TOSHIBA_B.264' = 'MBAFF frames'
  'CAMANL2_TOSHIBA_B.264' = 'MBAFF frames'
  'CAMANL3_Sand_E.264' = 'MBAFF frames'
  'CAMASL3_Sony_B.jsv' = 'MBAFF frames'
  'camp_mot_fld0_full.26l' = 'field pictures'
  'camp_mot_mbaff0_full.26l' = 'MBAFF frames'
  'CAMP_MOT_MBAFF_L30.26l' = 'MBAFF frames'
  'CAMP_MOT_MBAFF_L31.26l' = 'MBAFF frames'
  'camp_mot_picaff0_full.26l' = 'field pictures'
  'CANLMA2_Sony_C.jsv' = 'MBAFF frames'
  'CANLMA3_Sony_C.jsv' = 'MBAFF frames'
  'CAPA1_TOSHIBA_B.264' = 'field pictures'
  'CAPAMA3_Sand_F.264' = 'MBAFF frames'
  'CVCANLMA2_Sony_C.jsv' = 'MBAFF frames'
  'CVFI1_Sony_D.jsv' = 'field pictures'
  'CVFI1_SVA_C.264' = 'field pictures'
  'CVFI2_Sony_H.jsv' = 'field pictures'
  'CVFI2_SVA_C.264' = 'field pictures'
  'CVMA1_Sony_D.jsv' = 'MBAFF frames'
  'CVMA1_TOSHIBA_B.264' = 'MBAFF frames'
  'CVMANL1_TOSHIBA_B.264' = 'MBAFF frames'
  'CVMANL2_TOSHIBA_B.264' = 'MBAFF frames'
  'CVMAPAQP3_Sony_E.jsv' = 'field pictures'
  'CVMAQP2_Sony_G.jsv' = 'MBAFF frames'
  'CVMAQP3_Sony_D.jsv' = 'MBAFF frames'
  'cvmp_mot_fld0_full_B.26l' = 'field pictures'
  'CVMP_MOT_FLD_L30_B.26l' = 'field pictures'
  'CVMP_MOT_FRM_L31_B.26l' = 'field pictures'
  'cvmp_mot_mbaff0_full_B.26l' = 'MBAFF frames'
  'cvmp_mot_picaff0_full_B.26l' = 'field pictures'
  'CVNLFI1_Sony_C.jsv' = 'field pictures'
  'CVNLFI2_Sony_H.jsv' = 'field pictures'
  'CVPA1_TOSHIBA_B.264' = 'field pictures'
  'FI1_Sony_E.jsv' = 'field pictures'
  'FM1_BT_B.h264' = 'FMO slice groups'
  'FM1_FT_E.264' = 'FMO slice groups'
  'FM2_SVA_B.264' = 'FMO slice groups'
  'FM2_SVA_C.264' = 'FMO slice groups'
  'freh10.264' = 'field pictures'
  'freh11.264' = 'field pictures'
  'freh4.264' = 'field pictures'
  'freh5.264' = 'MBAFF frames'
  'freh6.264' = 'field pictures'
  'Freh7_B.264' = 'field pictures'
  'FREXT01_JVC_D.264' = 'MBAFF frames'
  'FREXT02_JVC_C.264' = 'MBAFF frames'
  'FRExt2_Panasonic.avc' = 'field pictures'
  'FRExt4_Panasonic.avc' = 'MBAFF frames'
  'HCAFF1_HHI.264' = 'field pictures'
  'HCAMFF1_HHI.264' = 'MBAFF frames'
  'Hi422FR10_SONY_B.264' = '4:2:2'
  'Hi422FR13_SONY_B.264' = '4:2:2'
  'Hi422FR1_SONY_A.jsv' = '4:2:2'
  'Hi422FR6_SONY_A.jsv' = '4:2:2'
  'HPCAFL_BRCM_C.264' = 'field pictures'
  'HPCAFLNL_BRCM_C.264' = 'field pictures'
  'HPCAMAPALQ_BRCM_B.264' = 'MBAFF frames'
  'HPCVFL_BRCM_A.264' = 'field pictures'
  'HPCVFLNL_BRCM_A.264' = 'field pictures'
  'MR6_BT_B.h264' = 'field pictures'
  'MR7_BT_B.h264' = 'field pictures'
  'MR8_BT_B.h264' = 'field pictures'
  'MR9_BT_B.h264' = 'MBAFF frames'
  'PPH10I1_Panasonic_A.264' = 'bit depth != 8'
  'PPH10I2_Panasonic_A.264' = 'bit depth != 8'
  'PPH10I3_Panasonic_A.264' = 'bit depth != 8'
  'PPH10I4_Panasonic_A.264' = 'bit depth != 8'
  'PPH10I5_Panasonic_A.264' = 'bit depth != 8'
  'PPH10I6_Panasonic_A.264' = 'MBAFF frames'
  'PPH10I7_Panasonic_A.264' = 'MBAFF frames'
  'PPH422I1_Panasonic_A.264' = '4:2:2'
  'PPH422I2_Panasonic_A.264' = '4:2:2'
  'PPH422I3_Panasonic_A.264' = '4:2:2'
  'PPH422I4_Panasonic_A.264' = '4:2:2'
  'PPH422I5_Panasonic_A.264' = '4:2:2'
  'PPH422I6_Panasonic_A.264' = 'MBAFF frames'
  'PPH422I7_Panasonic_A.264' = 'MBAFF frames'
  'Sharp_MP_Field_1_B.jvt' = 'field pictures'
  'Sharp_MP_Field_2_B.jvt' = 'field pictures'
  'Sharp_MP_Field_3_B.jvt' = 'field pictures'
  'Sharp_MP_PAFF_1r2.jvt' = 'field pictures'
  'Sharp_MP_PAFF_2.jvt' = 'field pictures'
  'slice2_field_aurora4.264' = 'field pictures'
  'sp1_bt_a.h264' = 'SP slices'
  'sp2_bt_b.h264' = 'SP slices'
}

$pass = 0; $fail = 0; $exact = 0; $named = 0; $jmExact = 0
$streams = Get-ChildItem -Path $dir -Recurse -File | Where-Object { $_.Name -ne 'md5sum' }
foreach ($s in $streams) {
  $name = $s.Name
  $oc = Join-Path $tmp 'oc.yuv'
  $ref = Join-Path $tmp 'ref.yuv'
  Remove-Item -ErrorAction SilentlyContinue $oc, $ref
  $out = Invoke-Decoder $s.FullName $oc
  $ok = $LASTEXITCODE -eq 0
  if ($rejected.ContainsKey($name)) {
    $needle = $rejected[$name]
    if (-not $ok -and $out -match [regex]::Escape($needle)) { $pass++; $named++ }
    elseif ($ok) { $fail++; Write-Output ('FAIL {0} :: now decodes; compare it and drop it from the rejection table' -f $name) }
    else { $fail++; Write-Output ('FAIL {0} :: expected rejection [{1}], got: {2}' -f $name, $needle, (First $out)) }
    continue
  }
  if (-not $ok) { $fail++; Write-Output ('FAIL {0} :: ocavcdecode failed: {1}' -f $name, (First $out)); continue }
  $dims = (& $probe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 -f h264 $s.FullName | Out-String).Trim() -split ','
  $w = [int]$dims[0]; $h = [int]$dims[1]
  # passthrough: pic_struct SEI must not make FFmpeg repeat frames.
  & $ff -hide_banner -loglevel error -y -f h264 -i $s.FullName -fps_mode passthrough -f rawvideo -pix_fmt yuv420p $ref 2>$null
  if ((Get-Item $oc).Length -eq (Get-Item $ref).Length) {
    $frames = [int]((Get-Item $oc).Length / ($w * $h * 3 / 2))
    $same = First (& $diff $ref $oc 8 $w $h $frames 2>&1 | Out-String)
  } else {
    # 4:0:0: ocavcdecode writes luma only; take FFmpeg's Y plane as is
    # (a gray pixel-format conversion would rescale the range).
    & $ff -hide_banner -loglevel error -y -f h264 -i $s.FullName -fps_mode passthrough -vf extractplanes=y -f rawvideo -pix_fmt gray $ref 2>$null
    if ((Get-Item $oc).Length -ne (Get-Item $ref).Length) { $fail++; Write-Output ('FAIL {0} :: output size differs from FFmpeg' -f $name); continue }
    $same = First (& $diff $ref $oc 8 2>&1 | Out-String)
  }
  if (-not ($same -match 'differing 0 ')) { $fail++; Write-Output ('FAIL {0} :: {1}' -f $name, $same); continue }
  if ($jm -ne '') {
    $verdict = Compare-JM $s.FullName $oc
    if ($verdict -eq 'differs') { $fail++; Write-Output ('FAIL {0} :: matches FFmpeg but not the JM reference YUV' -f $name); continue }
    if ($verdict -eq 'exact') { $jmExact++ } else { Write-Output ('NOTE {0} :: no JM reference YUV for this bitstream' -f $name) }
  }
  $pass++; $exact++
}
Remove-Item -ErrorAction SilentlyContinue (Join-Path $tmp 'oc.yuv'), (Join-Path $tmp 'ref.yuv')
$second = if ($jm -ne '') { '{0} also match the JM reference YUV' -f $jmExact } else { 'JM reference YUV not checked, see -jm' }
Write-Output ('avc conformance: {0} bit-exact against FFmpeg ({1}), {2} rejected by name, {3} failed' -f $exact, $second, $named, $fail)
if ($fail -gt 0) { exit 1 }
