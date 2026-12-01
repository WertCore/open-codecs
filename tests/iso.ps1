$ErrorActionPreference='Continue'
$root='E:\open-codecs'
$ff=Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$dec=Join-Path $root '.tools\build-de265\dec265\dec265.exe'
$oc=Join-Path $root 'target\release\ocdecode.exe'
$mk=Join-Path $root 'tests\clips\_reg'
$variants = @{
  'vA' = 'ref=1:bframes=0:weightp=0';
  'vB' = 'ref=3:bframes=0:weightp=0';
  'vC' = 'ref=1:bframes=0:weightp=1';
  'vD' = 'ref=3:bframes=0:weightp=1';
  'vE' = 'ref=3:bframes=0:weightp=1:temporal-mvp=0';
  'vF' = 'ref=3:bframes=3:weightp=1';
}
foreach ($k in $variants.Keys) {
  $mp4 = Join-Path $mk ($k + '.mp4')
  $hevc = Join-Path $mk ($k + '.hevc')
  $p = $variants[$k]
  & $ff -y -loglevel error -f lavfi -i 'testsrc2=size=128x96:rate=25:duration=0.48' -c:v libx265 -x265-params ($p + ':keyint=12:min-keyint=12') -pix_fmt yuv420p $mp4
  & $ff -y -loglevel error -i $mp4 -c copy -bsf:v hevc_mp4toannexb -f hevc $hevc
  $ref = Join-Path $mk ($k + '.ref.yuv'); $out = Join-Path $mk ($k + '.oc.yuv')
  & $dec -t 0 -f 12 -o $ref $hevc 2>$null | Out-Null
  & $oc $mp4 $out --frames 12 2>$null | Out-Null
  Write-Output ('{0} {1} ref={2} ours={3}' -f $k, $p, (Get-Item $ref).Length, (Get-Item $out).Length)
}