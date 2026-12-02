$ErrorActionPreference='Continue'
$root = Split-Path -Parent $PSScriptRoot
$ff = Join-Path $root '.tools\ff\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
$clips = Join-Path $root 'tests\clips'
$jobs = @(
  @{ n='bpyramid'; s='testsrc2=size=128x96:rate=25:duration=0.4'; p='bframes=3:b-pyramid=1:ref=4:keyint=12:log-level=error'; pf='yuv420p' },
  @{ n='bdeep';    s='testsrc2=size=128x96:rate=25:duration=0.4'; p='bframes=5:b-pyramid=1:ref=6:keyint=16:log-level=error'; pf='yuv420p' },
  @{ n='buni';     s='testsrc2=size=128x96:rate=25:duration=0.4'; p='bframes=3:b-pyramid=0:ref=4:keyint=12:log-level=error'; pf='yuv420p' },
  @{ n='b10';      s='testsrc2=size=128x96:rate=25:duration=0.4'; p='bframes=3:b-pyramid=1:keyint=12:log-level=error'; pf='yuv420p10le' },
  @{ n='bodd';     s='testsrc2=size=100x76:rate=25:duration=0.4'; p='bframes=3:keyint=12:log-level=error'; pf='yuv420p' },
  @{ n='bctb16';   s='testsrc2=size=128x96:rate=25:duration=0.4'; p='ctu=16:bframes=3:keyint=12:log-level=error'; pf='yuv420p' },
  @{ n='bctb64';   s='testsrc2=size=192x128:rate=25:duration=0.4'; p='ctu=64:bframes=3:keyint=12:log-level=error'; pf='yuv420p' },
  @{ n='bwp';      s='testsrc2=size=128x96:rate=25:duration=0.4'; p='bframes=3:weightp=2:keyint=12:log-level=error'; pf='yuv420p' },
  @{ n='bamp';     s='testsrc2=size=128x96:rate=25:duration=0.4'; p='bframes=3:amp=1:keyint=12:log-level=error'; pf='yuv420p' },
  @{ n='bmix';     s='testsrc2=size=160x120:rate=25:duration=0.4,noise=alls=12:allf=t'; p='bframes=3:b-pyramid=1:keyint=12:log-level=error'; pf='yuv420p' },
  @{ n='bqp';      s='testsrc2=size=128x96:rate=25:duration=0.4'; p='bframes=4:qp=40:keyint=12:log-level=error'; pf='yuv420p' }
)
foreach ($j in $jobs) {
  $out = Join-Path $clips ($j.n + '.mp4')
  & $ff -y -loglevel error -f lavfi -i $j.s -c:v libx265 -x265-params $j.p -pix_fmt $j.pf $out 2>$null
  if (Test-Path $out) { Write-Output ('made ' + $j.n) } else { Write-Output ('FAILED ' + $j.n) }
}