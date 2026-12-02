# Decode a clip with ocdecode and play the result in VLC.
#
# Our decoder writes an uncompressed AVI, so the player needs no codec
# support at all - which matters because the local VLC is 0.8.6 and cannot
# read raw YUV planes.
#
#   .\preview.ps1 -Source "F:\clip.mp4" -Frames 120 -Size 1280x720 -Fps 10
#
# Fps is the playback rate of the preview.  The source is 59.94 fps, so a
# small value gives slow motion, which makes it easier to check that the
# decode is correct.
param(
    [string]$Source = "F:\StudyMaterial\drvr-nerds-reward-7k_180_LR.mp4",
    [int]$Frames = 40,
    [string]$Size = "1280x720",
    [double]$Fps = 10,
    [switch]$NoPlay
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dec = Join-Path $root 'target\release\ocdecode.exe'
$vlc = 'C:\Program Files (x86)\VideoLAN\VLC\vlc.exe'
$scratch = Join-Path $root '.scratch'
New-Item -ItemType Directory -Force -Path $scratch | Out-Null
$out = Join-Path $scratch 'preview.avi'

if (-not (Test-Path $dec)) { throw "build first: cargo build --release" }

Write-Output ("decoding {0} frames at {1} ..." -f $Frames, $Size)
& $dec $Source $out --frames $Frames --preview $Size --fps $Fps --stats

$size = (Get-Item $out).Length
Write-Output ("wrote {0} ({1:N1} MiB)" -f $out, ($size / 1MB))

if (-not $NoPlay) {
    if (Test-Path $vlc) {
        Start-Process -FilePath $vlc -ArgumentList @($out)
    } else {
        Write-Output "VLC not found at $vlc"
    }
}
