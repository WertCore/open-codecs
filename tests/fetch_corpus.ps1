# tests/fetch_corpus.ps1 - download a media corpus for the regression run.
#
# Populates .scratch/corpus with:
#   heic/  - every .heic/.heif in strukturag/libheif tests/data plus example.heic
#   aac/   - real AAC-ADTS files from samples.ffmpeg.org (FATE)
#   wav/   - a couple of real WAVE files
#
# The corpus is throwaway (gitignored); tests/corpus.ps1 skips missing files.

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$dst = Join-Path $root '.scratch\corpus'
New-Item -ItemType Directory -Force -Path (Join-Path $dst 'heic'), (Join-Path $dst 'aac'), (Join-Path $dst 'wav') | Out-Null

function Get-File {
    param([string]$Url, [string]$Out)
    if (Test-Path $Out) { return }
    try {
        Invoke-WebRequest -Uri $Url -OutFile $Out -UseBasicParsing -TimeoutSec 60
    } catch {
        Write-Host "  download failed: $Url"
    }
}

Write-Host 'HEIC (libheif tests/data) ...'
try {
    $items = Invoke-RestMethod -Uri 'https://api.github.com/repos/strukturag/libheif/contents/tests/data' -Headers @{ 'User-Agent' = 'open-codecs' } -TimeoutSec 60
    $n = 0
    foreach ($it in $items) {
        if ($it.name -match '\.(heic|heif)$') {
            Get-File $it.download_url (Join-Path $dst ('heic\' + $it.name))
            $n++
        }
    }
    Write-Host "  $n files"
} catch {
    Write-Host "  libheif listing failed: $($_.Exception.Message)"
}
Get-File 'https://raw.githubusercontent.com/strukturag/libheif/master/examples/example.heic' (Join-Path $dst 'heic\example.heic')

Write-Host 'AAC (FATE) ...'
Get-File 'https://samples.ffmpeg.org/A-codecs/AAC/ct_faac-adts.aac' (Join-Path $dst 'aac\ct_faac-adts.aac')
Get-File 'https://samples.ffmpeg.org/A-codecs/AAC/2_aac_error_while_decoding_stream.aac' (Join-Path $dst 'aac\aac_error.aac')
# MP4/M4A sources are converted to ADTS by tests/corpus.ps1.
Get-File 'https://samples.ffmpeg.org/A-codecs/AAC/ct_faac.mp4' (Join-Path $dst 'aac\ct_faac.mp4')
Get-File 'https://samples.ffmpeg.org/A-codecs/AAC/8_Channel_ID.m4a' (Join-Path $dst 'aac\8_Channel_ID.m4a')
Get-File 'https://samples.ffmpeg.org/A-codecs/AAC/ct_nero-heaac.mp4' (Join-Path $dst 'aac\ct_nero-heaac.mp4')

Write-Host 'WAV (FATE) ...'
Get-File 'https://samples.ffmpeg.org/A-codecs/24bit/24bit.wav' (Join-Path $dst 'wav\24bit.wav')

$heic = (Get-ChildItem (Join-Path $dst 'heic') -File -ErrorAction SilentlyContinue | Measure-Object).Count
$aac = (Get-ChildItem (Join-Path $dst 'aac') -File -ErrorAction SilentlyContinue | Measure-Object).Count
$wav = (Get-ChildItem (Join-Path $dst 'wav') -File -ErrorAction SilentlyContinue | Measure-Object).Count
Write-Host "corpus ready: $heic heic, $aac aac, $wav wav"