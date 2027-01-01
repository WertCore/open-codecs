# tests/fetch_corpus.ps1 - download a media corpus for the regression run.
#
# Populates .scratch/corpus with:
#   heic/  - every .heic/.heif in strukturag/libheif tests/data plus example.heic
#   aac/   - real AAC-ADTS/MP4 sources from samples.ffmpeg.org (FATE)
#   mp3/   - real Layer III streams from samples.ffmpeg.org (FATE)
#   wav/   - a real WAVE file from FATE
#   dts/   - DTS and DTS-HD streams from FATE, for tests/dts.ps1
#   ac3/   - AC-3 and E-AC-3 streams from FATE, for tests/ac3.ps1
#
# MANIFEST.tsv records the exact source URL and SHA-256 of every file, so a
# corpus can be audited without re-deriving where each clip came from.
#
# The corpus is throwaway (gitignored); tests/corpus.ps1 skips missing files.

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$dst = Join-Path $root '.scratch\corpus'
New-Item -ItemType Directory -Force -Path (Join-Path $dst 'heic'), (Join-Path $dst 'aac'), (Join-Path $dst 'wav'), (Join-Path $dst 'mp3'), (Join-Path $dst 'dts'), (Join-Path $dst 'ac3') | Out-Null

$script:sources = @{}

function Get-File {
    param([string]$Url, [string]$Out)
    if ((Test-Path $Out) -and (Get-Item $Out).Length -gt 0) {
        $script:sources[$Out] = $Url
        return
    }
    try {
        Invoke-WebRequest -Uri $Url -OutFile $Out -UseBasicParsing -TimeoutSec 90
        $script:sources[$Out] = $Url
    } catch {
        Write-Host "  download failed: $Url"
        if (Test-Path $Out) { Remove-Item $Out -Force }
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
    Write-Host "  $n files listed"
} catch {
    Write-Host "  libheif listing failed: $($_.Exception.Message)"
}
Get-File 'https://raw.githubusercontent.com/strukturag/libheif/master/examples/example.heic' (Join-Path $dst 'heic\example.heic')

Write-Host 'AAC (FATE) ...'
# MP4/M4A sources are converted to ADTS by tests/corpus.ps1.
$fateAac = @(
    'ct_faac-adts.aac',
    '2_aac_error_while_decoding_stream.aac',
    'ct_faac.mp4',
    '8_Channel_ID.m4a',
    'ct_nero-heaac.mp4'
)
foreach ($name in $fateAac) {
    $local = if ($name -eq '2_aac_error_while_decoding_stream.aac') { 'aac_error.aac' } else { $name }
    Get-File ('https://samples.ffmpeg.org/A-codecs/AAC/' + $name) (Join-Path $dst ('aac\' + $local))
}

Write-Host 'WAV (FATE) ...'
Get-File 'https://samples.ffmpeg.org/A-codecs/format-0x100.wav' (Join-Path $dst 'wav\format-0x100.wav')
Get-File 'https://samples.ffmpeg.org/A-codecs/format-0x20-laughpcm.wav' (Join-Path $dst 'wav\format-0x20-laughpcm.wav')

Write-Host 'MP3 (FATE) ...'
# Real-world Layer III streams from ffmpeg's public sample archive.
$mp3Names = @(
    '01%20-%20Charity%20Case.mp3',
    'Boot%20to%20the%20Head.MP3',
    'Die%20Jodelschule.mp3',
    'Ed_Rush_-_Sabotage.mp3',
    'Enrique.mp3',
    'SegvMPlayer0.90.mp3',
    'Silent_Light.mp3',
    '%5buran97_034%5d_02_dq_-_take_that.mp3',
    'ascii.mp3',
    'broken-first-frame.mp3',
    'jpg_in_mp3.mp3',
    'mp3_misidentified.mp3',
    'mp3_misidentified_2.mp3',
    'mp3_with_embedded_albumart.mp3'
)
foreach ($name in $mp3Names) {
    $local = [Uri]::UnescapeDataString($name) -replace '/', '_'
    Get-File ('https://samples.ffmpeg.org/A-codecs/MP3/' + $name) (Join-Path $dst ('mp3\' + $local))
}

Write-Host 'DTS (FATE) ...'
$fateDts = @(
    'dts.ts', 'dts_es.dts', 'dtsx_7.1.4_24bit.dts', 'master_audio_7.1_24bit.dts',
    'dcadec-suite/core_51_24_48_768_0.dtshd',
    'dcadec-suite/core_51_24_48_768_1.dtshd',
    'dcadec-suite/x96_51_24_96_1509.dtshd',
    'dcadec-suite/x96_xch_61_24_96_3840.dtshd',
    'dcadec-suite/x96_xxch_71_24_96_3840.dtshd',
    'dcadec-suite/xbr_51_24_48_3840.dtshd',
    'dcadec-suite/xbr_xch_61_24_48_3840.dtshd',
    'dcadec-suite/xbr_xxch_71_24_48_3840.dtshd',
    'dcadec-suite/xch_61_24_48_768.dtshd',
    'dcadec-suite/xll_51_16_192_768_0.dtshd',
    'dcadec-suite/xll_51_16_192_768_1.dtshd',
    'dcadec-suite/xll_51_24_48_768.dtshd',
    'dcadec-suite/xll_51_24_48_none.dtshd',
    'dcadec-suite/xll_71_24_48_768_0.dtshd',
    'dcadec-suite/xll_71_24_48_768_1.dtshd',
    'dcadec-suite/xll_71_24_96_768.dtshd',
    'dcadec-suite/xll_x96_51_24_96_1509.dtshd',
    'dcadec-suite/xll_xch_61_24_48_768.dtshd',
    'dcadec-suite/xxch_71_24_48_2046.dtshd'
)
foreach ($name in $fateDts) {
    Get-File ('https://fate-suite.ffmpeg.org/dts/' + $name) (Join-Path $dst ('dts\' + ($name -split '/')[-1]))
}

Write-Host 'AC-3 and E-AC-3 (FATE) ...'
$fateAc3 = @(
    'ac3/monsters_inc_2.0_192_small.ac3', 'ac3/monsters_inc_5.1_448_small.ac3',
    'ac3/millers_crossing_4.0.ac3', 'eac3/csi_miami_stereo_128_spx.eac3',
    'eac3/csi_miami_5.1_256_spx_small.eac3',
    'eac3/matrix2_commentary1_stereo_192_small.eac3',
    'eac3/serenity_english_5.1_1536_small.eac3', 'eac3/the_great_wall_7.1.eac3'
)
foreach ($name in $fateAc3) {
    Get-File ('https://fate-suite.ffmpeg.org/' + $name) (Join-Path $dst ('ac3\' + ($name -split '/')[-1]))
}

# Source-of-truth manifest: the URL actually used and SHA-256 of the bytes.
# Pre-existing files already in the corpus get their URL from the lists above,
# so the manifest stays correct even when nothing needed downloading.
foreach ($name in $fateAac) {
    $local = if ($name -eq '2_aac_error_while_decoding_stream.aac') { 'aac_error.aac' } else { $name }
    $script:sources[(Join-Path $dst ('aac\' + $local))] = 'https://samples.ffmpeg.org/A-codecs/AAC/' + $name
}
foreach ($name in $mp3Names) {
    $local = [Uri]::UnescapeDataString($name) -replace '/', '_'
    $script:sources[(Join-Path $dst ('mp3\' + $local))] = 'https://samples.ffmpeg.org/A-codecs/MP3/' + $name
}
$script:sources[(Join-Path $dst 'wav\format-0x100.wav')] = 'https://samples.ffmpeg.org/A-codecs/format-0x100.wav'
$script:sources[(Join-Path $dst 'wav\format-0x20-laughpcm.wav')] = 'https://samples.ffmpeg.org/A-codecs/format-0x20-laughpcm.wav'
$script:sources[(Join-Path $dst 'heic\example.heic')] = 'https://raw.githubusercontent.com/strukturag/libheif/master/examples/example.heic'

$manifest = @('# Corpus manifest: path<TAB>source URL<TAB>SHA-256')
foreach ($dir in @('heic', 'aac', 'wav', 'mp3', 'dts')) {
    Get-ChildItem (Join-Path $dst $dir) -File -ErrorAction SilentlyContinue | ForEach-Object {
        $url = $script:sources[$_.FullName]
        if (-not $url) { $url = 'https://github.com/strukturag/libheif/tree/master/tests/data' }
        $hash = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLowerInvariant()
        $manifest += ($dir + '/' + $_.Name + "`t" + $url + "`t" + $hash)
    }
}
$manifest | Set-Content -Encoding UTF8 (Join-Path $dst 'MANIFEST.tsv')

$heic = (Get-ChildItem (Join-Path $dst 'heic') -File -ErrorAction SilentlyContinue | Measure-Object).Count
$aac = (Get-ChildItem (Join-Path $dst 'aac') -File -ErrorAction SilentlyContinue | Measure-Object).Count
$wav = (Get-ChildItem (Join-Path $dst 'wav') -File -ErrorAction SilentlyContinue | Measure-Object).Count
$mp3 = (Get-ChildItem (Join-Path $dst 'mp3') -File -ErrorAction SilentlyContinue | Measure-Object).Count
$dts = (Get-ChildItem (Join-Path $dst 'dts') -File -ErrorAction SilentlyContinue | Measure-Object).Count
Write-Host "corpus ready: $heic heic, $aac aac, $wav wav, $mp3 mp3, $dts dts"
