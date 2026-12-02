<#
Registers the native open-codecs HEVC player for the current user.

This always adds a "Play with open-codecs HEVC" verb to the context menu and
the Open With list for .hevc, .h265, .mp4 and .m4v, and registers the player
in Windows' Default apps list so it can be chosen there.

Windows 10 and 11 protect the per-user default handler with a signed
UserChoice hash, so no installer may silently change what a double-click
does. Pass -OpenDefaultApps to open the settings page where the player can
be selected as the default for .hevc.

Run with:  powershell -ExecutionPolicy Bypass -File .\install.ps1
#>
param(
    [switch]$OpenDefaultApps,
    [switch]$AddToPath
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$installDir = Join-Path $env:LOCALAPPDATA 'open-codecs'
$binDir = Join-Path $installDir 'bin'
$progId = 'open-codecs.hevc'
$capabilities = 'Software\open-codecs\Capabilities'
$command = '"{0}" "%1"' -f (Join-Path $binDir 'ocplay.exe')
$extensions = @('.hevc', '.h265', '.mp4', '.m4v')

Write-Host 'Building release binaries...'
Push-Location $root
try {
    & cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}

New-Item -ItemType Directory -Force -Path $binDir | Out-Null
$source = Join-Path $root 'target\release'
$bins = @('ocplay.exe', 'ocdecode.exe', 'ocprobe.exe', 'ocpsdump.exe', 'ocbitdump.exe', 'ocyuvdiff.exe')
foreach ($name in $bins) {
    $src = Join-Path $source $name
    if (Test-Path -LiteralPath $src) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $binDir $name) -Force
    }
}
'open-codecs install' | Set-Content -LiteralPath (Join-Path $installDir 'installed.txt') -Encoding UTF8

$str = [Microsoft.Win32.RegistryValueKind]::String
$classes = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software\Classes', $true)
if ($null -eq $classes) { throw 'cannot open HKCU\Software\Classes' }
try {
    $playerKey = $classes.CreateSubKey($progId, $true)
    $playerKey.SetValue('', 'open-codecs HEVC player', $str)
    $openKey = $playerKey.CreateSubKey('shell\open\command', $true)
    $openKey.SetValue('', $command, $str)
    $openKey.Close()
    $playerKey.Close()

    foreach ($ext in $extensions) {
        $key = $classes.CreateSubKey($ext, $true)
        $openWith = $key.CreateSubKey('OpenWithProgids', $true)
        $openWith.SetValue($progId, '', $str)
        $openWith.Close()
        $verb = $key.CreateSubKey('shell\open-codecs-play', $true)
        $verb.SetValue('', 'Play with open-codecs HEVC', $str)
        $verbCommand = $verb.CreateSubKey('command', $true)
        $verbCommand.SetValue('', $command, $str)
        $verbCommand.Close()
        $verb.Close()
        $key.Close()
    }
} finally {
    $classes.Close()
}

# Capabilities make the player selectable in Settings > Default apps, which is
# the supported way to become a default handler on Windows 10 and later.
$software = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Software')
try {
    $cap = $software.CreateSubKey('open-codecs\Capabilities', $true)
    $cap.SetValue('ApplicationName', 'open-codecs HEVC player', $str)
    $cap.SetValue('ApplicationDescription', 'Open source HEVC decoder written in Rust', $str)
    $assoc = $cap.CreateSubKey('FileAssociations', $true)
    foreach ($ext in $extensions) { $assoc.SetValue($ext, $progId, $str) }
    $assoc.Close()
    $cap.Close()
    $registered = $software.CreateSubKey('RegisteredApplications', $true)
    $registered.SetValue('open-codecs', $capabilities, $str)
    $registered.Close()
} finally {
    $software.Close()
}

if ($AddToPath) {
    $environment = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    $path = [string]$environment.GetValue('Path', '')
    if ($path -notlike "*$binDir*") {
        $separator = if ([string]::IsNullOrEmpty($path) -or $path.EndsWith(';')) { '' } else { ';' }
        $environment.SetValue('Path', "$path$separator$binDir", [Microsoft.Win32.RegistryValueKind]::ExpandString)
    }
    $environment.Close()
    Write-Host "Added $binDir to the user PATH (new shells only)."
}

Write-Host "Installed to $binDir"
Write-Host 'Right-click an HEVC file and choose "Play with open-codecs HEVC",'
Write-Host 'or run: ocplay "video.mp4"'
if ($OpenDefaultApps) {
    Write-Host 'Opening Default apps; pick open-codecs HEVC for .hevc to make it the default.'
    Start-Process 'ms-settings:defaultapps'
}
