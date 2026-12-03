<#
Registers the open-codecs decoders for the current user.

Nothing here names a codec: the list comes from `occodecs --json`, which is
the same registry the DirectShow filter walks. Adding a codec to
`crates/oc-codecs` therefore makes the shell associations and the filter
appear on the next install, with no changes to this script.

For every codec the registry reports the script creates a per-user ProgID
(`open-codecs.<id>`), adds an *Open with* entry for each extension and lists
the application in Settings > Default apps. It then registers
`oc_dshow.dll`, whose DllRegisterServer loops the same registry and writes
the DirectShow class ids and filter mapper entries.

Windows 10 and 11 protect the per-user default handler with a signed
UserChoice hash, so no installer may silently change what a double-click
does. Pass -OpenDefaultApps to open the settings page where a codec can be
selected as the default.

Run with: powershell -ExecutionPolicy Bypass -File .\install.ps1
#>
param(
    [switch]$OpenDefaultApps,
    [switch]$AddToPath
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$installDir = Join-Path $env:LOCALAPPDATA 'open-codecs'
$binDir = Join-Path $installDir 'bin'
$ocplay = Join-Path $binDir 'ocplay.exe'
$occodecs = Join-Path $binDir 'occodecs.exe'
$dshowDll = Join-Path $binDir 'oc_dshow.dll'
$command = '"{0}" "%1"' -f $ocplay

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
$bins = @(
    'ocplay.exe', 'ocdecode.exe', 'ocprobe.exe', 'ocpsdump.exe',
    'ocbitdump.exe', 'ocyuvdiff.exe', 'occodecs.exe', 'oc_dshow.dll'
)
foreach ($name in $bins) {
    $src = Join-Path $source $name
    if (Test-Path -LiteralPath $src) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $binDir $name) -Force
    }
}

# The codec list is the single source of truth for ids, names and extensions.
$listing = (& $occodecs --json | Out-String)
if ($LASTEXITCODE -ne 0) { throw "occodecs --json failed with exit code $LASTEXITCODE" }
$codecs = @((($listing | ConvertFrom-Json).codecs))
if ($codecs.Count -eq 0) { throw 'the codec registry reported no codecs' }

$str = [Microsoft.Win32.RegistryValueKind]::String
$software = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Software')
try {
    $classes = $software.CreateSubKey('Classes', $true)
    $registered = $software.CreateSubKey('RegisteredApplications', $true)
    try {
        foreach ($codec in $codecs) {
            $progId = 'open-codecs.' + $codec.id
            $description = [string]$codec.name

            $playerKey = $classes.CreateSubKey($progId, $true)
            $playerKey.SetValue('', $description, $str)
            $openKey = $playerKey.CreateSubKey('shell\open\command', $true)
            $openKey.SetValue('', $command, $str)
            $openKey.Close()
            $playerKey.Close()

            $capabilities = $progId + '\Capabilities'
            $capKey = $software.CreateSubKey($capabilities, $true)
            $capKey.SetValue('ApplicationName', $description, $str)
            $capKey.SetValue('ApplicationDescription', 'Open source decoder from open-codecs, written in Rust', $str)
            $assoc = $capKey.CreateSubKey('FileAssociations', $true)
            foreach ($ext in $codec.extensions) {
                $assoc.SetValue($ext, $progId, $str)

                $extKey = $classes.CreateSubKey($ext, $true)
                $openWith = $extKey.CreateSubKey('OpenWithProgids', $true)
                $openWith.SetValue($progId, '', $str)
                $openWith.Close()

                $verb = $extKey.CreateSubKey('shell\' + $progId, $true)
                $verb.SetValue('', 'Play with ' + $description, $str)
                $verbCommand = $verb.CreateSubKey('command', $true)
                $verbCommand.SetValue('', $command, $str)
                $verbCommand.Close()
                $verb.Close()
                $extKey.Close()
            }
            $assoc.Close()
            $capKey.Close()
            $registered.SetValue($progId, 'Software\' + $capabilities, $str)
        }
    } finally {
        $registered.Close()
        $classes.Close()
    }
} finally {
    $software.Close()
}

# DllRegisterServer walks the same registry, so one call covers every codec.
if (Test-Path -LiteralPath $dshowDll) {
    Write-Host 'Registering the DirectShow decoder filter...'
    $regsvr = Join-Path $env:SystemRoot 'System32\regsvr32.exe'
    $process = Start-Process -FilePath $regsvr -ArgumentList @('/s', $dshowDll) -Wait -PassThru
    if ($process.ExitCode -ne 0) {
        Write-Host "warning: regsvr32 returned $($process.ExitCode); the filter may not be registered"
    }
} else {
    Write-Host 'warning: oc_dshow.dll was not built; skipping DirectShow registration'
}

# Record the codecs and extensions this install touched so uninstall.ps1 can
# remove exactly those keys even after the codec list changes.
$state = [ordered]@{
    codecs = @($codecs | ForEach-Object {
        [ordered]@{ id = $_.id; progId = 'open-codecs.' + $_.id; extensions = @($_.extensions) }
    })
}
$state | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $installDir 'installed.json') -Encoding UTF8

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

Write-Host "Installed $($codecs.Count) codec(s) to $binDir"
foreach ($codec in $codecs) {
    Write-Host ('  {0}: {1}' -f $codec.name, ($codec.extensions -join ' '))
}
Write-Host 'Right-click a supported file and choose "Play with ...",'
Write-Host 'or run: ocplay "video.mp4"'
if ($OpenDefaultApps) {
    Write-Host 'Opening Default apps; pick an open-codecs entry to make it the default.'
    Start-Process 'ms-settings:defaultapps'
}
