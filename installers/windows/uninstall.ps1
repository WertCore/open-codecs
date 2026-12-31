<#
Removes the registration made by install.ps1 and deletes the installed
binaries. The UserChoice defaults Windows owns are left alone.

The codec list comes from the state install.ps1 recorded, then from
`occodecs --json`, then from whatever `open-codecs.*` ProgIDs exist, so the
script also cleans an install whose codec set has changed since.

When the recorded state says the Media Foundation transform was registered
(or -MediaFoundation is passed) the script asks for elevation, because those
keys live under HKLM and must be removed with administrator rights.

Run with: powershell -ExecutionPolicy Bypass -File installers\windows\uninstall.ps1
#>
param(
[switch]$MediaFoundation
)

$ErrorActionPreference = 'Stop'
# The root of the repository, two folders up.
$root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
$installDir = Join-Path $env:LOCALAPPDATA 'open-codecs'
$binDir = Join-Path $installDir 'bin'
$dshowDll = Join-Path $binDir 'oc_dshow.dll'
$mftDll = Join-Path $binDir 'oc_mft.dll'
$machineDir = Join-Path ${env:ProgramFiles} 'open-codecs'
$machineBin = Join-Path $machineDir 'bin'
$machineMft = Join-Path $machineBin 'oc_mft.dll'
$statePath = Join-Path $installDir 'installed.json'

function Test-Administrator {
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
return $principal.IsInRole([Security.Principal.WindowsBuiltinRole]::Administrator)
}

function Restart-Elevated([string]$reason) {
$shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) { (Get-Command pwsh).Source } else { (Get-Command powershell).Source }
$arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"{0}"' -f $PSCommandPath), '-MediaFoundation')
Write-Host "Requesting administrator rights to $reason..."
$process = Start-Process -FilePath $shell -ArgumentList $arguments -Verb RunAs -Wait -PassThru
if ($null -eq $process) { throw 'elevation was cancelled' }
exit $process.ExitCode
}

$state = $null
if (Test-Path -LiteralPath $statePath) {
$state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
}
$mftWasRegistered = ($null -ne $state) -and ($state.mediaFoundation -eq $true)
$elevated = Test-Administrator
if (-not $elevated -and ($mftWasRegistered -or $MediaFoundation)) {
Restart-Elevated 'remove the Media Foundation decoder transform'
}

function Get-CodecState {
if ($null -ne $state -and $null -ne $state.codecs) {
return @($state.codecs)
}
$candidate = Join-Path $binDir 'occodecs.exe'
if (-not (Test-Path -LiteralPath $candidate)) {
$candidate = Join-Path $root 'target\release\occodecs.exe'
}
if (Test-Path -LiteralPath $candidate) {
$listing = (& $candidate --json | Out-String)
if ($LASTEXITCODE -eq 0) {
return @((($listing | ConvertFrom-Json).codecs) | ForEach-Object {
[pscustomobject]@{ id = $_.id; progId = 'open-codecs.' + $_.id; extensions = @($_.extensions) }
})
}
}
$found = @()
$classes = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software\Classes')
if ($null -ne $classes) {
foreach ($name in $classes.GetSubKeyNames()) {
if ($name -like 'open-codecs.*') {
$found += [pscustomobject]@{ id = $name.Substring(11); progId = $name; extensions = @() }
}
}
$classes.Close()
}
return $found
}

$codecs = @(Get-CodecState)

$legacyExtensions = @('.hevc', '.h265', '.mp4', '.m4v')
$hasLegacy = $false
$probeClasses = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software\Classes')
$probeSoftware = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software')
if ($null -ne $probeClasses) {
$hasLegacy = $hasLegacy -or ($null -ne $probeClasses.OpenSubKey('open-codecs-install'))
foreach ($ext in $legacyExtensions) {
$key = $probeClasses.OpenSubKey($ext)
if ($null -ne $key) {
$hasLegacy = $hasLegacy -or ($null -ne $key.OpenSubKey('shell\open-codecs-play'))
$key.Close()
}
}
$probeClasses.Close()
}
if ($null -ne $probeSoftware) {
$registered = $probeSoftware.OpenSubKey('RegisteredApplications')
if ($null -ne $registered) {
$hasLegacy = $hasLegacy -or ($null -ne $registered.GetValue('open-codecs'))
$registered.Close()
}
$hasLegacy = $hasLegacy -or ($null -ne $probeSoftware.OpenSubKey('open-codecs'))
$probeSoftware.Close()
}
$installed = Test-Path -LiteralPath $installDir
if (-not $installed -and $codecs.Count -eq 0 -and -not $hasLegacy) {
Write-Host "No open-codecs installation found at $installDir"
exit 0
}

$str = [Microsoft.Win32.RegistryValueKind]::String
$software = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software', $true)
if ($null -ne $software) {
try {
$classes = $software.OpenSubKey('Classes', $true)
$registered = $software.OpenSubKey('RegisteredApplications', $true)
try {
foreach ($codec in $codecs) {
$progId = [string]$codec.progId
if (-not $progId) { $progId = 'open-codecs.' + $codec.id }
foreach ($ext in @($codec.extensions)) {
if (-not $ext) { continue }
$extKey = if ($null -ne $classes) { $classes.OpenSubKey($ext, $true) } else { $null }
if ($null -eq $extKey) { continue }
$openWith = $extKey.OpenSubKey('OpenWithProgids', $true)
if ($null -ne $openWith) {
$openWith.DeleteValue($progId, $false)
$valueCount = $openWith.ValueCount
$openWith.Close()
if ($valueCount -eq 0) { $extKey.DeleteSubKey('OpenWithProgids', $false) }
}
if ($null -ne $extKey.OpenSubKey('shell\' + $progId)) {
$extKey.DeleteSubKeyTree('shell\' + $progId, $false)
}
$shellKey = $extKey.OpenSubKey('shell')
if ($null -ne $shellKey) {
$shellEmpty = $shellKey.SubKeyCount -eq 0
$shellKey.Close()
if ($shellEmpty) { $extKey.DeleteSubKey('shell', $false) }
}
if ([string]$extKey.GetValue('') -eq $progId) {
$extKey.DeleteValue('', $false)
}
$extKey.Close()
}
if ($null -ne $registered) { $registered.DeleteValue($progId, $false) }
if ($null -ne $classes -and $null -ne $classes.OpenSubKey($progId)) {
$classes.DeleteSubKeyTree($progId, $false)
}
if ($null -ne $software.OpenSubKey($progId)) {
$software.DeleteSubKeyTree($progId, $false)
}
}

# Registration written by the single-application installer.
foreach ($ext in $legacyExtensions) {
$extKey = if ($null -ne $classes) { $classes.OpenSubKey($ext, $true) } else { $null }
if ($null -eq $extKey) { continue }
$openWith = $extKey.OpenSubKey('OpenWithProgids', $true)
if ($null -ne $openWith) {
$openWith.DeleteValue('open-codecs.hevc', $false)
$empty = $openWith.ValueCount -eq 0
$openWith.Close()
if ($empty) { $extKey.DeleteSubKey('OpenWithProgids', $false) }
}
if ($null -ne $extKey.OpenSubKey('shell\open-codecs-play')) {
$extKey.DeleteSubKeyTree('shell\open-codecs-play', $false)
}
$shellKey = $extKey.OpenSubKey('shell')
if ($null -ne $shellKey) {
$shellEmpty = $shellKey.SubKeyCount -eq 0
$shellKey.Close()
if ($shellEmpty) { $extKey.DeleteSubKey('shell', $false) }
}
$extKey.Close()
}
if ($null -ne $registered) { $registered.DeleteValue('open-codecs', $false) }
if ($null -ne $classes -and $null -ne $classes.OpenSubKey('open-codecs-install')) {
$classes.DeleteSubKeyTree('open-codecs-install', $false)
}
if ($null -ne $software.OpenSubKey('open-codecs')) {
$software.DeleteSubKeyTree('open-codecs', $false)
}
} finally {
if ($null -ne $registered) { $registered.Close() }
if ($null -ne $classes) { $classes.Close() }
}
} finally {
$software.Close()
}
}

# Let the DLL remove every filter mapper entry and class id it created.
if (Test-Path -LiteralPath $dshowDll) {
$regsvr = Join-Path $env:SystemRoot 'System32\regsvr32.exe'
$process = Start-Process -FilePath $regsvr -ArgumentList ('/s /u "{0}"' -f $dshowDll) -Wait -PassThru
if ($process.ExitCode -ne 0) {
Write-Host "warning: regsvr32 /u returned $($process.ExitCode)"
}
}

# The transform is registered machine-wide under HKLM.  New installs keep
# the DLL in Program Files so packaged apps can load it; older installs left
# it under %LOCALAPPDATA%.  Unregister both when either exists.
if ($mftWasRegistered -or $MediaFoundation) {
$regsvr = Join-Path $env:SystemRoot 'System32\regsvr32.exe'
$recordedPath = if ($null -ne $state -and $state.PSObject.Properties['mftPath']) { [string]$state.mftPath } else { '' }
$paths = @($machineMft, $mftDll, $recordedPath) | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique
foreach ($path in $paths) {
$process = Start-Process -FilePath $regsvr -ArgumentList ('/s /u "{0}"' -f $path) -Wait -PassThru
if ($process.ExitCode -ne 0) {
Write-Host "warning: regsvr32 /u returned $($process.ExitCode); Media Foundation may still list the decoders"
}
}
}

$environment = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
if ($null -ne $environment) {
$path = [string]$environment.GetValue('Path', '')
$parts = @($path -split ';' | Where-Object { $_ -and $_ -ne $binDir })
$environment.SetValue('Path', ($parts -join ';'), [Microsoft.Win32.RegistryValueKind]::ExpandString)
$environment.Close()
}

if (Test-Path -LiteralPath $machineMft) {
Remove-Item -LiteralPath $machineMft -Force
}
if (Test-Path -LiteralPath $machineBin -and -not (Get-ChildItem -LiteralPath $machineBin -Force)) {
Remove-Item -LiteralPath $machineBin -Force
}
if (Test-Path -LiteralPath $machineDir -and -not (Get-ChildItem -LiteralPath $machineDir -Force)) {
Remove-Item -LiteralPath $machineDir -Force
}
if (Test-Path -LiteralPath $installDir) {
Remove-Item -LiteralPath $installDir -Recurse -Force
}
Write-Host "Removed open-codecs from $installDir, the context menus and the Default apps list."
if ($mftWasRegistered -and -not $elevated) {
Write-Host 'warning: the Media Foundation transform could not be removed without administrator rights'
}
