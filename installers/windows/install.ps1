<#
Installs the open-codecs decoders and registers them with Windows.

Nothing here names a codec: the list comes from `occodecs --json`, which is
the same registry the filters walk. Adding a codec to `crates/oc-codecs`
therefore makes the shell associations and the filters appear on the next
install, with no changes to this script.

For every codec the registry reports the script creates a per-user ProgID
(`open-codecs.<id>`), adds an *Open with* entry for each extension and lists
the application in Settings > Default apps. It then registers
`oc_dshow.dll`, whose DllRegisterServer loops the same registry and writes
the DirectShow class ids and filter mapper entries.

Modern playback (Media Player, Films & TV, Photos, UWP apps) and Windows
Media Player go through Media Foundation instead. That path needs
`oc_mft.dll` registered for the whole machine, which requires an
administrator token: pass -MediaFoundation and the script asks for
elevation itself (or does the extra step silently when already elevated).

Windows 10 and 11 protect the per-user default handler with a signed
UserChoice hash, so no installer may silently change what a double-click
does. Pass -OpenDefaultApps to open the settings page where a codec can be
selected as the default.

Run with: powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1
          powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1 -MediaFoundation
#>
param(
[switch]$OpenDefaultApps,
[switch]$AddToPath,
[switch]$MediaFoundation
)

$ErrorActionPreference = 'Stop'
# The root of the repository, two folders up.
$root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
$installDir = Join-Path $env:LOCALAPPDATA 'open-codecs'
$binDir = Join-Path $installDir 'bin'
$ocplay = Join-Path $binDir 'ocplay.exe'
$occodecs = Join-Path $binDir 'occodecs.exe'
$dshowDll = Join-Path $binDir 'oc_dshow.dll'
$mftDll = Join-Path $binDir 'oc_mft.dll'
# The Media Foundation transform must be loadable by AppContainer apps such
# as the modern Media Player.  A DLL under %LOCALAPPDATA% is not: packaged
# apps cannot traverse a user profile.  Install the transform machine-wide
# instead; Program Files grants ALL APPLICATION PACKAGES read/traverse.
$machineDir = Join-Path ${env:ProgramFiles} 'open-codecs'
$machineBin = Join-Path $machineDir 'bin'
$machineMft = Join-Path $machineBin 'oc_mft.dll'
$command = '"{0}" "%1"' -f $ocplay

function Test-Administrator {
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
return $principal.IsInRole([Security.Principal.WindowsBuiltinRole]::Administrator)
}

function Restart-Elevated([string]$reason) {
$shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) { (Get-Command pwsh).Source } else { (Get-Command powershell).Source }
$arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"{0}"' -f $PSCommandPath))
foreach ($switch in @('MediaFoundation', 'OpenDefaultApps', 'AddToPath')) {
if ((Get-Variable -Name $switch -ValueOnly -ErrorAction SilentlyContinue)) { $arguments += ('-' + $switch) }
}
Write-Host "Requesting administrator rights to $reason..."
$process = Start-Process -FilePath $shell -ArgumentList $arguments -Verb RunAs -Wait -PassThru
if ($null -eq $process) { throw 'elevation was cancelled' }
exit $process.ExitCode
}

$elevated = Test-Administrator
if ($MediaFoundation -and -not $elevated) {
Restart-Elevated 'register the Media Foundation decoder transform for all users'
}
# Running already elevated, finish the machine-wide half without a second prompt.
$registerMft = $elevated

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
'ocbitdump.exe', 'ocyuvdiff.exe', 'ocannexb.exe', 'ocslpatch.exe',
'ocaudio.exe', 'ocheic.exe',
'occodecs.exe', 'oc_dshow.dll', 'oc_mft.dll'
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
$dshowRegistered = $false
if (Test-Path -LiteralPath $dshowDll) {
Write-Host 'Registering the DirectShow decoder filter...'
$regsvr = Join-Path $env:SystemRoot 'System32\regsvr32.exe'
$process = Start-Process -FilePath $regsvr -ArgumentList ('/s "{0}"' -f $dshowDll) -Wait -PassThru
$dshowRegistered = $process.ExitCode -eq 0
if (-not $dshowRegistered) {
Write-Host "warning: regsvr32 returned $($process.ExitCode); the DirectShow filter may not be registered"
}
} else {
Write-Host 'warning: oc_dshow.dll was not built; skipping DirectShow registration'
}

# Media Foundation registration is machine-wide (HKLM); it makes Media
# Player, Films & TV and every other MF application see the codecs.  The DLL
# itself must also live where a packaged app can load it, hence Program Files.
$mftRegistered = $false
$mftPath = $null
if (Test-Path -LiteralPath $mftDll) {
if ($registerMft) {
New-Item -ItemType Directory -Force -Path $machineBin | Out-Null
Copy-Item -LiteralPath $mftDll -Destination $machineMft -Force
# Explicit ACEs make the requirement auditable even on systems where the
# inherited Program Files rules were tightened.
$appPackages = @(
[Security.Principal.SecurityIdentifier]'S-1-15-2-1',
[Security.Principal.SecurityIdentifier]'S-1-15-2-2'
)
foreach ($path in @($machineDir, $machineBin)) {
$acl = Get-Acl -LiteralPath $path
foreach ($sid in $appPackages) {
$rule = [Security.AccessControl.FileSystemAccessRule]::new(
$sid,
[Security.AccessControl.FileSystemRights]::ReadAndExecute,
[Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit,
[Security.AccessControl.PropagationFlags]::None,
[Security.AccessControl.AccessControlType]::Allow)
$acl.AddAccessRule($rule)
}
[System.IO.Directory]::SetAccessControl($path, $acl)
}
# Older installs registered the copy under %LOCALAPPDATA%; packaged apps
# cannot load that path, so drop its registration before adding the new one.
$regsvr = Join-Path $env:SystemRoot 'System32\regsvr32.exe'
$null = Start-Process -FilePath $regsvr -ArgumentList ('/s /u "{0}"' -f $mftDll) -Wait -PassThru
Write-Host 'Registering the Media Foundation decoder transform from Program Files...'
$process = Start-Process -FilePath $regsvr -ArgumentList ('/s "{0}"' -f $machineMft) -Wait -PassThru
$mftRegistered = $process.ExitCode -eq 0
if ($mftRegistered) { $mftPath = $machineMft }
else {
Write-Host "warning: regsvr32 returned $($process.ExitCode); Media Foundation will not see the decoders"
}
} else {
Write-Host 'Media Foundation (Media Player, Films & TV) needs the transform registered for all users.'
Write-Host 'Re-run as administrator with -MediaFoundation to install it.'
}
}

# Record the codecs, extensions and registrations this install touched so
# uninstall.ps1 can remove exactly those keys even after the codec list
# changes.
$state = [ordered]@{
codecs = @($codecs | ForEach-Object {
[ordered]@{ id = $_.id; progId = 'open-codecs.' + $_.id; extensions = @($_.extensions) }
})
directshow = $dshowRegistered
mediaFoundation = $mftRegistered
mftPath = $mftPath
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
Write-Host (' {0}: {1}' -f $codec.name, ($codec.extensions -join ' '))
}
Write-Host 'Right-click a supported file and choose "Play with ...",'
Write-Host 'or run: ocplay "video.mp4"'
if (-not $mftRegistered) {
Write-Host 'Media Player and Films & TV pick the decoder up only after the Media Foundation step above.'
}
if ($OpenDefaultApps) {
Write-Host 'Opening Default apps; pick an open-codecs entry to make it the default.'
Start-Process 'ms-settings:defaultapps'
}
