<#
Removes the current-user registration made by install.ps1 and deletes the
installed binaries. No system-wide (HKLM) state is touched, and the
UserChoice defaults Windows owns are left alone.

Run with:  powershell -ExecutionPolicy Bypass -File .\uninstall.ps1
#>
$ErrorActionPreference = 'Stop'
$installDir = Join-Path $env:LOCALAPPDATA 'open-codecs'
$progId = 'open-codecs.hevc'
$extensions = @('.hevc', '.h265', '.mp4', '.m4v')

$installed = Test-Path -LiteralPath (Join-Path $installDir 'installed.txt')
$registered = $false
$probe = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software\Classes')
if ($null -ne $probe) {
    $registered = $null -ne $probe.OpenSubKey($progId)
    $probe.Close()
}
if (-not $installed -and -not $registered) {
    Write-Host "No open-codecs installation found at $installDir"
    exit 0
}

$classes = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software\Classes', $true)
if ($null -ne $classes) {
    try {
        foreach ($ext in $extensions) {
            $key = $classes.OpenSubKey($ext, $true)
            if ($null -eq $key) { continue }
            $openWith = $key.OpenSubKey('OpenWithProgids', $true)
            if ($null -ne $openWith) {
                $openWith.DeleteValue($progId, $false)
                $openWith.Close()
            }
            if ($null -ne $key.OpenSubKey('shell\open-codecs-play')) {
                $key.DeleteSubKeyTree('shell\open-codecs-play', $false)
            }
            $key.Close()
        }
        if ($null -ne $classes.OpenSubKey('open-codecs-install')) {
            $classes.DeleteSubKeyTree('open-codecs-install', $false)
        }
        if ($null -ne $classes.OpenSubKey($progId)) {
            $classes.DeleteSubKeyTree($progId, $false)
        }
    } finally {
        $classes.Close()
    }
}

$software = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software', $true)
if ($null -ne $software) {
    try {
        $registered = $software.OpenSubKey('RegisteredApplications', $true)
        if ($null -ne $registered) {
            $registered.DeleteValue('open-codecs', $false)
            $registered.Close()
        }
        if ($null -ne $software.OpenSubKey('open-codecs')) {
            $software.DeleteSubKeyTree('open-codecs', $false)
        }
    } finally {
        $software.Close()
    }
}

$binDir = Join-Path $installDir 'bin'
$environment = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
if ($null -ne $environment) {
    $path = [string]$environment.GetValue('Path', '')
    $parts = @($path -split ';' | Where-Object { $_ -and $_ -ne $binDir })
    $environment.SetValue('Path', ($parts -join ';'), [Microsoft.Win32.RegistryValueKind]::ExpandString)
    $environment.Close()
}

if (Test-Path -LiteralPath $installDir) {
    Remove-Item -LiteralPath $installDir -Recurse -Force
}
Write-Host "Removed open-codecs from $installDir, the context menu and the Default apps list."
