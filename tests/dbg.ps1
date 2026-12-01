$p = "E:\open-codecs\tests\clips\t64_i.ndref.yuv"
Write-Output ("exists=" + (Test-Path $p))
$r = [System.IO.File]::ReadAllBytes($p)
Write-Output ("type=" + $r.GetType().FullName)
Write-Output ("len=" + $r.Length)