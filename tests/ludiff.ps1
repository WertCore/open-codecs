$r = [System.IO.File]::ReadAllBytes("E:\open-codecs\tests\clips\t64_i.ndref.yuv")
$o = [System.IO.File]::ReadAllBytes("E:\open-codecs\tests\clips\t64_i.nd.yuv")
$out = New-Object System.Collections.ArrayList
for ($i=0; $i -lt 4096; $i++) {
  if ($r[$i] -ne $o[$i]) {
    $x = $i % 64
    $y = [int](($i - $x) / 64)
    [void]$out.Add("Y($x,$y) ref=$($r[$i]) ours=$($o[$i])")
  }
}
Write-Output ($out -join "`n")