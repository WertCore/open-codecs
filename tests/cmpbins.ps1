param($ref, $ours)
$refBits = New-Object System.Collections.Generic.List[int]
$refCtx = New-Object System.Collections.Generic.List[string]
$pending = 0
foreach($l in Get-Content $ref){
  if($l -match "bypass group.*nBits=(\d+)"){ $pending = [int]$Matches[1]; continue }
  if($pending -gt 0 -and $l -match "-> value (\d+)"){
    $v = [int]$Matches[1]
    for($k=$pending-1;$k -ge 0;$k--){ $refBits.Add(($v -shr $k) -band 1); $refCtx.Add("group " + $l.Trim()) }
    $pending = 0; continue
  }
  if($l -match "-> bit (\d)"){ $refBits.Add([int]$Matches[1]); $refCtx.Add($l.Trim()) }
}
$ourBits = New-Object System.Collections.Generic.List[int]
$ourCtx = New-Object System.Collections.Generic.List[string]
foreach($l in Get-Content $ours){
  if($l -match "^\[\d+\] (bin|byp) " -and $l -match "bit=(\d)"){ $ourBits.Add([int]$Matches[1]); $ourCtx.Add($l.Trim()) }
}
Write-Output ("ref bins: " + $refBits.Count + "  our bins: " + $ourBits.Count)
$n = [Math]::Min($refBits.Count, $ourBits.Count)
$bad = -1
for($i=0;$i -lt $n;$i++){ if($refBits[$i] -ne $ourBits[$i]){ $bad = $i; break } }
if($bad -lt 0){ Write-Output "no mismatch in common prefix"; exit }
Write-Output ("FIRST MISMATCH at bin index " + $bad + ": ref=" + $refBits[$bad] + " ours=" + $ourBits[$bad])
$s = [Math]::Max(0, $bad-8)
Write-Output "--- ref ---"
for($k=$s;$k -le $bad;$k++){ Write-Output ("  [" + $k + "] " + $refBits[$k] + "  " + $refCtx[$k]) }
Write-Output "--- ours ---"
for($k=$s;$k -le $bad;$k++){ Write-Output ("  [" + $k + "] " + $ourBits[$k] + "  " + $ourCtx[$k]) }