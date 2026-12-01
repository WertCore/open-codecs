param([string]$Filter = "*")
$ffprobe = ".\.tools\ff\ffmpeg-9.1-essentials_build\bin\ffprobe.exe"
$script:ok = 0; $script:bad = 0; $script:fail = 0
Get-ChildItem .\tests\clips\*.mp4 | Where-Object { $_.BaseName -like $Filter } | ForEach-Object {
  $base = $_.BaseName
  $ref = ".\tests\clips\$base.yuv"
  if (-not (Test-Path $ref)) { return }
  $info = & $ffprobe -v error -select_streams v:0 -show_entries stream=width,height,pix_fmt -of csv=p=0 $_.FullName
  $parts = $info -split ","
  $w = [int]$parts[0]; $h = [int]$parts[1]; $pf = $parts[2]
  $bd = if ($pf -match "10") { 10 } else { 8 }
  $out = ".\tests\clips\$base.ours.yuv"
  $errf = ".\tests\clips\$base.err.txt"
  $p = Start-Process -FilePath ".\target\release\ocdecode.exe" -ArgumentList @($_.FullName, $out) -RedirectStandardError $errf -RedirectStandardOutput "$errf.out" -NoNewWindow -Wait -PassThru
  if ($p.ExitCode -ne 0) {
    $msg = (Get-Content $errf -Raw)
    Write-Output ("FAIL  {0}  exit={1}  {2}" -f $base, $p.ExitCode, ($msg -replace "\r?\n"," ").Trim())
    $script:fail++
  } else {
    $d = & ".\target\release\ocyuvdiff.exe" $ref $out $bd $w $h
    $line = ($d | Select-Object -First 1)
    if ($line -match "differing 0 ") { Write-Output ("OK    {0}" -f $base); $script:ok++ }
    else { Write-Output ("DIFF  {0}  {1}" -f $base, $line.Trim()); $script:bad++ }
  }
}
Write-Output ("ok=$script:ok diff=$script:bad fail=$script:fail")