# Intervjuarens frågor (engelska) som WAV med Windows inbyggda röst (Microsoft Zira), till intervjuare.mjs.
#   powershell -ExecutionPolicy Bypass -File twin\meet\fragor.ps1 <utkatalog>
param([string]$Ut = (Join-Path $env:TEMP 'meet_fragor'))
Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force $Ut | Out-Null
$fragor = Get-Content (Join-Path $PSScriptRoot 'fragor.txt') -Encoding UTF8 | Where-Object { $_.Trim() }
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Zira Desktop')
$s.Rate = 0
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$i = 0
foreach ($f in $fragor) {
  $i++
  $fil = Join-Path $Ut ("fraga{0}.wav" -f $i)
  $s.SetOutputToWaveFile($fil, $fmt); $s.Speak($f); $s.SetOutputToNull()
  Write-Host "$fil  $f"
}
