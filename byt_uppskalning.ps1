# Byter ansiktets uppskalning och startar om bara röst och ansikte (hjärnan, appen och minnet får vara kvar).
#   .\byt_uppskalning.ps1 gammal   Real-ESRGAN och fotots detaljer (standard)
#   .\byt_uppskalning.ps1 ultra    NVIDIA:s videouppskalning ULTRA
#   .\byt_uppskalning.ps1          visa vilken som gäller
# Valet sparas i twin\private\uppskalning.txt (gitignorerat) och gäller vid varje start tills det byts igen.
param([ValidateSet('gammal', 'ultra')][string]$Val)

$ErrorActionPreference = 'Stop'
$fil = Join-Path $PSScriptRoot 'twin\private\uppskalning.txt'  # gitignorerat
$nu = if (Test-Path $fil) { (Get-Content $fil -Raw).Trim() } else { 'gammal' }
if (-not $Val) { Write-Host "Uppskalning: $nu"; return }
New-Item -ItemType Directory -Force (Split-Path $fil) | Out-Null
Set-Content -Path $fil -Value $Val -Encoding utf8
Remove-Item Env:AF_VSR, Env:AF_UPPSKALA, Env:AF_DETALJ, Env:AF_STORLEK -ErrorAction SilentlyContinue  # valet ovan ska gälla
Write-Host "Uppskalning: $nu -> $Val. Startar om röst och ansikte ..."
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'tvilling_gpu.py|voice_server_vox.py|af_server.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 3
& (Join-Path $PSScriptRoot 'start_tvillingen.ps1')
