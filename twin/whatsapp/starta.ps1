# Startar WhatsApp-bryggan och en Cloudflare-tunnel till den, och skriver ut det som ska in i Meta-appen.
#   powershell -ExecutionPolicy Bypass -File twin\whatsapp\starta.ps1
# Snabbtunneln (trycloudflare.com) får en ny adress vid varje start: uppdatera då Callback URL i Meta-appen.
# Bara /webhook nås utifrån, och varje anrop kontrolleras med appens hemlighet (X-Hub-Signature-256).
$ErrorActionPreference = 'Stop'
$repo = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$py = Join-Path $repo 'brain\.venv\Scripts\python.exe'
$logg = Join-Path $env:TEMP 'whatsapp_tunnel.log'
$blogg = Join-Path $env:TEMP 'whatsapp_brygga.log'
$cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cf) { $cf = 'C:\Program Files (x86)\cloudflared\cloudflared.exe' }

Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match 'whatsapp\\brygga\.py' |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Get-CimInstance Win32_Process -Filter "Name='cloudflared.exe'" | Where-Object CommandLine -match '127\.0\.0\.1:8793' |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }

# Båda får egna loggfiler: ärvd utdata höll annars kvar den som startade skriptet tills tunneln stängdes.
$env:PYTHONIOENCODING = 'utf-8'
Start-Process -FilePath $py -ArgumentList '-u', (Join-Path $repo 'twin\whatsapp\brygga.py') -WindowStyle Hidden `
  -RedirectStandardOutput $blogg -RedirectStandardError (Join-Path $env:TEMP 'whatsapp_brygga_fel.log')
Remove-Item $logg -ErrorAction SilentlyContinue
Start-Process -FilePath $cf -ArgumentList 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:8793' -WindowStyle Hidden `
  -RedirectStandardError $logg -RedirectStandardOutput (Join-Path $env:TEMP 'whatsapp_tunnel_ut.log')

$url = $null
for ($i = 0; $i -lt 60 -and -not $url; $i++) {
  Start-Sleep 1
  if (Test-Path $logg) { $m = Select-String -Path $logg -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -First 1
    if ($m) { $url = $m.Matches[0].Value } }
}
$k = Get-Content (Join-Path $repo 'brain\data\whatsapp.json') -Raw | ConvertFrom-Json
if ($url) {
  Write-Host "`nIn i Meta-appen (WhatsApp -> Configuration -> Webhook):"
  Write-Host "  Callback URL:  $url/webhook"
  Write-Host "  Verify token:  $($k.verify_token)"
  Write-Host "  Webhook fields: messages (Subscribe)"
  Write-Host "Bryggans logg: $blogg`n"
} else { Write-Host "Tunneln gav ingen adress, se $logg (429 = for manga snabbtunnlar just nu, forsok igen om en stund)" }
