# Gör de två filerna till GitHub av en inspelning från demo_spela_in.mjs.
#   .\twin\app\demo_exportera.ps1                 den senaste inspelningen
#   .\twin\app\demo_exportera.ps1 -Fil <sökväg>   en annan
# twin-demo.mp4: 1080p, till docs/. twin-demo-readme.mp4: under 10 MB, GitHubs gräns för en spelare i README.
param([string]$Fil)
$ErrorActionPreference = 'Stop'
$D = Join-Path $PSScriptRoot '..\private\demo' | Resolve-Path
if (-not $Fil) { $Fil = (Get-ChildItem "$D\arkitektur_*.mp4" | Sort-Object LastWriteTime | Select-Object -Last 1).FullName }
$langd = [double]::Parse((ffprobe -v error -show_entries format=duration -of csv=p=0 $Fil), [cultureinfo]::InvariantCulture) - 2
$t = $langd.ToString('0.0', [cultureinfo]::InvariantCulture); $logg = Join-Path $env:TEMP 'demo_exportera'
$ljud = 'loudnorm=I=-16:TP=-1.5:LRA=11'

function Convert-Film([string]$Ut, [string]$Filter, [int]$Kbit, [string[]]$Kodare, [string[]]$Ljudval) {
    $v = @('-y', '-v', 'error', '-i', $Fil, '-t', $t, '-vf', $Filter, '-c:v', 'libx264', '-b:v', "${Kbit}k", '-passlogfile', $logg) + $Kodare
    ffmpeg @v -pass 1 -an -f null NUL
    if ($LASTEXITCODE) { throw "ffmpeg misslyckades (pass 1): $Ut" }
    ffmpeg @v -pass 2 -pix_fmt yuv420p -af $ljud -ar 48000 -c:a aac @Ljudval -movflags +faststart "$D\$Ut"
    if ($LASTEXITCODE) { throw "ffmpeg misslyckades (pass 2): $Ut" }
    '{0}: {1:n1} MB' -f $Ut, ((Get-Item "$D\$Ut").Length / 1MB)
}

"Källa: $Fil ($t s)"
Convert-Film 'twin-demo.mp4' 'fps=30' 1300 @('-preset', 'medium') @('-b:a', '128k')
$kbit = [math]::Floor(9.4e6 * 8 / $langd / 1000 - 56)  # det som ryms i 9,4 MB när ljudet har tagit sitt
Convert-Film 'twin-demo-readme.mp4' 'fps=25,hqdn3d=2:2:6:6,scale=1152:-2:flags=lanczos' $kbit @('-preset', 'veryslow', '-tune', 'animation') @('-ac', '1', '-b:a', '56k')
