# Startar en dold tjänst med loggfiler, utan Start-Process -RedirectStandardOutput/-Error.
# PowerShell öppnar de filerna med "skriv igenom" (FILE_FLAG_WRITE_THROUGH): varje loggrad måste ner på disken innan
# programmet får fortsätta. Mätt 2026-12-10 med samtidig diskaktivitet: 32-35 ms per rad (median), som mest 178 ms, mot
# 0,04 ms med cmd:s omdirigering. Hjärnan skriver flera rader per fråga i samma tråd som svarar.
function Start-DoldTjanst([string]$Program, [string[]]$Argument, [string]$Ut, [string]$Fel, [string]$Mapp = (Get-Location).Path) {
    $rad = (@($Program) + $Argument | ForEach-Object { if ($_ -match '[\s&()^|<>]' -and $_ -notmatch '^".*"$') { "`"$_`"" } else { $_ } }) -join ' '
    Start-Process $env:ComSpec -WorkingDirectory $Mapp -WindowStyle Hidden -ArgumentList "/d /s /c `"$rad 1>`"$Ut`" 2>`"$Fel`"`""
}
