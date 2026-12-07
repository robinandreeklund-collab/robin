# Tvillingen i Google Meet (demo)

Tvillingen går med i ett Meet-möte som gäst, "Robin (AI)", och pratar med Avatar Forcing-ansiktet och VoxCPM-rösten.
Den hör de andra via mötets ljud och svarar som i appen (första ljud och bild efter cirka 1,3–1,8 s).

```
Meet-sidan i en egen Chrome  <- sida.js (injicerad före Meets kod)
   kamera   = canvas med ansiktet (tomgång, och talbilder från /api/rt)
   mikrofon = tvillingens röst (WebAudio)
   mötesljud -> motesrobot.mjs -> /api/listen (Whisper, test=1) -> /api/rt (kanal=meet) -> tillbaka in i sidan
```

## Köra
1. Webbappen ska vara igång och uppvärmd (8790), med ansiktet (8794) och rösten (8797).
2. Skapa ett möte i Google Meet (meet.google.com -> *New meeting*) och kopiera länken.
3. Starta roboten på 5090-datorn:
   ```powershell
   node twin\meet\motesrobot.mjs https://meet.google.com/abc-defg-hij --vem penelope
   ```
   `--vem` är den tvillingen pratar med (`teresa`, `penelope`, `pernilla`, ... eller `gast` för någon okänd).
4. En egen Chrome öppnas, skriver namnet och ber om att få gå med. Klicka **Admit / Släpp in** i mötet.
5. Prata. Avsluta med Ctrl+C eller genom att stänga Chrome-fönstret.

Styrport (bara på datorn): `POST http://127.0.0.1:8785/fraga` med en text gör som om någon i mötet sa den, till exempel för att låta honom hälsa först:
```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8785/fraga -Body 'Hälsa på alla i mötet' -ContentType 'text/plain; charset=utf-8'
```

## Vad som gäller
- Ingen inloggning: roboten är gäst och har en egen Chrome-profil (`brain/data/meet_chrome`, gitignorerad).
- Kanalen är begränsad som WhatsApp: inga verktyg (hemmet, listor, påminnelser, minnen) och inget privat.
- Mötesljudet tolkas med `test=1`, så ingens röst sparas för röstträning. Samtalet sparas som ett vanligt samtal med `--vem`.
- Halv duplex: medan han pratar lyssnar han inte (ingen avbrytning än).

## Demon med intervjuaren "Sam"
1. Tvillingen i mötet: `node twin\meet\motesrobot.mjs <länk> --vem publik` (offentligt läge: inga familjenamn eller orten).
2. Intervjuaren: `node twin\meet\intervjuare.mjs <länk>`. Den går med som "Sam", visar ett titelkort, ställer frågorna i
   `fragor.txt` (rad: `språk|fråga`, sv/en/de) och spelar in mötets egna strömmar till `twin/private/demo/` (gitignorerad).
3. Värden släpper in båda, med egen kamera och mikrofon avstängda.

Sams röst är påhittad (VoxCPM utan referens, sparad som `twin/voice/ljud/roller/sam.wav`), ingen verklig persons röst.
Frågorna läses in i förväg (`intervjuare.mjs --bara-ljud`). Svenska och tyska blir ibland otydliga med en engelsk röst,
så varje fråga läses in tills appens tolkning (`/api/stt`) hör den på rätt språk med minst 80 % rätt (`--forsok 6`;
ett godkänt ljud får en `.ok`-fil bredvid sig i `%TEMP%\meet_fragor`).

I tvillingens kamera (1280x720) syns, utöver ansiktet: skillen som valts för svaret (till exempel "Senior developer",
`brain/skills/senior_utvecklare`), whiteboarden när mattehjälpen ritar (appens egen ritkod ur `app.html`) och textning av
det han säger. Generalrepetition utan Google: `node twin\meet\test_demo.mjs` (webm i %TEMP%).

## Test utan Google
```powershell
node twin\meet\test_mote.mjs "Hej Robin! Vad har ni gjort i helgen?"
```
En lokal sida gör som Meet (getUserMedia och två WebRTC-anslutningar). "Systern" ställer frågan med VoxCPM-rösten,
och sidan spelar in det hon skulle se och höra (webm i %TEMP%). 2026-12-03: frågan hördes rätt, svaret började efter
1,3 s, bild och röst kom fram.

Riktigt Meet 2026-12-03: gästanslutningen fungerar (Meet visar numera "Continue as guest" före namnfältet), värden släppte in, ansiktet syntes och Meet visade talarikonen när han svarade på en fråga via styrporten. Riktig röst: Meet 2026 spelar upp mötesljudet med Web Audio, inte via WebRTC-spåren (de mätte nivå 0 medan någon pratade). sida.js tappar därför av allt som kopplas till sidans högtalare. Med det hörde han "Hejsan." och svarade efter 1,4 s.

Riktigt Meet 2026-12-07 (repetition efter nattens latensarbete, `fragor_snabb.txt`, sex frågor): svaret hördes hos
intervjuaren 0,70–1,09 s efter frågans slut (median 0,93 s; det lokala testmötet 0,72 s, skillnaden är Meets ljudväg åt
båda håll). Tvillingens sida: 0 sena bilder, längsta bildavstånd 56 ms. I inspelningen: 14 korta upprepade bilder
(0,12–0,16 s) på 245 s, 13 av dem i skarven mellan svar och lyssnande och en mitt i ett svar. Glappen i testmötet
(1–21 per svar) var alltså testriggens egna.

Meet-demon 2026-12-07 (`fragor_demo3.txt`, 16 frågor, 8 min 56 s, `twin/private/demo/meet_demo_202612070806.mp4`):
svaret hördes 0,70–1,35 s efter frågan (median 0,89 s), 0 sena bilder från tvillingen. Första tagningen hade 6,6 s
tystnad före sista svaret: frågan fortsatte efter en paus, och en spekulation på den andra halvan höll hjärnans lås.
`spek_ta` avbryter nu en spekulation som räknar på en annan text; i omtagningen kom svaret direkt.
