# Inspelningsstation för Live Link Face

Datorn visar en instruktion i taget ("Läs meningen", "Lyssna och nicka", "Skratta" …) och startar och stoppar
inspelningen på iPhonen via Live Link Face (LLF). När en tagning är klar skickar telefonen videon (med ljud) och
blendshape-CSV:n till datorn automatiskt. Allt hamnar i `twin/private/livelinkface/<datum>/<tagning>/`, som är
gitignorerat. Inget laddas upp någonstans. Trafiken går bara mellan telefonen och datorn i hemnätet.

Telefon: **iPhone 14 Pro** (TrueDepth-kameran behövs för ARKit-läget). Android-appen har ingen dokumenterad
fjärrstyrning, se "Manuellt läge" längst ner.

## 1. En gång: inställningar

**Samma wifi.** Datorn och telefonen måste vara på samma wifi/hemnät (inte gästnätet, och inte mobildata på
telefonen).

**Datorns IP.** Servern skriver ut den när den startar ("Datorns IP mot telefonen"). Den här datorn har just nu
`192.168.50.170` på hemnätet (kolla med `ipconfig` om det ändrats).

**Telefonens IP.** På iPhonen: Inställningar → Wi-Fi → (i) vid nätet → IP-adress. Skriv in den överst på
inspelningssidan, eller starta servern med `--telefon <IP>`.

**I LLF-appen** (kugghjulet uppe till vänster):
1. **Capture mode / läge: Live Link (ARKit).** Då spelas en .mov med ljud in, och blendshapes strömmas live.
   (MetaHuman Animator-läget fungerar också för video. Epic beskriver inte hur `/RecordStopConfirm` och
   `/Transport` beter sig där, så börja med ARKit.)
2. **OSC Server: Enabled.** Under Listener står telefonens port (8000 på Robins iPhone). Är den något annat,
   starta servern med `--osc-telefon <porten>`. Target kan stå som None, eftersom servern sätter det själv
   (`/OSCSetSendTarget`).
3. **RTSP Server: Enabled** (port 8554, path `stream`). Med `--rtsp` spelar datorn dessutom in strömmen själv
   (`video.mp4`, H.264 1080×1440, ca 60 fps, med ljud). Den blir en reservkopia om överföringen från telefonen
   skulle misslyckas, och den fungerar även helt utan OSC. Kräver ffmpeg.
4. **Live Link → Targets:** du behöver inte lägga till något. Servern ber appen att lägga till datorn som mål
   (`/AddLiveLinkAddress`, port 11111) och tar inte bort de mål som redan finns. Vill du göra det själv: lägg
   till datorns IP. Starta då servern med `--inte-livelink-mal`.
5. **Timecode:** System Timer räcker.
6. Ha appen **öppen i förgrunden** med skärmen på medan du spelar in. iOS pausar appen i bakgrunden.

**Windows-brandväggen:** telefonen behöver nå datorn på UDP 8000 (OSC-svar), TCP 8796 (filerna) och UDP 11111
(Live Link). På Robins dator finns reglerna "LLF-station UDP (8000, 11111)" och "LLF-station TCP (8796)" (privat
nät, bara 192.168.50.0/24, bara Python 3.12).

**Provat 2026-12-07 med iPhone 14 Pro i MetaHuman Animator-läget:** /RecordStart, /RecordStop och /Transport
fungerade. Telefonen gav relativa sökvägar (`20261207_<slate>_<take>/<slate>_<take>_iPhone.mov`). .mov-filen
(1080×1440, ca 60 fps, AAC-ljud) och .csv kom över. I det läget strömmas inga ARKit-blendshapes på 11111, så
`livelink.csv` blir tom och tas bort.

## 2. Varje gång: spela in

```powershell
$env:LLF_MAPP = "C:\Users\robin\Documents\robin\twin\private\livelinkface"; python twin/llf/server.py --telefon 192.168.50.151 --rtsp
```
(telefonens IP står i appen under Settings → Wi-Fi Address. `LLF_MAPP` behövs bara när servern körs från en
arbetskopia, så att filerna hamnar i huvudrepots `twin/private/`). Öppna **http://127.0.0.1:8795** i webbläsaren på datorn. Ställ telefonen på stativ
med frontkameran mot dig, i ögonhöjd, ca 40–60 cm bort.

Kolla raden överst på sidan:
- **Telefon: svarade för … s sedan · batteri …** betyder att OSC fungerar åt båda hållen.
- **Live Link: … bilder/s** betyder att blendshapes kommer fram. Det syns bara i ARKit-läget.

Sedan för varje instruktion:
- **● Spela in** (eller mellanslag): telefonen börjar spela in, med instruktionens namn som slate och ett
  löpnummer som take. Sidan räknar ner 3–2–1. Sedan syns en röd ram och **● SPELAR IN**, och tiden räknas ner.
- När tiden är slut stoppas tagningen automatiskt. **■ Stoppa** stoppar tidigare.
- Filerna hämtas direkt. Statusraden säger "2/2 filer sparade". En lång tagning kan ta en stund över wifi.
- **↺ Gör om** spelar in samma instruktion igen som nästa take. Den förra sparas också.
- **Nästa →** (pil höger) och **Hoppa över** (S). Klicka i listan till vänster för att välja fritt.

Hela listan tar ca 12 minuter ren inspelning, 15–20 minuter med pauser. Om du startar om servern samma dag
fortsätter den där du slutade (`station_status.json` i dagens mapp).

## Vad som sparas

```
twin/private/livelinkface/2026-12-07/
  station_status.json          vilka instruktioner som är klara, telefonens IP
  las_sv_1_01/
    <slate>_<take>_iPhone.mov  video + ljud från telefonen (via /Transport)
    <slate>_<take>_iPhone.csv  LLF:s egen blendshape-CSV (via /Transport)
    video.mp4                  datorns egen inspelning av RTSP-strömmen (med --rtsp)
    livelink.csv               blendshapes som datorn tog emot live, en rad per bild (61 kurvor + tid)
    info.json                  instruktionen, manus, tider för start/stopp och nedräkning, telefonens svar
```

## Ändra instruktionerna

Allt står i [instruktioner.json](instruktioner.json): `id` (blir slate-namnet, använd a–z, 0–9 och _),
`titel`, `instruktion`, `manus` (visas stort, radbrytningar med `\n`) och `sekunder` (0 betyder att du stoppar
själv). Sidan läser om filen hela tiden, så ladda bara om den.

## Protokollet (Epics dokumentation)

Källa: Epic, *Recording Face Animation on iOS Device*
(dev.epicgames.com/documentation/en-us/unreal-engine/recording-face-animation-on-ios-device-in-unreal-engine).

| Datorn skickar | Argument | Telefonen svarar |
|---|---|---|
| `/OSCSetSendTarget` | IP (string), port (int32) | `/OSCSetSendTargetConfirm` |
| `/AddLiveLinkAddress` | IP (string), port (int32) | – |
| `/BatteryQuery` | – | `/Battery` level (float32) |
| `/RecordStart` | slate (string), take (int32) | `/RecordStartConfirm` timecode (string) |
| `/RecordStop` | – | `/RecordStopConfirm` timecode, CSV-sökväg, MOV-sökväg (strings) |
| `/Transport` | "IP:port" (string), sökväg (string) | ansluter med TCP till IP:port och skickar filen |

`/Transport`: telefonen öppnar en TCP-anslutning till datorn och skickar först filens storlek som int32
(big-endian), sedan filen. Det blir en fil per kommando.

Live Link-paketen på UDP 11111 är inte dokumenterade av Epic. [livelink.py](livelink.py) följer formatet från
community-källor (version 6, 61 float32 big-endian). Paket som inte stämmer ignoreras. Om `livelink.csv` saknas
eller ser konstig ut fast sidan visar bilder/s: säg till.

## Prov utan telefon

```powershell
python twin/llf/test_osc.py
```
Det provar OSC-kodningen byte för byte mot exemplet i OSC 1.0-specifikationen, och Live Link-paketen.

Hela flödet går att köra mot en låtsastelefon. Den svarar som LLF enligt dokumentationen och skickar påhittade
filer.
```powershell
python twin/llf/falsk_telefon.py --port 9000
```
```powershell
python twin/llf/server.py --telefon 127.0.0.1 --osc-telefon 9000 --osc-lyssna 8001
```

## Manuellt läge (Android, eller om OSC inte svarar)

```powershell
python twin/llf/server.py --manuell
```
Sidan fungerar likadant, men du trycker själv på inspelningsknappen i appen när nedräkningen börjar och stoppar
när sidan säger till. Instruktioner och tider sparas i `info.json`. Kopiera sedan tagningarna från telefonen
till datorn och matcha dem mot instruktionerna efter tid:
```powershell
python twin/llf/importera.py <mappen med tagningarna> --kor
```
Utan `--kor` visas bara vad som skulle kopieras.

## Felsökning

- **"Telefon: inget svar än".** Kontrollera telefonens IP och OSC-port, att OSC är på i appen, att appen är
  öppen och att brandväggen släpper in Python.
- **"telefonen bekräftade inte stoppet".** Tagningen finns kvar i appen. Kopiera den för hand och använd
  `importera.py`.
- **Filöverföringen tar slut på tid** (standard 300 s per fil). Höj den med `--transport-timeout 900`.
- **Porten är upptagen.** Byt port med `--http-port` eller `--tcp-port`. På Windows delas portar aldrig tyst.
