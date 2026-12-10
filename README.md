# Robin: en digital tvilling i realtid

En AI-version av Robin som man pratar med i webbläsaren. Den ser ut som Robin, talar med Robins röst, minns vad som sagts och
kan göra saker i hemmet. Allt körs lokalt på en dator med ett RTX 5090. Svenska är huvudspråket, och engelska och
tyska fungerar också.

**Svarstid:** från sista ordet tills tvillingen hörs tar det cirka **0,6 s i median**, mot 1,27 s före
optimeringen den 10 december 2026. För hela frågor är medianen cirka 0,46 s. Målet är under 0,5 s för alla repliker, och dit
är det en bit kvar.

## Så fungerar det

```mermaid
flowchart LR
    M[Mikrofon] --> L[Lyssnaren<br/>tal, text och turslut]
    L -->|text medan du pratar| H[Hjärnan<br/>språkmodell, minne, verktyg]
    H -->|första frasen| R[Rösten]
    R -->|ljud| A[Ansiktet]
    A -->|bild och ljud| W[Webbläsaren eller Meet]
    M -.->|lyssnar och nickar| A
```

| Del | Modell eller teknik | Port | Kod |
|---|---|---:|---|
| App och samtalslogik | Python, en webbsida utan ramverk | 8790 | [twin/app](twin/app) |
| Tal till text, svenska | KB-Whisper large, egen strömmande körning | 8796 | [twin/asr](twin/asr) |
| Tal till text, andra språk | Whisper large-v3-turbo | i appen | [twin/app](twin/app) |
| Turslut (har du pratat klart?) | Silero VAD, Smart Turn och textregler | i appen | [lyssna.py](twin/app/lyssna.py) |
| Hjärnan | Qwen 3.5 9B, FITQ 5,0 bpw i TensorFold | 1234 | [brain](brain) |
| Minnessökning | bge-m3 och en reranker | 8799 | [reranker_server.py](brain/reranker_server.py) |
| Rösten | VoxCPM2 med LoRA på Robins röst | 8797 | [twin/voice](twin/voice) |
| Ansiktet | Avatar Forcing med CUDA-grafer och TensorRT | 8794 | [twin/avatarforcing](twin/avatarforcing) |
| Igenkänning av ansikte och röst | lokalt, på processorn | 8792 | [twin/voice](twin/voice) |
| Hemstyrning | Home Assistant i WSL | 8123 | [hemmet.py](brain/robin_brain/hemmet.py) |

Rösten, ansiktet och den svenska taltolken delar process ([twin/gpu](twin/gpu)), eftersom Windows annars turas om mellan dem
på grafikkortet.

## Prestanda

Alla tider räknas **från sista ordet tills tvillingen hörs** om inget annat står. Underlaget är 30 inspelade repliker av
Robin som spelas genom hela kedjan i realtid, med röst, ansikte och hjärna igång samtidigt på samma kort.

### Före och efter (2026-12-10)

| | Före | Efter |
|---|---:|---:|
| Alla repliker, median | 1,27 s | **0,66 s** |
| Alla repliker, tre av fyra inom | 1,41 s | 0,82 s |
| Hela frågor, median | 1,27 s | **0,46 s** |
| Svar under 0,5 s | 0 % | 35 % |
| Tvillingen märker att du är klar, median | 0,59 s | 0,27 s |
| Avbröt för tidigt | 4 av 30 | 4 av 30 |
| Hack i ljudet | 0 | 0 |

Raderna är en körning var, med 26 hela repliker. Fem andra körningar av samma slutversion eller nära varianter gav 0,62–0,64 s
för alla repliker. Skillnader under cirka 0,03 s är brus.

### Per typ av replik

| Typ | Före | Efter | Varför |
|---|---:|---:|---|
| Hela frågor | 1,27 s | 0,46 s | svaret hinner börja innan frågan är slut |
| Hemkommandon | 1,20 s | 0,68 s | få repliker, och i provet går de en omväg |
| Hälsningar och korta påståenden | 1,41 s | 0,90 s | tvillingen väntar med flit, det kommer ofta mer |

### I webbläsaren
Samma 30 repliker spelade i den riktiga sidan, med svaren uppspelade i sin helhet:

| | Resultat |
|---|---:|
| Alla repliker, median | 0,67 s |
| Hela frågor, median | 0,50 s |
| Uppehåll i bild och ljud | 0 |
| Överhoppade bilder | 1 |
| Repliker som gick fram | 28 av 30 |

Tiden genom mikrofon och högtalare ingår inte.

### I Meet (lokal repetition)

| Språk | Snabba svar av | Snabba svar på |
|---|---:|---:|
| Svenska, 5 frågor, median | 0,88 s | 0,47–0,51 s |
| Engelska, 6 frågor, median | inte mätt | 0,79 s |

Inga frysningar i någon av körningarna.
Här börjar svaret ofta med en kort reaktion, så tiderna går inte att jämföra rakt av med appens.

### Vad varje steg gav

| Steg | Vad som ändrades | Växel |
|---|---|---|
| Strömmande taltolk | Varje pass kontrollerar förra texten i ett steg och skriver bara det nya. Texten finns medan du pratar. | `TWIN_STROM` |
| Bakgrunden i förväg | Hjärnan läser minnen och läge medan du pratar, block för block. | `TWIN_FORLAS` |
| Svar och röst i förväg | Svaret börjar på det som hörts hittills. Ändras frågan kastas det. | `TWIN_FORE` |
| Snabbare turslut | Hela frågor avslutas efter 96 ms tystnad. Hälsningar får 600 ms. | `TWIN_SNABB` |
| Ansiktet börjar tidigare | Första bilderna räknas på 0,44 s ljud. | `AF_FORSTA_ALLA` |
| Talet börjar i bilden som visas | Köade lyssnarbilder släpps i stället för att spelas klart. | ingen |
| Hjärnan ger plats åt rösten | Den vilar högst 0,4 s medan rösten gör sitt första ljud. | `TWIN_HALL_MS` |
| Kastade svar släpps direkt | Motorn märker det efter 5 ms i stället för 50. | ingen |

Det här provades och valdes bort: högre grafikprioritet för hjärnan (långsammare), hjärnan i röstens process (ingen skillnad),
tätare steg i taltolken (ingen skillnad) och att rösten behåller ledigt grafikminne (ingen vinst). Alla siffror finns i
[research/snabba-svar-2026-12-10.md](research/snabba-svar-2026-12-10.md).

## Säkerhet och integritet

- **Inget görs i förväg.** Ett svar som räknas innan du pratat klart får varken spara något eller använda verktyg förrän det
  faktiskt används. Det är testat på en kopia av databasen, med 11 av 11 fall godkända.
- **Allt stannar hemma.** Foton, video, röstprov, minnen och samtal ligger i gitignorerade mappar: `twin/private/`,
  `twin/voice/ljud|samtal|prov/` och `brain/data/`.
- **Behörigheten ligger i koden, inte i modellen.** Barn ser aldrig privata minnen. I Meet och på WhatsApp finns inga verktyg.
- Barnens röster sparas aldrig, och familjefoton används bara till ansiktsigenkänning.

## Köra

Kräver Windows 11, ett RTX 5090 (tvillingen använder cirka 30,6 av 32 GB grafikminne) och gott om RAM. Modeller, byggd motor
och Robins egna data ingår inte i repot, så det går inte att klona och starta direkt.

```powershell
.\start_tvillingen.ps1            # starta det som saknas
.\start_tvillingen.ps1 -Status    # visa läget
.\start_tvillingen.ps1 -Stoppa    # stoppa allt utom Home Assistant
```

Öppna sedan <http://127.0.0.1:8790>. Appen värmer upp i ungefär en minut. Läget visas på <http://127.0.0.1:8790/halsa>.

| Vill du | Gör så här |
|---|---|
| stänga av alla snabba svar | `$env:TWIN_SNABBA_SVAR = '0'` före starten |
| stänga av en del | till exempel `$env:TWIN_FORE = '0'` |
| köra reservhjärnan (Q8_0 i llama.cpp) | `.\start_tvillingen.ps1 -Hjarna llama` |
| ge taltolken fler ord | `brain/data/tolk_ord.txt` (ord och namn) och `tolk_namn.txt` (ett namn per rad) |

Stoppa tvillingen innan du ändrar en växel. Det som redan kör lämnas annars orört.

## Vad som finns i repot

| Mapp | Innehåll |
|---|---|
| [brain](brain) | Hjärnan: minne, verktyg, persona och startskript. [brain/tensorfold](brain/tensorfold) har våra motorändringar |
| [twin/app](twin/app) | Webbappen och samtalslogiken |
| [twin/asr](twin/asr) | Den strömmande svenska taltolken |
| [twin/voice](twin/voice), [twin/avatarforcing](twin/avatarforcing), [twin/gpu](twin/gpu) | Rösten, ansiktet och deras gemensamma process |
| [twin/turslut_sv](twin/turslut_sv) | Träning och mätning av turslutet på svenska |
| [twin/meet](twin/meet) | Tvillingen som deltagare i Google Meet |
| [twin/whatsapp](twin/whatsapp) | Tvillingen på WhatsApp |
| [twin/llf](twin/llf) | Inspelningsstation för Live Link Face |
| [twin/eval](twin/eval) | Mätningar av röst, rörelse och hela kedjan |
| [research](research) | Undersökningar och mätresultat, daterade |
| `twin/demo`, `twin/ditto`, `twin/gaussian`, `twin/metahuman` | Tidigare spår för ansiktet |

[HANDOVER.md](HANDOVER.md) har historiken, kraven och arbetsreglerna.

## Kända begränsningar

- Målet under 0,5 s gäller hittills bara hela frågor.
- Tvillingen avbryter för tidigt i ungefär var åttonde replik, både före och efter optimeringen. Det gäller mest korta
  påståenden och repliker med en paus i mitten.
- Den strömmande taltolken hör ibland fel på korta eller otydliga ord.
- Starthälsningen spelas som ljud utan läpprörelser.
- Minnet kan innehålla motstridiga uppgifter, och då kan svaret växla mellan dem.
- Grafikminnet är nästan fullt. Andra tunga program på kortet gör svaren långsammare.

## Licenser

[TensorFold](https://github.com/ashhart/TensorFold) och VoxCPM2 har Apache 2.0, llama.cpp MIT och Smart Turn BSD-2.
**Avatar Forcing har CC BY-NC 4.0 och får inte användas kommersiellt.**
