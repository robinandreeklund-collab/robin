# Hjärnan: Qwen i LM Studio + minne + verktyg

Tvillingens hjärna körs helt lokalt på RTX 5090-datorn mot LM Studios OpenAI-kompatibla API.
Allt den sparar (minnen, inköpslista, påminnelser, samtal) ligger i `data/tvilling.db` (SQLite, gitignorerad).

## Sätta upp och köra

```powershell
cd brain
powershell -ExecutionPolicy Bypass -File setup.ps1   # venv, laddar ner/laddar modellerna, kan köras om
.venv\Scripts\python.exe chat.py                      # prata som Robin
.venv\Scripts\python.exe chat.py --vem elsa --visa-verktyg   # som ett barn, visa verktygsanrop
```

## Modeller (laddas med fasta namn av `setup.ps1`)

| Namn i API:t | Modell | VRAM | Varför |
|---|---|---|---|
| `robin-hjarna` | `qwen/qwen3.8-27b` (GGUF), 16k kontext | ca 17 GB | Bra svenska och tool calling. Thinking av (`reasoning_effort: none`). |
| `robin-minne` | `bge-m3` (GGUF, 1024 dim) | ca 1 GB | Flerspråkig embedding. `nomic-embed-text` som fanns är bara tränad på engelska. |

Med MuseTalk (ca 3,5 GB) blir det ca 22 GB av 32, så det finns plats för svensk STT och TTS.
`nvidia/nemotron-3-nano-omni` finns också nedladdad men används inte.

## Uppmätt (2026-11-30, RTX 5090)

- **0,4 s till första ordet**, även med verktygsanrop. Själva modellen: 0,1 s till första token.
- **Ca 92 token/s** i ren generering (LM Studios statistik, `/api/v0/chat/completions`). En tät 27B i Q4_K_M
  är ca 16,5 GB som måste läsas per token. Med 5090:ans 1,8 TB/s blir taket ca 108 token/s, så det är ca 85 %
  av vad kortet klarar. Ett tidigare mätt värde på 55 token/s var fel: det innehöll 2 s väntan på `localhost`.
- Med thinking påslaget tar samma svar ca 4,5 s, eftersom modellen först resonerar på engelska.
- **Använd `127.0.0.1`, inte `localhost`**: på Windows provas IPv6 först, och varje anrop väntade då 2 s.

## Hur det hänger ihop

| Fil | Vad |
|---|---|
| `persona.md` | Hur Robin är och pratar. **Mall, Robin fyller i.** Läggs i systemprompten varje gång. |
| `robin_brain/twin.py` | Bygger systemprompten (persona, datum, vem som pratar, relevanta minnen), strömmar svaret och kör verktygen. |
| `robin_brain/memory.py` | Minne i lager: `familj` (alla), `person` (den det gäller + Robin), `privat` (bara Robin). Stoppar dubbletter. |
| `robin_brain/tools.py` | Inköpslista, påminnelser, `kom_ihag`, `glom_minne`. |
| `chat.py` | Terminalchatt för att testa. |

**Behörighet ligger i koden, inte i modellen.** Ett barn får aldrig se privata minnen eller andras
personliga minnen, och får inte verktyget `glom_minne` alls. Barn kan bara skapa påminnelser åt sig själva.
Testat: Robin sparade en privat överraskningsresa, och när Elsa frågade om resor visste tvillingen inget.

Vem som pratar anges med `--vem` tills vidare. Senare avgörs det av enheten och rösten (research §6d).

## Nästa steg

- Robin fyller i `persona.md` (och gärna exempel på hur han skriver och pratar).
- Svensk tal till text lokalt (KB-Whisper via faster-whisper) och Robins röst (TTS), sedan ihopkoppling med
  ansiktet (`twin/demo`, MuseTalk går i 53 fps på 5090:an).
- Notis till Robin om ett barn säger något oroande, och en vy där han kan läsa barnens samtal.
