# Demo på Z13:an (AMD): riktig video + läppsynk

TalkingGaussian (`twin/gaussian/`) kräver CUDA-tillägg och väntar på RTX 5090:an. För att få en demo **nu**,
på ASUS ROG Flow Z13 (Ryzen AI Max+ 395, Radeon 8060S / gfx1151), använder vi spår A:s lokala byggsten från
researchen (§6f): **MuseTalk 1.5**, som läppsynkar en riktig video av Robin efter ett ljudklipp.

- Blinkningar, huvudrörelser och hud kommer från **Robins egen video** (den spelas i loop fram och tillbaka).
  Bara munregionen genereras. Därför ser det ut som video av honom, inte som en deformerad bild.
- Ingen egen CUDA-kod: bara vanlig PyTorch, som går på Radeon via AMD:s TheRock-byggen (ROCm 7.14, gfx1151).
- MuseTalks mmpose/mmcv-steg (DWPose) går inte att bygga här och är ersatt av MediaPipe i
  [`mp_preprocessing.py`](mp_preprocessing.py). MuseTalk-koden körs i övrigt oförändrad.

## Sätta upp

```powershell
winget install Gyan.FFmpeg      # om ffmpeg saknas
cd twin\demo
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Skriptet skapar `.venv`, installerar PyTorch för gfx1151 och beroendena, klonar MuseTalk och hämtar vikterna
(ca 3,8 GB). Allt det hamnar i gitignorerade mappar.

## Köra

Lägg Robins material i `twin/demo/private/` (gitignorerad, laddas aldrig upp):

- **Video:** 10–60 s, framifrån, stilla, ansiktet i alla bilder, helst 25 fps. Samma råd som
  [INSPELNING.md](../gaussian/INSPELNING.md), men den behöver inte vara lika lång. Gärna mest lyssnande med
  stängd mun, eftersom munnen ändå genereras.
- **Ljud:** ett röstmemo från Robin (wav/mp3/m4a).

```powershell
.venv\Scripts\python.exe run_demo.py --video private\robin.mp4 --audio private\memo.wav --name robin
# nya ljudklipp utan att förbereda videon igen:
.venv\Scripts\python.exe run_demo.py --video private\robin.mp4 --audio private\memo2.wav --name robin --reuse
```

Resultatet: `MuseTalk\results\v15\avatars\robin\vid_output\<ljudfilens namn>.mp4`.

## Prestanda och AMD-fällor (uppmätt 2026-11-29)

- Provet med MuseTalks exempelvideo: 200 bilder (8 s) på ca 22 s, alltså **ca 9 bilder/s**. Det är inte realtid
  (25 fps), men duger för en demo som renderas till fil. Hela körningen med `--reuse` tar ungefär en minut.
- `MIOPEN_FIND_MODE=FAST` sätts av `run_demo.py`. Utan den kan MIOpens sökning efter faltningskärnor stå
  i över en timme utan att något händer.
- MIOpens batchnorm kraschar (`miopenStatusUnknownError`) på gfx1151, så ansiktsparsern körs med
  PyTorchs egna kärnor (också i `run_demo.py`).
- En Python-process som har använt GPU:n kan ibland hänga sig vid avslut, trots att jobbet är klart.
  Titta i `vid_output/`. Står processen kvar går den att döda.

## Begränsningar

- Det här är en **demo**, inte målet. Huvudet rör sig som i den inspelade videon, inte efter vad som sägs.
  Bättre rörelser (TalkingGaussian eller LivePortrait för huvud och uttryck) kommer på 5090:an.
- MuseTalk är tränat mest på kinesiska och engelska. Svenska ljud som "sj" och "y" kan bli ungefärliga.
- Munregionen är 256×256 och kan se mjukare ut än resten av ansiktet i 4K. Använd 1080p.
