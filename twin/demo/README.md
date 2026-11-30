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

## Demo från ett enda foto

Utan video går det att börja från ett foto. **LivePortrait** ger fotot huvudrörelser från en exempelvideo, och
MuseTalk lägger sedan på munnen. Det provades 2026-11-29 med Robins selfie och Windows svenska röst Bengt.

```powershell
git clone --depth 1 https://github.com/KwaiVGI/LivePortrait.git
.venv\Scripts\python.exe -m pip install onnxruntime pyyaml scipy lmdb rich "tyro==0.8.5" pykalman scikit-image onnx
# vikterna (ca 630 MB) i LivePortrait\pretrained_weights:
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as s; s('KwaiVGI/LivePortrait', local_dir='LivePortrait/pretrained_weights', allow_patterns=['liveportrait/*','insightface/*'])"

ffmpeg -i private\robin.jpg -vf scale=1024:-2 private\robin_1024.jpg
.venv\Scripts\python.exe run_liveportrait.py -s private\robin_1024.jpg -d LivePortrait\assets\examples\driving\d14.mp4 -o private\lp --animation_region pose
ffmpeg -i private\lp\robin_1024--d14.mp4 -r 25 -an private\robin_rorelse.mp4
.venv\Scripts\python.exe run_demo.py --video private\robin_rorelse.mp4 --audio private\rost.wav --name robin_foto
```

**Bättre: egen tomgångsrörelse** ([`idle_motion.py`](idle_motion.py)). Ingen annans video behövs. Skriptet
genererar lugna huvudrörelser (mjuka svängningar, högst `--amp` grader, standard 2,5) och blinkningar
(ca 0,2 s, var 2:a–6:e sekund, ibland dubbla) genom LivePortraits retargeting. 20 s tar ca 1,5 min.

```powershell
.venv\Scripts\python.exe idle_motion.py private\robin_1024.jpg private\robin_tomgang.mp4 --seconds 20
.venv\Scripts\python.exe run_demo.py --video private\robin_tomgang.mp4 --audio private\rost.wav --name robin_tomgang
```

Om exempelvideon ovan:
- `--animation_region pose` tar bara huvudrörelsen. Exempelvideornas miner är överdrivna (himlande ögon och
  grimaser), så uttrycken lämnas kvar. Det betyder också att **blinkningar saknas**.
- [`run_liveportrait.py`](run_liveportrait.py) kör LivePortrait utan MIOpen (samma batchnorm-fel) och med
  UTF-8-utskrift.
- Tid: LivePortrait ca 4 min för 18 s, MuseTalk ca 4,5 min med förberedelse. Det är inte realtid.

## RTX 5090 (uppmätt 2026-11-30)

`setup.ps1` känner av NVIDIA och installerar PyTorch med CUDA 12.8 (sm_120). AMD-lösningarna nedan (MIOpen
avstängt) körs bara på ROCm. Python 3.12 fungerar om 3.11 saknas.

| Prov: MuseTalks exempel, 1500 bilder (60 s ljud), `--batch-size 20` | Tid | Bilder/s |
|---|---|---|
| Förberedelse av videon (första gången) | ca 70 s | |
| Läppsynk + sparade bilder + mp4 (`--reuse`) | 50 s | ca 30 |
| Bara läppsynk (`--reuse --skip-save`) | 28 s | **ca 53** |

Själva läppsynken går alltså i dubbel realtid och använder ca 3,4 GB VRAM. Det som är långsamt är att spara
png-bilder till disk. För realtid ska bilderna strömmas direkt (WebRTC) i stället för att sparas.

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
