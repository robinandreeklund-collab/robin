# Tvillingen, steg 2: fotorealistiskt 3D-huvud (Gaussian Splatting)

Här tränas ett 3D-huvud av dig på **din egen video**. Efter träningen kan huvudet säga vad som helst: ljud in, video ut med rätt munrörelser, blinkningar och huvudrörelser, lärda från hur *du* rör dig. Det ger samma utseende som i videon i stället för ett böjt foto.

Grund: [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian) (ECCV 2024, forskningskod). Det här paketet anpassar den till ett **RTX 5090**:
- PyTorch med CUDA 12.8 och kompilering för `sm_120` (Blackwell), plus små kompileringsfixar.
- **HuBERT** som ljudmodell i stället för DeepSpeech, som bara är tränad på engelska. HuBERT fungerar bättre för svenska.
- **MediaPipe** ersätter OpenFace (blink/uttryck) och EasyPortrait/mmcv (tandmasker). Det är två av de svåraste beroendena att installera, och de fungerar inte med nya PyTorch.
- **Ingen Basel Face Model:** `mp_tracking.py` ersätter TalkingGaussians 3D-ansiktsspårning (som kräver registrering
  för BFM). MediaPipe ger startläget för huvudet, sedan finjusteras huvudläge per bild, brännvidd och 46 stela
  ansiktspunkter med bundle adjustment. Med bara MediaPipes läge (3,8 px fel) blev ansiktet helt utsmetat; efter
  finjusteringen (1,05 px) blev det skarpt. `check_tracking.py` mäter felet.

> **Testat 2026-11-30** på RTX 5090 i WSL2 (Ubuntu 24.04) med Robins 3 min-video (4K 60 fps, mobil): förbehandling
> ca 10 min, träning ca 25 min (mun 7 min, ansikte 13 min, sammanfogning 2 min). Testvideon på de sista 17 s, som
> inte tränades: skarpt, igenkännbart ansikte med rätt huvudvinkel; munnen öppnar sig något mindre än i originalet.
> Rendering ca 150–200 bilder/s. Bakgrunden får ränder i kanterna där huvudet rört sig mycket.
> Fixar som behövdes: `#include <cstdint>` i rasteriseraren, inget `set -u` (condas aktiveringsskript), ingen
> pytorch3d, `libgles2 libegl1` för MediaPipe i WSL, och `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` för PyTorch ≥ 2.6.

## Det du behöver
- RTX 5090, **Linux eller Windows med WSL2** (Ubuntu 22.04/24.04), NVIDIA-drivrutin ≥ 570
- Miniconda/Miniforge, git, ffmpeg
- **RAM:** träningen laddar alla bilder i minnet, ca 32 GB per 5 000 bilder (3 min ≈ 4 500 bilder). Har du 32 GB RAM, spela in ca 3 min.
- Ca 30 GB disk

## Steg
1. **Spela in** enligt [INSPELNING.md](INSPELNING.md).
2. **Installera** (en gång, ca 20–40 min):
   ```bash
   ./setup.sh
   ```
   I WSL behövs också `apt install git ffmpeg build-essential libgl1 libgles2 libegl1`.
3. **Träna** (ca 1–3 h):
   ```bash
   ./run.sh min_inspelning.mp4 robin
   ```
   I slutet skapas en testvideo där tvillingen säger samma sak som slutet av inspelningen, bredvid originalet. Det är det ärligaste sättet att jämföra.
4. **Låt tvillingen säga något nytt:**
   ```bash
   ./speak.sh hej_gumman.wav robin
   ```

## Vad händer i varje steg
| Steg | Vad | Verktyg |
|---|---|---|
| Utsnitt | Fast kvadrat runt huvud + axlar, 512×512, 25 fps | `prepare_video.py` (MediaPipe) |
| Förbearbetning | Bilder, ansiktsdelning (hud/hår/hals), bakgrund, kropp, landmärken | TalkingGaussian `process.py` (steg 1, 3–7) |
| Huvudspårning | Huvudläge per bild + brännvidd (MediaPipe + bundle adjustment) | `mp_tracking.py` (ersätter steg 8–9) |
| Ljud | HuBERT-features per bildruta | `hubert.py` |
| Uttryck och tänder | Blink, ögonbryn, kinder (AU) + tandmasker | `mp_features.py` (MediaPipe) |
| Träning | Mungren, ansiktsgren, sammanfogning | `train_mouth/face/fuse.py` |
| Rendering | Ljud → video | `synthesize_fuse.py` |

## I appen, i realtid (sedan 2026-11-30)
`gs_server.py` är en ansiktsserver med samma gränssnitt som MuseTalk-servern (`twin/demo/face_server.py`: `/info`,
`/idle.mp4`, `/stream`), så appen byter bara adress:
```powershell
.\twin\gaussian\start_3d.ps1                       # 3D-ansiktet i WSL, port 8793 (ca 2 min att starta)
$env:TWIN_FACE_URL='http://127.0.0.1:8793'; brain\.venv\Scripts\python.exe twin\app\server.py
```
- Tomgång: ett lugnt avsnitt av inspelningen (huvud, kropp, blinkningar) fram och tillbaka, 630 bilder, renderat med
  tyst mun. Talet fortsätter i samma sekvens, så huvudet hoppar inte.
- Munnen: HuBERT på ljudbitarna (1 s bakåtkontext), 8 bildrutors fönster som i träningen.
- Uppmätt: 1 s tal renderas på 0,15 s (MuseTalk: 0,44–0,65 s). Hela kedjan: inga hack på 54 s tal, första ljud+bild
  1,1–1,8 s. Bilderna är 512×512 (webbläsaren skalar upp).
- **Gester** (titta höger/vänster/upp/ner, luta, nicka, skaka): huvudet vrids genom att kameran flyttas runt det
  (rotation kring en punkt vid halsen), med mjuka kurvor per gest. Vinklarna är små (6–10°): större vridningar visade
  sidor av huvudet som inspelningen inte har. Hålet i kroppsbilden där ansiktet satt fylls med OpenCV-inpaint i
  stället för TalkingGaussians uppdragna halspixlar (de syntes som ränder under hakan). De ifyllda bakgrunderna
  sparas (`data/robin/gs_bakgrund_*.npy`), första starten tar ca 5 min, sedan ca 2 min.

## Vad som kommer sedan
- **Större vridningar:** spela in en video där huvudet också vrids åt sidorna, så att modellen lär sig sidorna.
- **Jämförelse:** samma video kan laddas upp till en hostad videoreplika (Anam/Tavus) som riktmärke.
