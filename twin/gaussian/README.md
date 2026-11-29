# Tvillingen, steg 2: fotorealistiskt 3D-huvud (Gaussian Splatting)

Här tränas ett 3D-huvud av dig på **din egen video**. Efter träningen kan huvudet säga vad som helst: ljud in, video ut med rätt munrörelser, blinkningar och huvudrörelser, lärda från hur *du* rör dig. Det ger samma utseende som i videon i stället för ett böjt foto.

Grund: [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian) (ECCV 2024, forskningskod). Det här paketet anpassar den till ett **RTX 5090**:
- PyTorch med CUDA 12.8 och kompilering för `sm_120` (Blackwell), plus små kompileringsfixar.
- **HuBERT** som ljudmodell i stället för DeepSpeech, som bara är tränad på engelska. HuBERT fungerar bättre för svenska.
- **MediaPipe** ersätter OpenFace (blink/uttryck) och EasyPortrait/mmcv (tandmasker). Det är två av de svåraste beroendena att installera, och de fungerar inte med nya PyTorch.

> Forskningskod: räkna med att något kan behöva justeras första gången. Förbearbetningsskripten (`prepare_video.py`, `mp_features.py`) är testade. Hela träningskedjan på ett 5090 är inte testad än.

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
   Ladda sedan ner *Basel Face Model 2009*. Den kräver gratis registrering, och instruktioner skrivs ut i slutet av installationen.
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
| Förbearbetning | Bilder, ansiktsdelning (hud/hår/hals), bakgrund, kropp, 3D-ansiktsspårning | TalkingGaussian `process.py` |
| Ljud | HuBERT-features per bildruta | `hubert.py` |
| Uttryck och tänder | Blink, ögonbryn, kinder (AU) + tandmasker | `mp_features.py` (MediaPipe) |
| Träning | Mungren, ansiktsgren, sammanfogning | `train_mouth/face/fuse.py` |
| Rendering | Ljud → video | `synthesize_fuse.py` |

## Vad som kommer sedan
- **Realtid:** rendering i Gaussian Splatting går i över 100 fps på ett 5090. Det som återstår är att strömma ljud in och bilder ut i stället för att rendera hela filer. Det kopplas sedan till appen via WebRTC (LiveKit/Pipecat).
- **Jämförelse:** samma video kan laddas upp till en hostad videoreplika (Anam/Tavus) som riktmärke.
