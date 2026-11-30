# Tvillingen i webbläsaren

Ansiktet (`twin/index.html`), hjärnan (`brain/`), röst och tal till text, ihopkopplade och helt lokala.

```powershell
brain\.venv\Scripts\python.exe twin\app\server.py
```

| Adress | Vad |
|---|---|
| http://127.0.0.1:8790 | Tvillingen med Robins ansikte (kräver `twin/private/model.json` + `photo.jpg`) |
| http://127.0.0.1:8790/?vem=elsa | Samma, men som ett av barnen (barnregler, barnets minne) |
| http://127.0.0.1:8790/_ui | Samtalslagret utan ansikte, för test |

Port 8790, eftersom 8765 används av ett annat program på datorn. Ändra med `TWIN_PORT`.

## Använda
- **Håll in 🎤 eller mellanslag** och prata, släpp för att skicka. Eller skriv i rutan och tryck Enter.
- Börjar du prata medan tvillingen pratar, avbryts den.
- Verktyg som används (inköpslista, påminnelser, minne) syns som kort uppe till vänster.

## Kedjan (uppmätt 2026-11-30, RTX 5090)
| Steg | Vad | Tid |
|---|---|---|
| Tal till text | **KB-Whisper large** (KBLab, svensk) via faster-whisper, float16 på GPU | ca 0,5–0,7 s |
| Hjärna | Qwen 27B i LM Studio, se `brain/` | ca 0,4 s till första meningen |
| Text till tal | **Piper** `sv_SE-nst-medium` (lokal neural röst, CPU) | under 0,1 s per mening |
| Ansikte | 2D-tvillingen, munnen följer ljudet | realtid |

Svaret strömmas: varje mening blir ljud så fort den är klar. Från att du släpper knappen tills tvillingen
börjar prata tar det ungefär 1,5 s.

**Varför Piper och inte Windows-rösten Bengt:** Bengt är så robotlik att Whisper inte förstod honom
("Hedgepappa, Gondu, Pamina ..."). Pipers två svenska röster transkriberades ord för ord rätt. Piper är ett
mellansteg tills Robins egen röst finns (research §4: F5-TTS/XTTS/Chatterbox finjusterad på Robin, eller ElevenLabs).

## Fällor som är lösta
- faster-whisper 1.2 + PyAV 19: `metadata_errors` finns inte längre. Ljudet avkodas därför med ffmpeg.
- CTranslate2 på Windows hittar inte cuBLAS/cuDNN från pip-paketen förrän deras `bin`-mappar läggs till (görs i `server.py`).
- SQLite från flera trådar: anslutningen öppnas med `check_same_thread=False` och anropen låses per person.
- Historiken sparade bara text, så modellen började säga "det är tillagt" utan att anropa verktyget.
  Nu sparas hela förloppet (verktygsanrop och resultat) i `samtal.meddelanden`.

## Riktig video (sedan 2026-11-30)
Kör ansiktsservern också, så visar http://127.0.0.1:8790 riktig video av Robin i stället för 2D-ansiktet (`/2d`):
```powershell
twin\demo\.venv\Scripts\python.exe twin\demo\face_server.py   # port 8791, ca 1 min att starta
```
- Tomgång: `idle_motion.py` (LivePortrait) gör 20 s lugna huvudrörelser och blinkningar från selfien, spelad fram och tillbaka.
- Tal: varje mening blir ett MuseTalk-klipp (h264 + ljud) som börjar på samma bildruta som tomgångsloopen, så att huvudet inte hoppar.
- Uppmätt: ca 35 bilder/s (snabbare än realtid), t.ex. 7,8 s video på 5,5 s. Första klippet efter start tar längre tid
  medan cuDNN provar ut kärnor, därför värms servern upp vid start. Allt GPU-arbete körs i en tråd (se `face_server.py`).

## Styrning: gester (sedan 2026-11-30)
Tvillingen kan titta höger/vänster/upp/ner, luta huvudet, nicka och skaka på huvudet. Hjärnan har verktyget
`rorelse`, så "kan du titta till höger?" ger både ett svar och rörelsen. Höger/vänster är Robins egen.

- `twin/demo/motion_bank.py` renderar en **rörelsebank** från selfien med LivePortrait (ca 45 s): tomgång byggd av
  korta mjuka rörelser (0,9–1,7 s) som alla börjar och slutar i fotots pose, följd av gesterna (som också börjar och
  slutar där). Tecknet på yaw är kalibrerat med `--kalibrera`.
- `face_server.py` håller en **tidslinje**: tomgången loopar, och en begärd gest hakas in vid nästa neutrala punkt
  (inom ca 1 s). Läget (`X-State`) följer med från klipp till klipp. Hinner inte gesten bli klar medan tvillingen
  pratar, kommer ett stumt klipp efter.
- Gör om banken (t.ex. nytt foto eller fler gester): kör `motion_bank.py`, radera
  `twin/demo/MuseTalk/results/v15/avatars/robin_bank` och starta om ansiktsservern (förbereder igen, ca 3 min).

Nästa steg mot helt fri styrning: rendera LivePortrait-poser live per bildruta i stället för en förrenderad bank.

## Persona
`brain/data/persona.md` (gitignorerad) är version 1, byggd från Robins två självpresentationer i Pocket
2026-11-30. Finns den används den i stället för mallen `brain/persona.md`.
