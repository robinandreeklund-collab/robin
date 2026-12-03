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

## Robins egen röst (sedan 2026-11-30)
`twin/voice/voice_server.py` (port 8792, egen miljö `twin/voice/.venv`) klonar Robins röst med **Chatterbox Multilingual**
(Resemble AI, svenska) från ett 18 s referensklipp ur hans Pocket-inspelning. Ljudet hämtades via Pocket-webbappens
"Download Audio" (kopplingen ger bara text) och ligger i `twin/voice/ljud/` (gitignorerat). Webbservern använder
röstservern om den kör, annars Piper.

- Mätt: KB-Whisper transkriberade klonen ord för ord rätt. Röstlikhet (Chatterbox VoiceEncoder, cosinus mot en annan
  del av Robins inspelning): klon 0,83–0,92, Piper 0,80, Robin själv 0,96.
- PyTorch: `pip install chatterbox-tts` drar in torch 2.6 för CPU. Installera om torch/torchaudio från cu128-indexet
  efteråt (2.11 fungerar), annars kör den inte på 5090:an.

## Prestanda: en sak i taget på grafikkortet
Qwen (LM Studio), rösten, ansiktet och Whisper är fyra processer på samma 32 GB-kort. Uppmätt:
- När kortet var nästan fullt flyttade Windows ut delar av Qwen till vanligt RAM, och allt blev flera gånger
  långsammare. Därför: Whisper i int8, ansiktet med batch 8, `torch.cuda.empty_cache()` efter varje jobb, Qwen med
  8k kontext och 1 parallell plats, och Qwen laddas sist (efter att de andra servrarna startat). Totalt ca 29 GB.
- När processerna räknade samtidigt (pipeline) blev det 11 s till första klippet. Strikt i tur och ordning (hjärnan
  skriver klart svaret, sedan röst -> video för en bit i taget) gav 3,4–3,6 s.
- Första biten får vara kort (minst 7 tecken), långa meningar delas vid kommatecken, och korta bitar slås ihop,
  eftersom Chatterbox hakar upp sig på väldigt korta texter som bara "Ellie!".

### Starta allt
```powershell
twin\demo\.venv\Scripts\python.exe twin\demo\face_server.py      # ansikte, port 8791
twin\voice\.venv\Scripts\python.exe twin\voice\voice_server.py   # röst, port 8792
brain\.venv\Scripts\python.exe twin\app\server.py                # webb + Whisper + hjärna, port 8790
# sist: ladda om Qwen så att den får plats helt i grafikminnet
lms unload robin-hjarna; lms load qwen/qwen3.8-27b --gpu max --context-length 8192 --parallel 1 --identifier robin-hjarna -y
```

## Igenkänning och laptop (2026-11-30)
- **Ansikten:** familjen i `twin/private/personer/<namn>/` (lägg till med `twin/voice/lagg_in_personer.py BILD namn ...`,
  namn från vänster till höger). FaceNet i röstservern. Test: Robin 0,99, Tula 0,995, en annan person −0,06.
- **Röst:** bara Robin, med Chatterbox röstavtryck (Robin 0,94–0,96, en annan man 0,80; gräns 0,82).
- Kameran avgör vem tvillingen pratar med (barnen får barnreglerna). Är det Robin sparas varje yttrande som
  48 kHz wav + text i `twin/voice/samtal/` för röstträning, och rösten läggs till som prov. Barnens röster sparas aldrig.
- **Laptop:** `python twin/laptop/tvilling.py` på laptopen (bara Python, inga paket). Kräver att servern körs med
  `TWIN_HOST=0.0.0.0` och att port 8790 är öppen för lokala nätet i Windows brandvägg på 5090-datorn.

## Qwen 9B i stället för 27B
9B (6 GB) frigör 11 GB grafikminne, så röst och video kan räknas parallellt. Den kräver `reasoning_effort=low`
(med `none` anropar den inga verktyg). Svenskan är något sämre än med 27B. Mätt: första klippet 3,3–5 s,
cirka 8 s när ett verktyg används.

## Realtid: strömmande röst utan hack (2026-11-30)
`/api/rt`: hjärnan strömmar, varje fras går till röstserverns `/say_stream` (PCM i bitar), varje ljudbit till
ansiktsserverns `/stream`, och ljud + bilder går som ndjson till webbläsaren (`live.html` spelar upp mot ljudklockan
efter 0,5 s buffert).

- **Hacken** kom av att Chatterbox T3 (talpolletterna) bara gick i 51 polletter/s (realtid = 25) och tappade
  under realtid när ansiktet räknade samtidigt. `twin/voice/fast_t3.py` kör ett helt T3-steg som en inspelad
  CUDA-graf med statisk KV-cache: samma logits (skillnad 2e-5), **138 polletter/s**. T3 och avkodningen turas om
  (körda samtidigt trängdes de: första biten 0,82 s mot 0,35 s).
- Uppmätt med `twin/app/test_rt.py` (simulerar webbläsarens uppspelning): tre svar på 28–37 s tal, **0 hack**.
  Första ljud+bild 2,3–2,7 s, uppspelningen startar 2,8–3,2 s. Med 0,3 s buffert blev det små uppehåll (0,1 s).
- Röstklonen använder `twin/voice/ljud/referens_laptop.wav` (Robin via laptopen, 48 kHz), som lät mer som Robin
  än Pocket-klippet (16 kHz). `TWIN_VOICE_REF` skriver över.

## Snabbare start (2026-11-30)
Från fråga till första ljud+bild: **1,0–1,1 s** (förut 2,3–3,2 s), 1,8 s när ett verktyg används.
- **Thinking bara när något ska göras.** Qwen 9B tänkte 0,4–2 s före första ordet med `reasoning_effort=low`.
  Med `none` kommer första ordet efter 0,1 s, men verktygen träffade bara 9/16 (mot 14/16). `wants_action()` i
  `brain/robin_brain/twin.py` väljer `low` när repliken låter som inköp, påminnelse, minne, rörelse, röstprov eller
  intervju (och när tvillingen tar initiativet), annars `none`. Ställs med `ROBIN_REASONING` / `ROBIN_REASONING_TALK`.
- **Cachebar prompt.** Tid, minnen och intervjuläget låg i systemprompten, så LM Studio fick räkna om hela
  prompten (3 700 polletter) varje gång. Nu står de i `<bakgrund>` först i det nya användarmeddelandet (Qwens mall
  tillåter bara ett systemmeddelande, först): första ordet 0,12–0,14 s i stället för 0,4–0,5 s.
- **Första röstbiten 20 polletter** (0,64 s ljud): räcker för webbläsarens buffert på 0,5 s, så uppspelningen
  startar på första biten. 14 gav 0,40 s och väntan på bit två; 17 gav små uppehåll.
- Mikrofonen skickar efter 0,7 s tystnad (förut 0,9 s).
- `test_rt.py` skickar `"test": true`: samma historik, men inget sparas (testfrågor i historiken fick modellen att
  upprepa gamla svar).

## Lyssna som Crewlos diktering (2026-11-30)
Förut avgjorde webbläsaren att man var klar efter 0,7–0,9 s låg ljudnivå, så en paus mitt i en mening delade den
("Men i grund och botten är ju..." blev en egen replik). Nu, efter `crewlo-l8/platform/src/platform/speech/`:
- Webbläsaren märker bara att någon *börjar* prata och strömmar sedan ljudet (PCM16 48 kHz, bitar om 0,2 s) till
  `/api/listen`. Texten växer fram i rutan medan man pratar.
- `twin/app/lyssna.py`: **Silero VAD** (från faster-whisper) mäter tystnaden efter talet, KB-Whisper tolkar löpande
  (var 0,9 s nytt tal och när en paus börjar), och slutet avgörs av både tystnad och text: 0,6 s räcker för en färdig
  mening, 1,6 s om den slutar mitt i ("...", "och", "att", "är ju", kommatecken). Frågetecken = färdig.
- Crewlos lista över whisper-fraser i tystnad ("Tack för att ni tittade" ...) och `refine()` (port av `refine.ts`:
  fyllnadsljud bort, dubbla ord, självrättningar som "40, nej förlåt, 50").
- Uppmätt (`test_lyssna.py`, Robins sparade yttranden strömmade i realtid): klar median 0,3 s efter talet, rätt
  text (nu även "Crewlo"); en halv mening + 1,2 s paus + fortsättning blir ett yttrande, en färdig fråga + samma paus
  delas. I webbläsaren (testkrok `__mic.feed`) skickades repliken 0,48 s efter talets slut.
- Röstigenkänning och sparande för röstträning görs som förut när yttrandet är klart. `&test=1` sparar inget.

## Nytt gränssnitt (2026-11-30)
Upplagt som ett videosamtal (`twin/app/app.html`), i stället för små piller i hörnen:
- **Uppe till vänster:** namn, tillstånd (prick: grön lyssnar, röd hör dig, gul tänker, blå pratar) och att det är en
  AI-version som körs hemma.
- **Uppe till höger:** intervjuläget (ring som visar hur långt det kommit; klick öppnar en panel med röstprov per läge
  och ämnen, och en knapp för att slå av/på), din egen bild med namnet tvillingen känner igen, och "dölj allt" (H).
- **Nere:** dina ord växer fram medan du pratar ("Du"), hans undertext fras för fras, och en stor mikrofonknapp vars
  ring följer ljudnivån. Tangentbordsknappen (eller /) öppnar skrivfältet; går mikrofonen inte att öppna visas ett
  meddelande och skrivfältet öppnas.
- Startskärm med "Starta samtal" (barnen ser "Hej Ellie! Prata med AI-pappa"). Fungerar i mobil-/plattstorlek.

## Träningsrummet och skills (2026-11-30)
http://127.0.0.1:8790/traning (stjärnan uppe till höger i samtalet). Bakgrund och plan: `research/traning-av-tvillingen.md`,
design: Claude Design "Tvillingens träningsrum".

- **Träna:** 16 teman (livsberättelse, barnen var för sig, föräldraskap, tröst, humor, åsikter ...) med sex övningar:
  Intervju, Rätta mig, Mest du?, Snabbkoll, Med känsla (röstprov per humör) och Berätta fritt. Svar går med rösten
  eller text. Rättelser blir minnen som väger tyngst; val och rättelser blir träningspar (SFT/DPO, export i
  Likhetsprovet till `brain/data/traning/`).
- **Minnet efter DeerMem** (`brain/robin_brain/memory.py`): kategori, säkerhet, källa och tema per minne;
  förstärkning i stället för dubbletter; rättelser ersätter det de rättar; hybridsökning FTS5 + bge-m3.
  **Minneskomprimering** (`komprimering.py`): när det varit tyst en minut efter ett samtal blir det minnen.
  **Profilen** "vem jag är" (`profil.py`) skrivs om en gång per dygn och står i systemprompten.
- **Skills** (`brain/robin_brain/skills.py`, startversioner i `brain/skills/`, tränade i `brain/data/skills/`):
  SKILL.md med beskrivning, utlösande ord, humör och vem den gäller. Inför varje replik väljs högst en (på ord,
  eller på betydelse med tydlig marginal). Den står i `<bakgrund>`, appen visar den som ett kort, och **humöret
  styr rösten**: röstservern har en inställning per humör och använder Robins egen inspelning i det humöret
  (`twin/voice/ljud/humor/<humör>.wav`, byggs av övningen Med känsla när det finns minst 6 s).
- **Ordboken** (`ordbok.py`): ord och uttryck Robin säger oftare än svenska i allmänhet (wordfreq), från hans
  repliker, träningssvar, inspelningar och Pocket-utskrifter (`brain/data/korpus/`). Bekräftade står i prompten,
  strukna som "säg aldrig". Dessutom 3 riktiga yttranden av Robin som liknar läget i varje prompt (stil-RAG).
- **Likhetsprovet** (`likhet.py`): fakta och åsikter med frågor ur minnet och en domare, stil och beteende ur
  Rätta mig, språk ur ordboken, röst ur röstservern. Historik över tid.
- Test utan att röra riktiga data: starta servern med `TWIN_PORT`, `ROBIN_DATA`, `TWIN_SAMTAL` och `TWIN_HUMOR_DIR`
  mot en kopia. Uppmätt på en kopia: alla övningar, minne, ordbok, skills, profil, export och likhetsprov
  fungerade; i realtid valdes Trösta när Tula sa att hon slagit sig, och rösten pratade lugnt.

## 3D-ansiktet i stället för MuseTalk (2026-11-30)
Robins egen 3D-modell (TalkingGaussian, `twin/gaussian/`) kör som ansiktsserver i WSL. Starta `twin\gaussian\start_3d.ps1`
och webbservern med `TWIN_FACE_URL=http://127.0.0.1:8793`. Snabbare än MuseTalk (0,15 s per sekund tal), skarpare
ansikte, inga hack i testet. Gesterna (verktyget rorelse) vrider 3D-huvudet. MuseTalk-servern finns kvar som reserv.

### Starta webbservern mot Avatar Forcing (nuvarande uppsättning, 2026-12-03)
Utan `TWIN_FACE_URL` och `TWIN_TTS_URL` faller servern tillbaka på gamla MuseTalk (8791) och Piper-rösten.
```powershell
cd twin\app; $env:TWIN_HOST='0.0.0.0'; $env:TWIN_FACE_URL='http://127.0.0.1:8794'; $env:TWIN_TTS_URL='http://127.0.0.1:8797'; ..\..\brain\.venv\Scripts\python.exe -u server.py
```
