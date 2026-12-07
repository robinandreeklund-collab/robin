# Utvecklingsplan: idéerna från andra repos (2026-12-07)

Källa: utvecklingslistan i den delade anteckningsmappen (AvatarVoice, Linly-Talker-Stream, LiveTalking, OpenTalking,
CyberVerse). Vi tar idéer, inte kod. Robins krav: **baslinje först, sedan efter; allt optimeras för perfektion och
latens.** Rösten (VoxCPM2 + LoRA, nu "allt") och hjärnan på Q8 behålls.

## Arbetssätt för varje del
1. **Baslinje** med `twin/eval/baslinje.py` (samma mätning varje gång) och en kort video.
2. **Ändra** en sak, bakom en miljövariabel. Den gamla vägen ska kunna slås på igen.
3. **Mät efter**, med samma kommando och ett nytt namn, och jämför sedan:
   `baslinje.py jamfor fore_<datum> efter_<del>`.
4. **Optimera** tills målet nås eller inget mer går att vinna. Varje försök får en rad i delens logg nedan.
5. **Före/efter-video** till Robin: tvillingen och riktiga Robin sida vid sida, före och efter.
6. **Behåll eller kasta.** En del som försämrar något annat mått mer än brusnivån kastas.

### Mätverktyget
Alla resultat hamnar i `twin/private/baslinje/<namn>/resultat.json` (gitignorerat).
- `ansikte`: riktiga Robins ljud ur tre LLF-tagningar (minne, mbp_ord, fritt_en) går genom den levande
  ansiktsservern som i appen. Tvillingens ansikte jämförs med Robins riktiga video av samma ljud.
  - **Mått på munnen:**
    - `mun_tal_medel` (munöppning under tal)
    - `mun_ljud_r`
    - **`mun_mot_riktig_r`**: tvillingens mun bild för bild mot riktiga munnen. Det här är huvudmåttet.
    - läppslut på m/b/p
    - förskjutning
  - **Mått på rörelse:** nick, vridning och blinkningar.
  - **Ansiktets latens:** `ljud_fore_forsta_bild_s` (hur mycket ljud som går in innan första talbilden) och blocktid.
- `rt`: 7 fasta frågor × 2 varv mot `/api/rt`. De är korta reaktioner, vanliga frågor, en lång fråga, en
  minnesfråga och en engelsk.
  - **Klient:** första hörbara ljud, frysningar och luckor över 0,45 s.
  - **Server:** första token och röstens första ljud.
- `logg`: riktiga samtal senaste 7 dagarna. Mäter tystnad → första ljud, tur-slut och första token.

Brus: LLM-svaren varierar mellan körningar, så rt-måtten jämförs som median över 14 svar. Ansiktsmåtten använder
samma ljud varje gång och har lågt brus, men modellen samplar. Kör två gånger om en skillnad är under 0,02 i r.

## Baslinje (fore_20261207)
Fylls i från `resultat.json`. Se avsnittet "Baslinjens siffror" längst ned.

---

## Del 1. Tidslinje per tur (mätningen i hela kedjan)
- **Mål:** varje tur ska ha en rad med llm_first_token, tts_first_pcm, first_face_block, first_frame_sent,
  first_audio_played (webbläsaren) och tal-slut → första ljud.
- **Idag:** servern har det mesta i `rt_logg.jsonl` (marks). Webbläsarens del ligger i `diag.jsonl`. Det som
  saknas är *uppspelad* tid och att allt finns i samma rad.
- **Åtgärd:**
  - live.html/app.html skickar `forsta_uppspelad` med WebAudio-tiden tillbaka via `/api/diag` med svarets id.
  - `analys_lagg.py` parar ihop raderna.
- **Klart när:** `baslinje.py logg` visar tystnad → *hört* ljud, inte bara skickat, i riktiga samtal.

## Del 2. Ansiktet börjar inte från tomt (förfylld wav2vec-buffert)
Idén kommer från LiveTalking och Linly.
- **Problem:** första talblocket väntar tills ~0,7–0,8 s talljud har kommit in (`vanta_tal`, `ljud_fore_forsta_bild_s`).
  Korta reaktioner får en lucka på 0,5–0,9 s.
- **Åtgärd i `af_motor.py`** (huvudsessionen äger filen, så det görs i samråd):
  - wav2vec-fönstret har alltid 38 bilders vänsterkontext av det ljud som just spelats, alltså lyssnande eller tystnad.
  - Första talblocket ritas när 10 + 5 (lookahead) bilder tal finns, i stället för 0,68 s.
  - Om frasen slutar innan lookahead fylls, nollutfylls högerkanten.
- **Optimera:**
  - lookahead 5 → 3 → 2 bilder; mät `mun_mot_riktig_r` och läppslut för varje.
  - Pröva även ett första block om 5 bilder.
- **Mått:** `ljud_fore_forsta_bild_s` (mål ≤ 0,25 s), rt `kort.forsta_hörbara_s`, luckor efter korta reaktioner (mål 0),
  `mun_mot_riktig_r` får inte sjunka.

### Logg del 2 (2026-12-07)
`AF_FORSTA_LA`: första talblocket kräver bara 3 bilders framförhållning, och resten fylls med tystnad. Bara
första blocket påverkas. Mätt med `diag_mun.py` och bitar om 0,08 s:

| krav | ljud före första talbild | synk första 2 s (minne / en) | läppslut mbp |
|---|---|---|---|
| idag (9) | 0,72 s | 0,59 / 0,70 | 0,86 |
| **3 (vald)** | **0,48 s** | 0,61 / 0,71 | 0,86 |
| 2 | 0,40 s | 0,52 / 0,73 | 0,57 |
| 0 | 0,32 s | 0,43 / – | – |

Kvar i appen (huvudsessionen): reaktionernas utfyllnad `KVITTO_LA` 0,28 s bygger på det gamla kravet. Nu räcker
det med 0,44 s ljud för första blocket och 0,4·N + 0,12 s för N block (fönstret når k+BLOCK+LA_F−AV_SKIFT). Det
gör pausen efter korta reaktioner kortare.

## Del 3. Munrörelsen i strömningen (wav2vec per fras)
Idén kommer från AvatarVoice.
- **Problem:** tvillingens mun öppnar sig ~40 % mindre än Robins under tal (baslinjen), och rytmen är ojämnare än
  vid en hel körning.
- **Hypotes:** glidande wav2vec ger andra features än batch över hela frasen. AvatarVoice mätte cos 0,84/0,92.
- **Steg:**
  1. *Offline-diagnos.* Samma ljud på tre sätt: (a) dagens glidande fönster, (b) features på hela klippet,
     (c) per fras med 38 bilders vänsterkontext. Mät cos mot (b) per bild, och `mun_tal_medel` och
     `mun_mot_riktig_r` för varje sätt.
  2. Om (b)/(c) vinner: appen skickar hela frasens PCM så fort rösten är klar med den (VoxCPM har RTF ~0,2). Ansiktet
     räknar features per fras, med ett CUDA-graf-anrop per fras, och läser dem per block.
  3. Om ingen skillnad: felet sitter i blockgenereringen, inte i wav2vec. Gå då vidare till amplitudförstärkning av
     munnens latenta del eller CFG-skalan (`a_cfg`) och mät igen.
- **Optimera:** `NORM_S`, `a_cfg` 2,0 → 2,5 → 3,0 och fönsterlängd, med en mätning per värde.
- **Mått:**
  - `mun_tal_medel` mot riktig (mål ≥ 0,9×)
  - `mun_mot_riktig_r` (mål ≥ 0,88; baslinjen ~0,83)
  - läppslut m/b/p (mål ≥ riktig)
  - `mun_ljud_lag` 0 ± 1 bild

### Logg del 3 (2026-12-07)
Diagnos på klippet "minne", med samma ljud som riktiga Robin:
- **`diag_w2v.py`:** det glidande fönstret ger cos 0,90 mot hela klippets villkor. Villkoret är lika starkt
  (norm 1,01) och rör sig lika mycket (1,00). Längre kontext (100 bilder) ger cos 0,93. **wav2vec förklarar inte
  den halverade munnen.**
- **`diag_mun.py`** körs i en egen process med samma bild (v5) och a_cfg 2,5 som live. A återskapar baslinjen.

| variant | mun under tal (riktig 0,177) | mot riktig r | mun–ljud r |
|---|---|---|---|
| A som live | 0,094 | 0,50 | 0,40 |
| B wav2vec över hela klippet (v4-provet) | som A | som A | sämre |
| C a_cfg 3 / I 4 / J 5 | 0,099 / 0,111 / 0,119 | 0,49 / 0,46 / 0,46 | ~0,39 |
| G efterbehandling av | 0,124 | **0,23** | 0,31 |
| K 20 brussteg | som A | som A | – |
| M/N/Q **munförstärkning** 1,5/1,8/2,2 | 0,116 / 0,130 / 0,150 | 0,50 | 0,39 |
| **R munförstärkning 2,6** | **0,167 (95 %)** | **0,50** | 0,39 |
| S munförstärkning 3,0 | 0,184 (104 %) | 0,50 | 0,39 |

Slutsats: modellen ritar själv en mun som är ungefär hälften så stor. Varken villkoret, CFG-styrningen eller
stegen löser det utan att följsamheten försämras. **Munförstärkningen (`AF_MUN_FORST`)** skalar modellens egen
käk- och läppöppning, men bara där det låter. Därför öppnar munnen sig som Robins, med samma takt och följsamhet.
Bilderna är rena vid 2,6. Vid 3,0 ser topparna lite överdrivna ut.

## Del 4. Vila utan spökmun (rosa brus)
Idén kommer från AvatarVoice.
- **Åtgärd:** klientens närvaro skickar −50 dBFS rosa brus i stället för nollor, eller också byts nollorna mot rosa
  brus på serversidan i `/lyssna` (bättre: ingen klientändring).
- **Mått:** ett nytt läge i baslinje.py, `vila`: 20 s tyst lyssnande, mät jawOpen-sd och medel (mål: som Robins
  `neutral_start`-tagning) och läppslut.

### Logg del 4 (2026-12-07): förkastad, av som standard
- Byggt på serversidan: `AF_VILA_BRUS` (dBFS, 0 = av). 5 s rosa brus kodas en gång i `Motor.__init__` och ersätter
  `tyst12` i `villkor` när det inte finns något avatarljud. Mätt med `diag_mun.py vila`: 20 s lyssnande i tystnad, v5,
  a_cfg 2,5, fast frö. Referensen är `riktig_vila.mp4` (lyssna_nicka_1_01, 2–22 s).

  | | mun medel | mun sd | mun p95 | munfart | nick sd |
  |---|---|---|---|---|---|
  | W, nollor (nu) | 0,0062 | 0,0061 | 0,0173 | 0,0016 | 0,21 |
  | X, −50 dBFS | 0,0066 | 0,0053 | 0,0175 | 0,0013 | 0,24 |
  | Y, −40 dBFS | 0,0072 | 0,0064 | 0,0147 | 0,0015 | 0,31 |
  | riktiga Robin | 0,031 | 0,045 | 0,13 | 0,006 | – |
- **Slutsats:** spökmunnen som AvatarVoice hade finns inte här, eftersom `_tyst`-munstängningen redan håller munnen
  stilla med nollor. Bruset ändrar ingenting som syns i mätfelet (en körning per variant), så det är av som standard.
  Koden ligger kvar bakom variabeln.
- **Det verkliga gapet är det motsatta:** riktiga Robin rör munnen fem gånger mer när han lyssnar (småleenden,
  läpprörelser), medan tvillingen står nästan helt still. Det är ett eget arbete om lyssnaruttryck (stil eller STYR
  under lyssning), inte ett brusproblem. Video: `twin/private/demo/del4_vila_fore_efter.mp4`.

## Del 5. Automatiskt avbrott i appen (full duplex)
Idéerna kommer från OpenTalking och AvatarVoice.
- **Idag:** appen är halvduplex. Mikrofonen är döv när tvillingen talar och avbrott sker bara med mellanslag.
  Servern räknar vidare och fetch avbryts inte.
- **Steg:**
  1. Ett generationsnummer per svar genom hela kedjan. Avbrottet stoppar LLM-strömmen, röstens anslutning, ansiktets kö
     och klientens WebAudio-källor och kö, och gör abort på fetch.
     - Servern kapar vid *uppspelningspunkten* och sparar bara det som sades. `/api/avbruten` finns redan för Meet.
     - Sista bilden behålls så att ansiktet inte hoppar.
  2. Mikrofonen lyssnar medan tvillingen talar, med skärpt tröskel: 1,25× och 8 rutor i rad. Servern bekräftar med
     Silero och filtrerar backchannel som "mm", "ja", "precis", vilket Meet-roboten redan gör.
- **Mått:** nytt läge `avbrott` i baslinje.py. Spela upp en inspelad mening från Robin i mikrofonvägen mitt i ett
  svar och mät:
  - tid från talstart till att ljudet tystnar (mål ≤ 150 ms efter att avbrottet avgjorts)
  - tid tills ansiktet lyssnar (mål ≤ 400 ms)
  - att inget gammalt tal kommer tillbaka (0)
  - falsklarm på "mm" (0)

## Del 6. Eko (tvillingen avbryter inte sig själv)
- **Åtgärd:**
  - (a) Spela tvillingens ljud via `MediaStreamDestination` → `<audio>`, så att webbläsarens ekosläckning får
    referens.
  - (b) Tal-start och tal-slut från *uppspelningstiden* gör avbrottströskeln strängare just då.
  - (c) Ekofilter på text: avbrottet liknar inte tvillingens egna ord, vilket Meet har.
- **Mått:** 20 min samtal i högtalare utan hörlurar, eller `avbrott`-läget med tvillingens eget ljud i mikrofonen.
  Falska avbrott: mål 0.
- **Risk:** (a) kan ändra uppspelningens tidsbas. Mät läppsynken (`lappsynk.py`) före och efter.

## Del 8. Hälsning som läser historiken
Idén kommer från CyberVerse.
- **Åtgärd:** sessionens första replik får de senaste 6 turerna och regler: hälsa lätt, ta bara upp ofärdiga saker,
  aldrig bråk eller känsligt.
- **Mått:** 10 sessionsstarter, Robins betyg 1–5. Latensen får inte öka (prefix-cachen).

## Del 9. Långa verktyg i bakgrunden
Idén kommer från CyberVerse.
- **Åtgärd:**
  - Verktyg som tar mer än 2 s svarar `{accepted}`, och tvillingen säger en kort rad.
  - Jobbet startar när repliken är klar.
  - Resultatet kommer som en ny tur och sägs med 1–2 meningar.
  - Statusfrågor besvaras ur riktiga händelser.
- **Mått:** tid till första ljud för verktygsfrågor (mål som vanliga frågor). Rätt resultat levereras (10/10).

## Del 10. Hoppa över minnessökning på lågvärdiga turer
Idén kommer från OpenTalking.
- **Åtgärd:** "mm", "ok", "tack", "ja" och korta bekräftelser går utan hämtning och reranker.
- **Mått:** `hj_hamtning` och `first_token` för korta turer. Rätt svar på minnesfrågor ska vara oförändrat.

## Del 11–14. Vid behov
- **11. Omankring var ~45 s**, om identitetsdrift syns i samtal över 5 min. Mät ansiktslikhet mot referensen över
  tid.
- ~~12. KV-uppdatering i sista denoise-steget~~ **struken.** `graf.py` `Brus._kropp` hoppar redan över sigma=0 och kör bara KV-passet på t=0, alltså 8+1 pass, samma som AvatarVoice.
- **13. Hoppa över ansiktsmodellen på helt tysta block**, men bara om grafikminne eller latens kräver det.
- **14. Transport:** binära ramar eller WebCodecs i stället för base64-JPEG. Mått: kB per svar och avkodningstid i
  diag.

## Ansvar (överenskommet med huvudsessionen 2026-12-07)
- **LLF-sessionen (twin/llf-station):** del 1–4, en i taget. Under tiden ägs `af_motor.py`, `af_server.py` och `graf.py` här.
- **Huvudsessionen (twin/rtx5090):** del 5–6 (`app/server.py`, `app.html`/`live.html`), `twin/meet/`, och
  engelska-fyndet och kallstarten (hjärnan och `server.py`). Efter del 4 tar den reanchor (del 11) och CFG med 2 grenar
  när tvillingen talar och den andra är tyst. Den mäter med `baslinje.py`.
- En GPU-mätning i taget. Säg till innan långa mätningar.

## Ordning
1 → 2 → 3 → 4 → 5 + 6 → 10 → 8 → 9 → 11–14. (Del 7, förinspelade inledningar, är struken av Robin.)
Del 2–6 rör `af_motor.py` och `app/` i huvudcheckouten. De görs i samråd med huvudsessionen, och en del i taget, så
att varje före/efter går att tolka.

## Baslinjens siffror (fore_20261207, 2026-12-07 kväll, röst "allt", LLF-stil, LUGN_STIL 0,85)

### Ansiktet: riktiga Robins ljud, tvillingen mot riktiga Robin
| mått | minne (sv, fritt) | mbp-ord (sv) | fritt (en) | mål |
|---|---|---|---|---|
| munöppning under tal, tvilling / riktig | 0,091 / 0,177 (51 %) | 0,114 / 0,197 (58 %) | 0,089 / 0,168 (53 %) | ≥ 90 % |
| mun mot riktiga munnen, r | **0,45** | 0,83 | 0,59 | ≥ 0,85 |
| mun–ljud r, tvilling / riktig | 0,40 / 0,42 | 0,60 / 0,74 | 0,44 / 0,44 | ≈ riktig |
| läppslut m/b/p, tvilling / riktig | 0,38 / 0,75 | 0,86 / 0,71 | 0,25 / 1,00 | ≥ riktig |
| förskjutning (ljud före bild) | −60 ms | −30 ms | −50 ms | 0 ± 40 |
| nick sd, tvilling / riktig | 0,79 / 0,83 | 0,56 / 0,45 | 0,70 / 0,72 | ≈ riktig |
| vridning sd, tvilling / riktig | 1,23 / 0,97 | 1,30 / 1,85 | 1,16 / 0,63 | ≈ riktig |
| blinkningar/min, tvilling / riktig | 25 / 18 | 16 / 2 | 16 / 8 | ≈ riktig |
| ljud in före första talbild | 0,80 s | 0,80 s | 0,80 s | ≤ 0,25 s |
| blocktid (10 bilder) median | 47 ms | 49 ms | 40 ms | – |

Slutsats: munnen öppnar sig ungefär hälften så mycket som Robins under tal. I fritt tal följer den Robins
riktiga mun dåligt (r 0,45 sv, 0,59 en), men bra på tydliga m/b/p-ord (0,83). Ansiktet väntar 0,8 s ljud innan
första talbilden. Huvudrörelserna ligger nära, men vridningen är för stor på engelska och det blinkar för ofta.

### Hela kedjan (/api/rt, 14 svar, median)
| typ | första hörbara | hjärnans första token | röstens första ljud | frysningar/svar |
|---|---|---|---|---|
| kort ("Tack", "Okej") | 0,90 s | 0,37 s | 0,61 s | 0 |
| vanlig | 0,65 s | 0,36 s | 0,48 s | 0 |
| lång | 0,63 s | 0,35 s | 0,46 s | 0 |
| minne | 0,63 s | 0,31 s | 0,45 s | 0,5 |
| engelska | 1,46 s | 1,10 s | 1,26 s | 0 |
| alla | **0,68 s** | 0,36 s | 0,50 s | 0,07 |
Ett kallt första svar tog 6,5 s ("Tack, det var snällt!", första anropet efter vila). Det räknas inte i medianen,
men ska undersökas. Inga luckor över 0,45 s mitt i talet. Det kan behöva verifieras med Robins öra.

### Riktiga samtal (rt_logg, 7 dagar, 630 svar)
Tystnad efter användaren → första ljud+bild skickat: median **0,50 s**, p90 1,17 s. Tur-slut efter 0,35 s tystnad
(p90 0,64). Första token 0,43 s (p90 0,86).

Prioritet utifrån siffrorna: munnen (del 3) och ansiktets väntan (del 2) har störst gap mot målen. Engelska
(1,46 s, hjärnan 1,1 s) är ett eget latensfynd: varför är första token tre gånger långsammare på engelska?

## Riktiga nickar när tvillingen lyssnar (Robin 2026-12-07, efter del 4-videon)
"Våran modell gör ju ingen nick, utan är mer som någon tic. Kollar du på min riktiga bild är det en riktig nick."
- **Mätt:** telefonens HeadPitch i lyssna_nicka-tagningarna. Hans nickar är 2,7° i median (p90 5–6°), går snabbt ner
  (0,2–0,3 s) och långsammare upp (0,4–0,5 s), ofta 1–2 i följd med 1–4 s mellanrum. Tvillingen rör huvudet en
  fjärdedel så mycket när den lyssnar (pitch sd 0,44 mot 1,81, MediaPipe på båda), eftersom LUGN 0,35 dämpar
  modellens vinklar. nick_liten är dessutom en symmetrisk dipp på 0,6 s.
- **Åtgärd (AF_LYSSNA_NICK=1, av som standard):**
  - `nick_data.py` kodar varv 2-tagningarna (lyssna_nicka_1_02 och 2_02) med rörelsekodaren, på samma sätt som
    llf_trana.data_hel.
  - Tagningarna skärs i stycken om 2–5 s där huvudet är stilla. Bara stycken där han inte pratar och tittar in i
    kameran används (ARKit-blicken), vilket ger 8 stycken, 25 s.
  - Motorn spelar dem som repriser medan tvillingen lyssnar, med 0,2–1 s av modellens egen rörelse emellan. Mun och
    ögon kommer från honom; ögonkontakten hålls (KONTAKT); storlek och läge stabiliseras helt (LYSS_STABIL); huvudets
    vinklar dras mot vilovinkeln med LYSS_LUGN 0,4, eftersom telefonen filmade nära.
  - När tvillingen börjar prata tonas ett pågående stycke ut över 10 bilder.
- **Efter (diag_mun.py vila Q, 20 s):**

  | | pitch sd | omfång | nick sd | blink/min | mun medel |
  |---|---|---|---|---|---|
  | nu | 0,44 | 2,2° | 0,21 | 6 | 0,006 |
  | riktiga nickar | 1,47 | 9,2° | 0,88 | 34 | 0,020 |
  | riktiga Robin | 1,81 | 8,0° | 0,82 | 60 | 0,031 |
- **Video:** `twin/private/demo/nick_fore_efter.mp4`.
- **Robin: "in och ut zoomning. detta är inte bra."** Han hade rätt; jag hade bara tittat på stillbilder.
  - Mätt (MediaPipe, avståndet kind till kind): i varje paus mellan styckena var ansiktet 8,5 % större, sju gånger
    på 20 s.
  - Orsak: koderna ur tagningarna bär telefonens utsnitt. Stabiliseringen skalade dem 1,22 gånger men träffade ändå
    inte modellens storlek.
  - Åtgärd 1, LYSS_GRUND (läget "geo"): styckets grundläge flyttas till modellens tomgångsmedel, men bara längs de
    riktningar som stabiliseringen säger styr storlek och läge. Att flytta allt gav halvöppen mun och inga
    blinkningar; att flytta allt utom mun och ögon gav stirrande ögon.
  - Åtgärd 2, LYSS_SKALA 1,06: modellen ritar ändå hans koder ca 6 % mindre, så det rättas under styckena, i takt
    med intoningen.
  - Hel stabilisering (LYSS_STABIL) är av.
  - Efter: storlek sd 0,007, max +1,7 % (nu 0,004, riktiga Robin 0,011). Inga platåer, och fartändringen mellan
    bilderna är som i dag (p99 0,0063 mot 0,0058; Robin 0,0080).

  | v2 (diag_mun.py vila R) | pitch sd | omfång | nick sd | blink/min | mun medel |
  |---|---|---|---|---|---|
  | riktiga nickar v2 | 1,52 | 8,1° | 0,72 | 15 | 0,008 |
- **Video v2:** `twin/private/demo/nick_fore_efter_v2.mp4`. Robin godkände v2 ("Ja, slå på"), AF_LYSSNA_NICK är på som standard.
- **Kvar:** nick_liten och nicka (gesterna i tal) har fortfarande sinusform. De kan få hans riktiga nickform på samma
  sätt.

## Eftermätning efter_20261207 (del 2, 3 och 4 live; cf2c774, efter omstarten av dwm)
`baslinje.py jamfor fore_20261207 efter_20261207`.

**Ansiktet (riktiga Robins ljud genom den levande servern):**

| | munnen i tal före → efter (Robin) | läppslut m/b/p | mot riktiga munnen r | nick sd (Robin) |
|---|---|---|---|---|
| minne | 0,091 → 0,158 (0,177) | 0,38 → 0,50 | 0,45 → 0,45 | 0,79 → 1,07 (0,83) |
| mbp | 0,114 → 0,218 (0,197) | 0,86 → 0,86 | 0,83 → 0,84 | 0,56 → 0,85 (0,45) |
| en | 0,089 → 0,150 (0,168) | 0,25 → 0,25 | 0,59 → 0,56 | 0,70 → 1,04 (0,72) |

- Del 3 syns live: munnen är 85–110 % av Robins. Följsamheten är oförändrad och läppsluten är lika bra eller bättre.
- Bieffekt: huvudet nickar 30–90 % mer än Robin i tal, eftersom munförstärkningen drar med sig huvudet. Kan tas med
  LUGN_STIL eller ett tak för pitch i tal. Föreslås som nästa steg.
- `ljud_fore_forsta_bild_s` är fortfarande 0,8 i den här mätningen. Mätningen skickar ljudet i bitar om 0,4 s, och
  en bit räcker inte till 0,44 s. Måttet säger alltså inget om del 2.

**Hela kedjan (/api/rt, 14 svar, median):**

| | före | efter |
|---|---|---|
| första hörbara | 0,68 | 0,80 |
| hjärnans första token | 0,356 | 0,364 |
| röstens första ljud | 0,495 | 0,581 |
| röst → hörbart | 0,185 | 0,22 |
| engelska, första hörbara | 1,46 | 0,85 |
| frysningar per svar | 0,07 | 0 |
| luckor | 0 | 2 av 14 (0,58 s) |

- Engelskan är löst (huvudsessionens fix): första token 1,1 → 0,42 s.
- Rösten är 0,09 s långsammare än vid baslinjen. Det ligger utanför ansiktet: kortet var nyss omstartat efter
  dwm, och hjärnans väckning är ny.
- **Gapet röst → hörbart är röstens tempo, inte ansiktet.**
  - VoxCPM2 strömmar i bitar om 0,12–0,16 s, och appen gör ett ansiktsanrop per bit.
  - Mätt direkt mot den levande servern med lyssnarströmmen igång: anropen som väntar tar 1–27 ms. Första bilden
    kommer 46–65 ms efter första biten när bitarna kommer i följd (forsta_anrop-provet).
  - De ~0,2 s i appen är alltså tiden det tar för rösten att få fram 0,44 s ljud medan hjärnan genererar samtidigt.
  - Appens ljud_fore_bild_s (0,56–0,79) är summan av de bitar som hunnit komma, inte ansiktets krav.
- **Att följa upp:** de två nya luckorna på 0,58 s ("kort" och "vanlig") och röstens +0,09 s. Båda hör till
  huvudsessionens område.

## Munnen mindre och nicken i tal (2026-12-07 kväll)
Robin efter Meet-demon: munnen är för stor och ser inte naturlig ut (AF_MUN_FORST 2,6). Han sa också "Ja, dämpa" om
nicken i tal. Mätt med `diag_mun.py <klipp> a..j`.

**Orsaken:** snittet i tal låg nära Robins, men topparna var 40 % större (p95 0,39–0,44 mot 0,29–0,30) och spridningen
nästan dubbel (0,13 mot 0,075). Den stora gapningen tippade dessutom huvudet bakåt vid varje stavelse: r(nick, mun)
var −0,56 till −0,76, mot ~0 före och +0,1–0,3 hos Robin.

**Dämpning av nicken i tal** (AF_LUGN_PITCH_TAL 0,7/0,5 och LUGN_STIL 0,6):
- Nicken sjönk bara 10–15 %, och kopplingen till munnen var kvar.
- Att låsa huvudvinklarna under förstärkningen (MUN_HALL_HUVUD) gav bara −0,56 → −0,48. Kopplingen sitter i hur
  modellen ritar en stor gapning, inte i vinkeln.

**Lägre förstärkning** (med MUN_HALL_HUVUD):

| MUN_FORST | mun p95 minne/mbp/en (Robin 0,30/0,31/0,29) | mun i tal | nick (Robin 0,83/0,45/0,72) | r(nick,mun) | läppslut minne/mbp |
|---|---|---|---|---|---|
| 2,6 (live) | 0,41/0,39/0,44 | 0,16/0,21/0,15 | 0,91/1,02/1,02 | −0,56/−0,76/−0,56 | 0,63/0,71 |
| 2,2 | 0,37/0,35/0,39 | 0,15/0,19/0,14 | 0,78/0,86/0,90 | −0,39/−0,69/−0,39 | 0,75/0,86 |
| 1,9 | 0,33/0,29/0,35 | 0,13/0,17/0,12 | 0,73/0,80/0,84 | −0,31/−0,64/−0,31 | 0,75/0,86 |
| **1,6** | **0,28/0,25/0,30** | 0,12/0,15/0,11 | **0,69/0,72/0,80** | −0,20/−0,56/−0,22 | **0,75/1,00** |
| 1,3 | 0,24/0,22/0,24 | 0,10/0,13/0,09 | 0,68/0,69/0,73 | −0,08/−0,52/−0,16 | 0,75/0,71 |

**Valt: MUN_FORST 1,6 och MUN_HALL_HUVUD på** (LUGN_PITCH_TAL lämnas på 1,0, alltså av).
- Topparna blir ca 92 % av Robins och nicken som hans, och läppsluten blir bäst.
- Följsamheten är oförändrad (r 0,51/0,79/0,56).
- Snittet i tal blir 65–77 % av Robins: tvillingens mun stänger mer mellan stavelserna, och att nå 100 % i snitt gav
  för stora toppar.
- Video: `twin/private/demo/mun_16_fore_efter.mp4` (nu 2,6 | ny 1,6 | Robin).
