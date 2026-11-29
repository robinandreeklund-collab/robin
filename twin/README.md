# Tvillingen, steg 1: "modellen av mig"

Ett porträttfoto blir en animerad digital tvilling som andas, blinkar, flyttar blicken, rör huvudet lite och rör munnen när den pratar. Det finns **ingen AI-modell för samtal** än. Det här är bara själva kroppen och ansiktet.

## Så fungerar det
1. `build_model.py` hittar 478 ansiktspunkter i fotot (MediaPipe Face Landmarker, inklusive iris och djup).
2. Ringar runt huvudet (hår, öron, hals) och ett rutnät för kropp och bakgrund läggs till, och allt trianguleras till ett nät på ca 650 punkter.
3. Munhålan lämnas öppen i nätet. När käken sänks syns en mörk munhåla och **dina egna tänder**, som klipps ut ur ett foto där du ler (`--teeth`). De skalas till rätt storlek, färgkorrigeras till inomhusljus och fästs vid överläppen.
4. Vikter räknas ut för huvudrörelse (3D-rotation med djupet från MediaPipe), käke, mungipor, ögonbryn och andning.
5. `index.html` deformerar nätet 60 gånger per sekund i WebGL:
   - **Vila:** blinkningar med naturlig rytm (ibland dubbelblink), blickförflyttningar (saccader), andning, små huvudrörelser och ett lätt leende som varierar.
   - **Tal:** munnen följer ljudnivån. Bredden följer ljudets klang (i/e bredare, o/u smalare). Ögonbryn och nickningar följer betoningar.
   - Ljudkälla: **mikrofon** (prata, så pratar tvillingen med dig), **ljudfil** (t.ex. ett röstmemo av dig) eller **demo** (låtsasprat utan ljud).

## Köra
```bash
python -m venv venv && ./venv/bin/pip install mediapipe scipy pillow numpy
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
./venv/bin/python build_model.py MITT_FOTO.jpg --teeth LEENDE_FOTO.jpg --task face_landmarker.task --out private
```
Öppna sedan `private/tvilling.html` i en webbläsare. Filen är fristående, med bild och modell inbäddade. Tangenten `M` visar nätet och `H` döljer knapparna. `?demo` startar låtsasprat direkt.

`private/` ligger i `.gitignore`, så foton och den byggda modellen hamnar aldrig i git.

## Val av foto
Bäst är ett **rakt framifrån-foto med neutralt ansikte, jämnt ljus, öppna ögon och stängd mun**. Nu används en selfie i vit t-shirt (naturligt foto) och som alternativ porträttet med kostym. Tänderna tas från ett foto med ett brett leende. Foton med solglasögon, keps eller hatt eller från sidan fungerar inte som grund. De är däremot användbara senare, för att verifiera identiteten och träna en 3D- eller videomodell.

## Begränsningar (2D-versionen)
- Det är en 2D-deformation av *ett* foto. Stora huvudvridningar, riktiga tänder och tunga och uttryck som inte finns i fotot går inte att få fram.
- Tänderna kommer från ett enda leende foto, så de ser alltid likadana ut.
- Ingen läppsynk per fonem ännu, bara ljudnivå och klang.

## Nästa steg för ansiktet (på RTX 5090)
1. Spela in **2–5 minuter video** av dig framifrån där du pratar, lyssnar, ler och är tyst.
2. Byt 2D-renderaren mot **LivePortrait / FasterLivePortrait** (huvud, blink, uttryck) + **MuseTalk** (läppsynk mot riktigt tal), som körs lokalt på grafikkortet och strömmas till appen.
3. Samma gränssnitt behålls: ljud in → rörelse ut. Appen och "hjärnan" behöver inte ändras.
