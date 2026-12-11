# Robin – digital tvilling

Läs **HANDOVER.md** först. Där står mål, krav, integritetsregler och nästa steg. Den är Robins egen och finns bara lokalt
i huvudmappen (Documents/robin), inte i git: committa den aldrig. Detsamma gäller `research/`.

- Svara Robin på svenska.
- Foton och videor av Robin och barnen får aldrig hamna i git eller laddas upp utan att han ber om det (`twin/private/`, `twin/gaussian/TalkingGaussian/`, `twin/voice/ljud|samtal|prov/`, `brain/data/` är gitignorerade). Familjefoton används bara för ansiktsigenkänning, lokalt.
- Nuvarande fas: tvillingens utseende och rörelser, och (sedan 2026-11-30, på Robins begäran) hjärnan mot LM Studio i `brain/`. Ingen app än.
- Varje merge eller push till `main` ska ha med en uppdatering av README: den README som gäller delen som ändrats (huvud-README och/eller delens egen, t.ex. `brain/README.md`) ska beskriva ändringen och delens status (vad som fungerar, mätta siffror, vad som är kvar). README-filerna är på engelska. Robins regel, 2026-12-10.
- Före varje merge eller push till `main` som rör appen, hjärnan, minnet, rösten, ansiktet eller taltolken körs hela kedjan: `twin/eval/hel_kedja.py` med 26 repliker i torrprovsläge (instruktion överst i skriptet), med alla tjänster startade som vanligt och inget annat tungt jobb på grafikkortet. Kedjan körs tre gånger och `hel_kedja.py --jamfor <namn1> <namn2> <namn3>` jämför medianen av de tre körningarna med `twin/eval/hel_referens.json` (en enda körning räcker inte: samma inställning gav 0,504, 0,594 och 0,551 s 2026-12-11). Är medianen eller p75 för "hörs" mer än 0,03 s sämre blir det ingen merge förrän orsaken är hittad. Siffrorna (p50, p75, mot referensen) skrivs i commit-meddelandet. Att mäta bara den ändrade delen räcker inte: 2026-12-10 blev hela kedjan 0,1 s långsammare fast varje ändrad del var lika snabb mätt för sig. Robins regel, 2026-12-11 (tre körningar sedan samma dag).
- Huvuddatorn är nu RTX 5090-datorn (Windows, 126 GB RAM). LM Studio-servern kör på `127.0.0.1:1234`.
