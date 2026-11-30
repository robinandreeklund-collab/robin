# Så spelar du in videon till din avatar

En inspelning, ca 15 minuter med förberedelser, som duger för alla modellerna (MuseTalk, AVTR-1, 3D). Bygger på
vad Microsoft, HeyGen, Synthesia och Tavus kräver (research/optimal-avatar.md §4). Det viktigaste: **stilla kamera,
jämnt ljus, små huvudrörelser.**

**Enklast: inspelningsläget i mobilen.** Starta servern (`TWIN_HOST=0.0.0.0`) och öppna
`https://<datorns IP>:8790/inspelning` i mobilen (servern skriver ut adressen). Godkänn varningen om certifikatet
första gången (självsignerat, bara hemnätet). Sidan går igenom förberedelserna, gör en kamerakoll som säger vad du ska
ändra, och läser sedan upp varje steg nedan med nedräkning. Videon laddas upp till `twin/private/video/` medan du
spelar in, med tidsmarkeringar för varje steg (`inspelning_<tid>.json`).

## Före
- **Kamera:** mobilens bakre kamera (inte selfiekameran), **4K, 30 fps**, liggande eller stående spelar ingen roll.
  Stäng av "porträttläge", skönhetsfilter och videostabilisering om det går.
- **Stativ** (eller stadigt på en hylla/bokhög), **i ögonhöjd**, ca 60–80 cm bort. Lås fokus och exponering
  (håll fingret på ditt ansikte tills det står AE/AF-lås).
- **Bildutsnitt:** huvud och axlar, ansiktet ungefär en tredjedel av bildens höjd, lite luft ovanför huvudet.
  Gärna en hand i bild för sten-sax-påse-delen (se nedan) – testa att handen syns bredvid ansiktet.
- **Ljus:** mjukt och jämnt framifrån, t.ex. ett fönster **framför** dig (inte bakom) eller en lampa bakom kameran.
  Inga hårda skuggor, inget motljus, samma ljus hela tiden (stäng dörren mot rum där ljuset ändras).
- **Bakgrund:** lugn och stilla. Ingen tv, inga människor eller husdjur som rör sig.
- **Du:** samma kläder hela tiden, inget som täcker munnen, inga glasögon/keps/hörlurar. Håret som vanligt.
- **Ljud:** tyst rum. Stäng av fläktar och diskmaskin.

## Inspelningen (en enda tagning, ca 7 minuter)
Sitt bekvämt och stilla, titta in i **kameralinsen** (inte på skärmen). Avbryt inte vid småfel – prata vidare.

1. **Lyssna, 1 minut.** Sitt tyst och titta i kameran som om någon pratar med dig. Blinka naturligt, nicka lite
   ibland, le svagt någon gång. Munnen stängd. *Det här blir avatarens tomgång och "lyssnar"-läge.*
2. **Prata, ca 4 minuter.** Prata som med barnen eller en vän, i lugnt tempo:
   - berätta om din dag, ett minne, något du gillar (gärna glatt och engagerat en stund),
   - något allvarligt och lugnt (som när du tröstar),
   - något bestämt (som en tillsägelse),
   - skratta på riktigt någon gång,
   - säg tydligt: *"Pappa bakar bullar, mamma målar boden."* och *"Sju sjösjuka sjömän sköttes av sju sköna
     sjuksköterskor."* och *"Ooo, iii, ååå, äää, ööö."*
   Låt tänderna synas naturligt – prata som vanligt, inte med stängda läppar. Inga överdrivna miner.
   **Huvudet:** små naturliga rörelser är bra, men inga stora vridningar (under ca 30 grader).
3. **Lyssna igen, 30 sekunder.** Som i steg 1.
4. **Gester, ca 1 minut** (paus 2–3 s i rakt läge mellan varje):
   titta långsamt åt höger och tillbaka · åt vänster och tillbaka · upp · ner · luta huvudet · nicka två gånger ·
   skaka på huvudet. Gör varje gest två gånger.
5. **Sten, sax, påse, ca 30 sekunder:** håll upp handen bredvid ansiktet, i bild, och visa **sten** (knuten hand),
   håll 2 s, ner. Sedan **sax**, sedan **påse**. Gör alla tre två gånger. Säg gärna "sten, sax, påse!" första gången.
6. **Lyssna, 10 sekunder** till sist.

## Efter
Lägg filen i `twin/private/video/` (samma mapp som förra gången) och säg till. Den är gitignorerad och laddas inte
upp någonstans.
