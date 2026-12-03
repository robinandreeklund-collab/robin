# Tvillingen på WhatsApp (demo)

Din syster skriver eller skickar röstmeddelanden till ett eget WhatsApp-nummer ("AI-Robin"), och tvillingen svarar
med text eller med röstmeddelanden i Robins röst. Byggt på Metas officiella Cloud API med det gratis testnumret,
som får skriva med upp till fem godkända nummer.

```
WhatsApp -> Meta -> Cloudflare-tunnel -> brygga.py (127.0.0.1:8793) -> tvillingen (LM Studio)
                                                    |-> /api/stt i webbappen (Whisper) för röstmeddelanden in
                                                    |-> VoxCPM (8797) -> Ogg/Opus för röstmeddelanden ut
```

## Vad som gäller i kanalen
- Bara nummer i `kontakter` får svar. Andra ignoreras.
- Tvillingen pratar som med den personen (`teresa`, `penelope`, `pernilla` är kända systrar): vuxen ton, inget från
  det privata lagret.
- Inga verktyg och inga genvägar: hon kan inte styra hemmet, listorna, påminnelserna eller ändra minnen.
- Hennes röstmeddelanden tolkas med `bara_text=1`, så de hamnar aldrig i Robins röstträning.
- Samtalen sparas som vanliga samtal med henne (samma som när barnen pratar), men allt går via Metas servrar.
- Varje anrop från Meta kontrolleras med appens hemlighet. Utifrån nås bara `/webhook`.

## Registrering (görs en gång)
1. Gå till https://developers.facebook.com, välj *Create app* och användningsfallet för WhatsApp
   ("Connect with customers through WhatsApp"). Ett testnummer skapas automatiskt.
2. Under **WhatsApp -> API Setup**:
   - kopiera *Phone number ID*
   - lägg till din systers nummer under *To* (hon får en kod i WhatsApp att bekräfta)
   - *Generate access token* (gäller 24 timmar; för längre: en systemanvändare med permanent token under
     Business settings -> System users, behörigheterna `whatsapp_business_messaging` och `whatsapp_business_management`)
3. Under **App settings -> Basic**: kopiera *App secret*.
4. Fyll i `brain/data/whatsapp.json` (gitignorerad, skapades med ett slumpat `verify_token`):
   ```json
   {"token": "...", "phone_number_id": "...", "app_secret": "...",
    "kontakter": {"46701234567": "teresa"}, "svar_som": "speglar"}
   ```
   Numret skrivs som Meta skickar det: landskod utan + och utan inledande nolla. `svar_som`: `speglar` (röst på röst,
   text på text), `text` eller `rost`.
5. Starta bryggan och tunneln:
   ```powershell
   powershell -ExecutionPolicy Bypass -File twin\whatsapp\starta.ps1
   ```
   Skriv in *Callback URL* och *Verify token* som skriptet visar under **WhatsApp -> Configuration -> Webhook**, och
   prenumerera på fältet `messages`.
6. Din syster skriver först till testnumret (tvillingen får bara svara inom 24 timmar efter hennes senaste meddelande).
   Berätta för henne att det är AI-Robin.

Snabbtunneln får en ny adress vid varje start, så Callback URL måste uppdateras då. En fast adress kräver en namngiven
tunnel med en DNS-post på en egen domän.

## Test utan Meta
```powershell
brain\.venv\Scripts\python.exe twin\whatsapp\test_brygga.py
```
Låtsas-Graph och signerade webhook-anrop: kontrollen, fel signatur, text, dubbletter, okänt nummer, blockerade verktyg,
röstmeddelande in och ut (Ogg/Opus mono). Inget sparas. 10/10 rätt 2026-12-03.
