# The twin on WhatsApp

A small bridge that lets approved contacts message the twin on WhatsApp. It answers text with text, and voice notes with voice
notes in Robin's voice.

This is a demo. It uses Meta's official WhatsApp Cloud API with the free test number, which can message up to five approved
numbers.

## How it fits the system

The bridge, [brygga.py](brygga.py), is its own process. It runs the brain library (`brain/robin_brain`) itself and borrows
two services: the app's speech to text and the voice.

```
WhatsApp -> Meta -> Cloudflare tunnel -> brygga.py (127.0.0.1:8793) -> robin_brain -> brain (1234)
                                              |-> /api/stt?bara_text=1 in the app (8790), for voice notes in
                                              '-> VoxCPM2 voice (8797) -> Ogg/Opus, for voice notes out
```

While it thinks, the bridge marks the message as read and shows "typing...".

## Rules for this channel

- **Only listed numbers get an answer.** Numbers missing from `kontakter` ("contacts") are ignored.
- **Each number has a listener.** The twin talks as it would to that person. Adults in the family get an adult tone and
  nothing from the private layer. A name the twin does not know, such as `gast` ("guest"), is treated as an acquaintance:
  friendly, and nothing private about the family.
- **No tools and no shortcuts.** The contact cannot control the home, the lists or the reminders, or change memories.
- **Incoming voice notes are never kept for voice training.** They are transcribed with `bara_text=1` ("text only"), which
  skips speaker recognition.
- **Conversations are saved** as ordinary conversations with that person, as in the app. Everything passes through Meta's
  servers.
- **Every request from Meta is checked** against the app secret (`X-Hub-Signature-256`), and a wrong signature is rejected.
  Only `/webhook` is reachable from outside.
- Meta resends a message if the answer is slow. The bridge answers each message once.

## Setting it up (once)

1. Go to <https://developers.facebook.com>, choose *Create app* and the WhatsApp use case ("Connect with customers through
   WhatsApp"). A test number is created automatically.
2. Under **WhatsApp -> API Setup**:
   - copy the *Phone number ID*
   - add each contact's number under *To* (they confirm with a code in WhatsApp)
   - click *Generate access token*. It is valid for 24 hours. For a longer one, create a system user with a permanent token
     under Business settings -> System users, with the permissions `whatsapp_business_messaging` and
     `whatsapp_business_management`.
3. Under **App settings -> Basic**, copy the *App secret*.
4. Fill in `brain/data/whatsapp.json` (gitignored). The bridge creates it on first start, with a random `verify_token`:
   ```json
   {"token": "...", "phone_number_id": "...", "app_secret": "...",
    "kontakter": {"46700000001": "gast"}, "svar_som": "speglar"}
   ```
   Write each number as Meta sends it: country code without `+` and without the leading zero. `svar_som` ("answer as") is
   `speglar` ("mirror": voice for voice, text for text, the default), `text` or `rost` (always voice).
5. Start the bridge and the tunnel:
   ```powershell
   powershell -ExecutionPolicy Bypass -File twin\whatsapp\starta.ps1
   ```
   The script prints a *Callback URL* and a *Verify token*. Enter them under **WhatsApp -> Configuration -> Webhook**, and
   subscribe to the field `messages`.
6. The contact writes to the test number first. The twin may only answer within 24 hours of their latest message. Tell them
   they are talking to an AI.

The quick tunnel (trycloudflare.com) gets a new address at every start, so the Callback URL must then be updated. A fixed
address needs a named tunnel with a DNS record on your own domain.

To run the bridge without the script: `brain\.venv\Scripts\python.exe twin\whatsapp\brygga.py`. It needs the app (8790), the
voice (8797) and the brain (1234) to be running.

| Variable | Default | What it does |
|---|---|---|
| `WHATSAPP_PORT` | `8793` | The bridge's port, on 127.0.0.1 only |
| `WHATSAPP_KONFIG` | `brain/data/whatsapp.json` | The settings file |
| `TWIN_APP_URL` | `http://127.0.0.1:8790` | The app, for speech to text |
| `TWIN_TTS_URL` | `http://127.0.0.1:8797` | The voice |
| `WHATSAPP_TEST` | | `1`: nothing is saved in the conversation history |

## Test without Meta

```powershell
brain\.venv\Scripts\python.exe twin\whatsapp\test_brygga.py
```

A fake Graph API and signed webhook calls, as if from Meta. It checks the webhook verification (right and wrong token), a
wrong signature, text in and out, the read mark and typing indicator, duplicates, an unknown number, a request to control the
home, and a voice note in and out (Ogg/Opus mono). Nothing is saved and no real WhatsApp is used. It needs the app, the voice
and the brain running. 10 of 10 checks passed on 3 December 2026.

## Limits

- The test number reaches at most five approved numbers, and only within 24 hours of their last message.
- The access token from API Setup expires after 24 hours.
- The quick tunnel's address changes at every start.
- Only text and voice notes are understood. Other message types get a short reply saying so.
- Unlike the app, the bridge does not stream: each answer is written and spoken in full before it is sent.
