# The app

The web app that conducts the twin: it listens, decides when you have finished, asks the brain, and streams the voice and the
face back to the browser.

## How it fits the system

The app is the only part that talks to the others. Each service does one thing and never calls another service. See the
[top-level README](../../README.md#the-architecture) for the whole picture.

```
browser (app.html in live.html)
   |  microphone audio in 0.2 s pieces            ^  sound and frames as ndjson
   v                                              |
server.py on 8790 ---------------------------------
   |-> streaming speech to text, Swedish   KB-Whisper          8796  (twin/gpu/tvilling_gpu.py)
   |-> voice                               VoxCPM2 + LoRA      8797  (same process)
   |-> face                                Avatar Forcing      8794  (same process)
   |-> brain                               Qwen 3.5 9B FITQ    1234  (TensorFold, via brain/robin_brain)
   |-> memory search                       bge-m3 + reranker   8799
   '-> face and speaker recognition                            8792
```

| File | What it does |
|---|---|
| [server.py](server.py) | The HTTP server, the real-time path `/api/rt`, drafts, pairing and the status page |
| [lyssna.py](lyssna.py) | Streaming listening: Silero VAD, running transcription, end-of-turn rules, text clean-up |
| [turslut.py](turslut.py) | Smart Turn: hears from the tone of voice whether you have finished or are only pausing |
| [talord.py](talord.py) | Writes numbers as words in English and German before they reach the voice |
| [app.html](app.html) | The conversation layer on top of the video: status, subtitles, microphone, start screen |
| [live.html](live.html) | Plays sound and frames against the audio clock, and reports pauses to `/api/diag` |
| [panel.html](panel.html), [hjarna3d.js](hjarna3d.js) | The demo panel (`?panel=1`) with the 3D brain and the measured time of each step |
| [traning.html](traning.html), [traning_api.py](traning_api.py) | The training room |
| [inspelning.html](inspelning.html), [inspelning.py](inspelning.py) | Recording mode for a phone (see [twin/INSPELNING.md](../INSPELNING.md)) |

## Running it

Normally the start script starts the app together with everything else:

```powershell
.\start_tvillingen.ps1            # start whatever is not running
.\start_tvillingen.ps1 -Status    # show the status
```

To run only the app, with the other services already up:

```powershell
cd twin\app; $env:TWIN_HOST = '0.0.0.0'; ..\..\brain\.venv\Scripts\python.exe -u server.py
```

The app warms up for about a minute before you can talk. The start screen shows the progress.

| Address | What |
|---|---|
| http://127.0.0.1:8790 | The twin, talking to Robin |
| http://127.0.0.1:8790/?vem=publik | Public mode, for demos: no family names, no private memories, no memories saved about the guest |
| http://127.0.0.1:8790/?test=1 | Test mode: nothing is saved, neither conversation, memories nor voice |
| http://127.0.0.1:8790/?panel=1 | The demo panel next to the face |
| http://127.0.0.1:8790/halsa | Status of every service (`/api/halsa` as JSON) |
| http://127.0.0.1:8790/traning | The training room (the star in the top right corner) |
| http://127.0.0.1:8790/inspelning | Recording mode for a phone (needs https, see below) |
| http://127.0.0.1:8790/_ui | The conversation layer without a face, for tests |

`?vem=` ("who") sets who the twin is talking to. Each family member has an identifier, and the rules for that person apply:
children get child rules, adults in the family never see Robin's private memories, and a name the twin does not know is
treated as an acquaintance. `?sprak=sv|en|de` locks the language. Without it the language is detected per utterance.

### Using it

- Click **Starta samtal** ("start conversation") to begin. The microphone button turns hands-free listening on and off.
- Or hold **Space** to talk and release to send. Press **/** to type instead.
- If you start talking while the twin speaks, it stops and listens.
- The camera checks every three seconds who is in front of it, and that decides whose rules apply. Public mode
  (`?vem=publik`) is never overridden.

### Switches

The start script turns on the fast-reply switches below. In `server.py` itself most of them default to off. Set them before
starting; the start script leaves running services alone.

| Variable | Value when started by the start script | What it does |
|---|---|---|
| `TWIN_SNABBA_SVAR` | (unset) | `0` turns off all the fast-reply switches at once |
| `TWIN_STROM` | `1` | Swedish speech to text by the streaming engine on 8796, instead of KB-Whisper inside the app |
| `TWIN_STROM_STEG` | `0.1` | Seconds of new speech before a new streaming pass |
| `TWIN_FORE` | `1` | Drafts: the brain and the voice start before you have finished |
| `TWIN_SNABB` | `1` | A complete Swedish question ends after 96 ms of silence |
| `TWIN_FORLAS` | `1` | The brain reads the background while you talk (FITQ brain only) |
| `TWIN_HALL_MS` | `400` | The brain pauses this long while the voice makes its first sound (FITQ brain only) |
| `TWIN_PORT` | `8790` | Port |
| `TWIN_HOST` | `0.0.0.0` | `127.0.0.1` keeps the app on this computer only |
| `TWIN_FACE_URL`, `TWIN_TTS_URL`, `TWIN_VOICE_URL` | `:8794`, `:8797`, `:8792` | The face, the voice and recognition |
| `TWIN_VAKEN_S` | `120` | Seconds without a reply before the brain is woken with a one-token request (`0` = off) |
| `TWIN_KVITTON` | (on) | `0` turns off the short recorded reactions ("Hmm.") at the start of answers |
| `TWIN_TORRPROV` | `0` | `1` makes test requests unable to use tools or write to the database |
| `TWIN_GPU_KLASS` | `high` | The app's priority on the graphics card |

If the voice on 8797 does not answer, the app falls back to Piper, a plain Swedish voice on the processor.

## How a reply flows

1. The browser sends microphone audio to `/api/listen` in pieces as soon as it hears speech. The text grows on screen while
   you talk.
2. [lyssna.py](lyssna.py) decides when your turn is over, from both silence and text. A Swedish complete question ends after
   96 ms of silence, a greeting such as "Hej!" waits 600 ms because more usually follows, and a sentence that stops mid-way
   ("och", "att", a comma) waits 1.6 s. Smart Turn adds a judgement from the tone of voice: a Swedish model trained on Robin's
   own turns, and Smart Turn v3.2 for English and German.
3. While you talk, a draft answer is started for the current text. If your words change, the draft is thrown away. A draft can
   never save a memory or use a tool: that happens only once the turn is over and the draft is used.
4. `/api/rt` streams the answer: the brain writes, each phrase goes to the voice, each piece of sound goes to the face, and
   sound and frames go to the browser together.
5. [live.html](live.html) starts playback once a small buffer has arrived (0.3–1.5 s, adjusted after each reply), and reports
   pauses and skipped frames to `/api/diag`.

The start greeting also goes through `/api/rt`, with the field `fast`: the phrase is spoken as it is, without the brain, so
the lips move. Before 10 December 2026 it went through `/api/say`, which asked the face for a clip it no longer makes, and the
greeting played as sound only.

## Rules and safety

- **Who is talking decides what is allowed.** Robin sees everything. Children, adults in the family, acquaintances and
  public mode each get their own rules, set in code in [brain/robin_brain/twin.py](../../brain/robin_brain/twin.py). In public
  mode, sentences that name the family or the home town are removed before they are spoken.
- **Other devices must be paired.** A device on the home network that is not paired gets public mode without tools. Open
  <http://127.0.0.1:8790/parkod> on the computer to get a pairing link (`/para?kod=...`). The code is valid until the app
  restarts.
- **https and http share port 8790.** A phone needs https for its camera. The app answers both on the same port when it has a
  certificate.
- **Voices.** If the speaker is Robin, the utterance is saved as 48 kHz audio and text in `twin/voice/samtal/` (gitignored)
  for voice training. Everyone else's voice, children included, is never saved. `test=1` saves nothing.
- **Camera frames stay in memory.** The latest frame is kept per channel so that the brain can look when asked, and is never
  written to disk. In public mode the twin sees only the picture the demo page shows, never the home camera.

## Tests

| Command | What it checks | Needs |
|---|---|---|
| `brain\.venv\Scripts\python.exe twin\app\test_avbrott.py` | Interrupting the twin, against a fake brain, voice and face and an empty database | Nothing running, no graphics card |
| `brain\.venv\Scripts\python.exe twin\app\test_lyssna.py` | End-of-turn rules and text clean-up, on Robin's saved utterances in real time | Saved utterances (gitignored) |
| `brain\.venv\Scripts\python.exe twin\app\test_rt.py "question"` | `/api/rt` as the browser sees it: time to first sound and frame, and pauses | The whole twin |
| `brain\.venv\Scripts\python.exe twin\app\test_mobil.py` | The same with a phone's screen size: data per frame and real-time margin | The whole twin |

The tests mark their requests as tests, so nothing ends up in the conversation history. For deeper analysis:
[analys_lagg.py](analys_lagg.py) pairs the server's timeline with the browser's measurements and says what was late,
[manniskoprov.py](manniskoprov.py) scores how close the last replies were to a human conversation, and
[lappsynk.py](lappsynk.py) measures lip sync in a recording.

## Measurements

| Date | What | Result |
|---|---|---|
| 2026-12-10 | Swedish complete questions, end of turn with `TWIN_SNABB=1` (177 questions from Robin's recordings) | 192 ms median, was 320 ms |
| 2026-12-10 | Start greeting through `/api/rt` | 83 frames with 3.3 s of sound, first packet after 0.24 s (was sound only) |
| 2026-12-10 | 30 replies played into the real page, before the faster voice | 0.67 s median, complete questions 0.50 s, 0 pauses, 1 skipped frame, 28 of 30 got through |
| 2026-12-07 | First reply after a quarter of an hour idle, before the wake-up request | 6 s, of which 5.8 s before the brain's first word |
| 2026-12-07 | One new HTTP connection per request on Windows | 0.7 ms median, about 16 ms in one call of twenty. The app now keeps connections open |

The full chain, from your last word to sound, is measured in the [top-level README](../../README.md#where-we-have-optimised).

## Limits

- It needs the whole stack on one RTX 5090. The models, the built engine and Robin's data are not in the repository.
- The twin can pick up an old conversation as if it were still going on.
- Short or unclear words, and some names, are misheard. Extra words and names for the speech to text go in
  `brain/data/tolk_ord.txt` (gitignored).

## History

The app was first built on 30 November 2026 with LM Studio as the brain, Piper as the voice, and a 2D face drawn from one
photo. Later faces included MuseTalk, Ditto and a 3D TalkingGaussian model, and the voice was a Chatterbox clone for a while,
before the current Avatar Forcing face and VoxCPM2 voice. Since 6 December the voice and the face share one
process. The old 2D face is still at `/2d`, and the earlier faces are in `twin/demo`, `twin/ditto` and `twin/gaussian`.
