# The twin in Google Meet

A meeting robot that joins a Google Meet call as a guest named "Robin (AI)", with the twin's face as its camera and the
twin's voice as its microphone.

## How it fits the system

The robot is a thin layer on top of [the app](../app). It opens its own Chrome, injects [sida.js](sida.js) before Meet's own
code, and passes audio and video between the meeting and the app on 8790. The app does the listening, thinking, speaking
and drawing, exactly as in the browser.

```
Meet page in its own Chrome   <- sida.js, injected before Meet's code
   camera     = a canvas with the face (listening frames, and speech frames from /api/rt)
   microphone = the twin's voice (Web Audio)
   meeting audio -> motesrobot.mjs -> /api/listen (test=1) -> /api/rt (kanal=meet) -> back into the page
```

Meet plays the other participants through Web Audio, not through the WebRTC tracks, so [sida.js](sida.js) taps everything
that is connected to the page's speakers. The voice is played 110 ms ahead of its frames, because Meet's audio path is longer
than its video path.

Only Node 24 and Chrome are needed. The robot uses no npm packages.

## Running it

1. Start the twin and let it warm up: `.\start_tvillingen.ps1`. The app (8790), the face (8794) and the voice (8797) must be up.
2. Create a meeting in Google Meet and copy the link.
3. Start the robot:
   ```powershell
   node twin\meet\motesrobot.mjs https://meet.google.com/abc-defg-hij
   ```
4. A separate Chrome window opens, continues as a guest, types the name and asks to join. Click **Admit** in the meeting.
5. Talk. Stop with Ctrl+C or by closing the Chrome window.

| Flag | Default | What it does |
|---|---|---|
| `--vem` | `publik` | Who the twin is talking to. The app forces `publik` for Meet unless the name is listed in `TWIN_MEET_VEM` |
| `--namn` | `Robin (AI)` | The guest name in the meeting |
| `--sprak` | `auto` | Language per utterance (`sv`, `en`, `de`), or locked to one of them |
| `--server` | `http://127.0.0.1:8790` | The app |
| `--utan-spek` | | Turns off the early start, where the brain begins during your pause |
| `--forskjut` | `110` | Milliseconds the voice plays ahead of the frames |
| `--textning` | | Shows captions of what the twin says in its camera |
| `--utan-skill` | | Hides the chosen skill in the camera |
| `--hogtalare` | | Plays the meeting through this computer's speakers (muted by default, otherwise you hear it twice) |
| `--styr` | `8785` | The control port, see below |
| `--port`, `--chrome` | `9333`, Chrome's default path | Chrome's debugging port and executable |

### The control port

The robot listens on `127.0.0.1:8785`, reachable only from this computer.

| Request | What it does |
|---|---|
| `POST /fraga` with text | As if someone in the meeting said it, for example to make the twin greet first |
| `GET /tur` | `{"tur": true}` while the twin has the floor |
| `POST /forskjut` with a number | Changes the lip-sync offset during the meeting |
| `POST /dov` with `1` or `0` | Stops or resumes replying ("dov" means deaf) |
| `POST /kort` with JSON | Shows or hides a memory card next to the face (demos) |

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8785/fraga -Body 'Say hello to everyone in the meeting' -ContentType 'text/plain; charset=utf-8'
```

## Rules for this channel

- **Public by default.** Everyone in a meeting is treated as a stranger (`publik`): no names of family, friends or the home
  town, no private details, and no memories or episodes saved about the guests. The app enforces this on its side, so the
  flag alone cannot open it. Only names listed in the environment variable `TWIN_MEET_VEM` (comma-separated) get their own
  rules.
- **No tools.** In the `meet` channel the twin cannot control the home, lists or reminders, or change memories.
- **No voice is kept.** The meeting audio is transcribed with `test=1`, so nobody's voice is saved for voice training.
- **Honest about being an AI.** The guest name says "(AI)", and asked directly, the twin says it is Robin's digital twin.
- **No login.** The robot is a guest with its own Chrome profile in `brain/data/meet_chrome` (gitignored). Each new meeting
  starts a fresh session in the app.
- **It can be interrupted.** If someone talks for more than about half a second while the twin speaks, and it is more than
  "mm" or "okay", the twin stops at once. Only what it actually said goes into the history, and what the person says
  becomes the next question.
- **Some things leave the house.** The conversation passes through Google's servers.

## Demo with the interviewer "Sam"

Sam is a second robot that joins the same meeting, asks questions from a file and records the meeting's own streams, never
the screen.

1. The twin: `node twin\meet\motesrobot.mjs <link>`
2. The interviewer: `node twin\meet\intervjuare.mjs <link>`. It joins as "Sam", asks the questions in
   [fragor.txt](fragor.txt) and records to `twin/private/demo/` (gitignored).
3. The host admits both, with their own camera and microphone off.

Each line in a question file is `language|question`, with `sv`, `en` or `de`. Optional fields between them show a scene
(`visa=whiteboard`), interrupt the previous answer (`avbryt=seconds`) and more; see the top of
[intervjuare.mjs](intervjuare.mjs). Other question sets are in the `fragor_*.txt` files. Choose one with `--fragor`.

Sam's voice is made up: VoxCPM with no reference, not any real person's voice. The questions are recorded in advance
(`intervjuare.mjs --bara-ljud`). Each recording is checked with the app's speech to text (`/api/stt`) and recorded again until
it is heard in the right language with at least 80% of the words right, up to `--forsok 6` tries.

Besides the face, the twin's camera (1280x720) can show the skill chosen for the answer (for example
[senior_utvecklare](../../brain/skills/senior_utvecklare)), a whiteboard when the maths help draws, and captions.

For recorded demos, `TWIN_DEMO_SCEN` points the brain to a scene file, and `TWIN_KVITTON=0` turns off the short recorded
reactions at the start of answers.

## Tests without Google

| Command | What it does |
|---|---|
| `node twin\meet\test_mote.mjs "Hej Robin! Vad har ni gjort i helgen?"` | A local page acts as Meet (getUserMedia and two WebRTC connections). A guest asks the question in the VoxCPM voice, and the page records what the guest would see and hear (webm in `%TEMP%`) |
| `node twin\meet\test_demo.mjs [--fragor twin\meet\fragor_snabb.txt]` | A full rehearsal of the Sam demo on the local page, with scenes, skill and captions |
| `python twin\meet\mat_hack.py` | Plays the demo questions through `/api/rt` and counts freezes and gaps, as `sida.js` would see them |
| `python twin\meet\mat_inspelning.py <video>` | Finds frozen frames in a recording |
| `python twin\meet\mat_gpu.py` | How voice, face and brain share the graphics card, alone and together |

Both robots log network statistics every 10 seconds ([natstat.js](natstat.js)): frames in and out, encoder limits, dropped
frames and freezes.

## Measurements

| Date | Where | Result |
|---|---|---|
| 2026-12-03 | Local test meeting | The question was heard right, the answer started after 1.3 s |
| 2026-12-03 | Real Meet | Guest join works, the meeting audio is heard, and the twin answered "Hejsan." after 1.4 s |
| 2026-12-05 | Real Meet, lip sync | Voice 0 ms ahead: sound 100 ms after the mouth. 120 ms ahead: in sync. 200 ms: sound 85 ms early. 110 ms is kept |
| 2026-12-07 | Real Meet, six questions | Answer heard 0.70–1.09 s after the question (median 0.93 s; the local test meeting 0.72 s). 0 late frames from the twin. 14 short repeated frames in 245 s, 13 of them between answer and listening |
| 2026-12-07 | Real Meet, demo with 16 questions (8 min 56 s) | Answer heard 0.70–1.35 s after the question (median 0.89 s), 0 late frames |
| 2026-12-10 | Local rehearsal, Swedish, 5 questions | Median 0.88 s with the fast-reply switches off, 0.47–0.51 s with them on |
| 2026-12-10 | Local rehearsal, English, 6 questions | Median 0.79 s with the switches on |

Times are measured at the listener's end. Delay in microphones and speakers is not included. Answers in Meet often open with a
short recorded reaction, so they are not directly comparable with the app.

A finding from the 7 December demo: the first take had 6.6 s of silence before the last answer. The question went on after a
pause, and an early start on the second half held the brain's lock. An early start that is working on a different text is now
cancelled when the answer is requested.

## Limits

- Someone in the meeting has to admit the robot each time.
- Meet changes its page now and then. The join flow (guest choice, name field, waiting room) may break and need updating in
  [motesrobot.mjs](motesrobot.mjs).
- Fast drafts while you talk (`TWIN_FORE`) are used in the app but not in Meet. The early start during your pause is.
- Delay through Meet adds to the app's own times, in both directions.
