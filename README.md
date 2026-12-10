# Robin: a real-time digital twin

An AI version of Robin that you talk to in the browser. It looks like Robin, speaks with Robin's voice, remembers what has
been said and can do things around the house. Everything runs locally on one computer with an RTX 5090. Swedish is the main
language, and English and German also work.

**Response time:** the twin is heard about **0.6 s after your last word** (median), down from 1.27 s before the optimisation
on 10 December 2026. For complete questions the median is about 0.46 s. The goal is under 0.5 s for every kind of reply, and
that is not reached yet.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <img alt="Your voice goes through Hear, Wait for you, Think, Speak and Show, and comes back as video and sound. While you are still speaking, the brain and the voice already prepare an answer." src="docs/how-it-works-light.svg">
</picture>

1. **Hear.** Your speech becomes text while you are still talking.
2. **Wait for you.** The twin decides whether you have finished or are only pausing.
3. **Think.** The brain answers with help from its memory, the camera and its tools.
4. **Speak.** The voice starts on the first phrase, before the rest of the answer is written.
5. **Show.** The face is drawn from the sound, in the same movement as when the twin was listening.

### Why it is fast

The steps used to wait for each other. Now they overlap, and thinking starts before your last word.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/timeline-dark.svg">
  <img alt="Timeline. Before: the twin is heard 1.27 s after your last word. After: 0.66 s, because thinking starts 0.10 s before the last word." src="docs/timeline-light.svg">
</picture>

Each bar runs between the median times of two events, from 26 replies per version.

### The parts

| Part | Model or technology | Port | Code |
|---|---|---:|---|
| App and conversation logic | Python and a web page without a framework | 8790 | [twin/app](twin/app) |
| Speech to text, Swedish | KB-Whisper large in our own streaming engine | 8796 | [twin/asr](twin/asr) |
| Speech to text, other languages | Whisper large-v3-turbo | in the app | [twin/app](twin/app) |
| Turn detection | Silero VAD, Smart Turn and text rules | in the app | [lyssna.py](twin/app/lyssna.py) |
| Brain | Qwen 3.5 9B, FITQ 5.0 bpw in TensorFold | 1234 | [brain](brain) |
| Memory search | bge-m3 and a reranker | 8799 | [reranker_server.py](brain/reranker_server.py) |
| Voice | VoxCPM2 with a LoRA trained on Robin's voice | 8797 | [twin/voice](twin/voice) |
| Face | Avatar Forcing with CUDA graphs and TensorRT | 8794 | [twin/avatarforcing](twin/avatarforcing) |
| Face and speaker recognition | local, on the CPU | 8792 | [twin/voice](twin/voice) |
| Home control | Home Assistant in WSL | 8123 | [hemmet.py](brain/robin_brain/hemmet.py) |

The voice, the face and the Swedish speech-to-text share one process ([twin/gpu](twin/gpu)). In separate processes, Windows
makes them take turns on the graphics card.

## Performance

All times run **from the last word until the twin is heard** unless stated otherwise. The test plays 30 recorded replies from
Robin through the whole chain in real time, with the brain, voice and face running on the same card.

### Before and after (10 December 2026)

| | Before | After |
|---|---:|---:|
| All replies, median | 1.27 s | **0.66 s** |
| All replies, three out of four within | 1.41 s | 0.82 s |
| Complete questions, median | 1.27 s | **0.46 s** |
| Replies answered in under 0.5 s | 0% | 35% |
| The twin knows you have finished, median | 0.59 s | 0.27 s |
| Cut in too early | 4 of 30 | 4 of 30 |
| Audio dropouts | 0 | 0 |

Each column is one run with 26 complete replies. Five other runs of the final version or close variants gave 0.62–0.64 s for
all replies. Differences below about 0.03 s are noise.

### By type of reply

| Type | Before | After | Why |
|---|---:|---:|---|
| Complete questions | 1.27 s | 0.46 s | the answer can start before the question ends |
| Home commands | 1.20 s | 0.68 s | only three replies, and the test sends them on a detour |
| Greetings and short statements | 1.41 s | 0.90 s | the twin waits on purpose, because more often follows |

### In the browser

The same 30 replies played into the real page, with every answer played to the end:

| | Result |
|---|---:|
| All replies, median | 0.67 s |
| Complete questions, median | 0.50 s |
| Pauses in video or sound | 0 |
| Skipped frames | 1 |
| Replies that got through | 28 of 30 |

Delay in the microphone and speakers is not included.

### In Google Meet (local rehearsal)

| Language | Fast replies off | Fast replies on |
|---|---:|---:|
| Swedish, 5 questions, median | 0.88 s | 0.47–0.51 s |
| English, 6 questions, median | not measured | 0.79 s |

There were no freezes. Answers here often open with a short reaction, so the times are not directly comparable with the app.

### What was changed

| Change | What it does | Switch |
|---|---|---|
| Streaming speech to text | Each pass checks the previous text in one step and only writes what is new. | `TWIN_STROM` |
| Reading ahead | The brain reads memories and context while you speak, block by block. | `TWIN_FORLAS` |
| Answer and voice in advance | The answer starts from what has been heard so far, and is dropped if the question changes. | `TWIN_FORE` |
| Faster end of turn | Complete questions end after 96 ms of silence. Greetings get 600 ms. | `TWIN_SNABB` |
| Earlier face | The first frames need only 0.44 s of sound. | `AF_FORSTA_ALLA` |
| Speech starts in the frame on screen | Queued listening frames are dropped instead of played out. | none |
| The brain makes room for the voice | It rests for up to 0.4 s while the voice makes its first sound. | `TWIN_HALL_MS` |
| Dropped answers stop at once | The engine notices after 5 ms instead of 50. | none |

Tried and rejected: higher GPU priority for the brain (slower), the brain inside the voice process (no difference), more
frequent speech-to-text passes (no difference) and letting the voice keep free GPU memory (no gain). Every run is listed in the
[measurement report](research/snabba-svar-2026-12-10.md) (in Swedish).

## Safety and privacy

- **Nothing is done in advance.** An answer prepared while you speak cannot save anything or use a tool until it is actually
  used. This was tested on a copy of the database, and all 11 cases passed.
- **Everything stays at home.** Photos, video, voice samples, memories and conversations are in folders that git ignores:
  `twin/private/`, `twin/voice/ljud|samtal|prov/` and `brain/data/`.
- **Access rules are in the code, not in the model.** Children never see private memories. The twin has no tools in Meet or on
  WhatsApp.
- The children's voices are never saved, and family photos are used only for face recognition.

## Running it

You need Windows 11, an RTX 5090 (the twin uses about 30.6 of 32 GB of GPU memory) and plenty of RAM. The models, the built
engine and Robin's own data are not in the repository, so it cannot be cloned and started as is.

```powershell
.\start_tvillingen.ps1            # start whatever is not running
.\start_tvillingen.ps1 -Status    # show the status
.\start_tvillingen.ps1 -Stoppa    # stop everything except Home Assistant
```

Then open <http://127.0.0.1:8790>. The app warms up for about a minute. Its status is at <http://127.0.0.1:8790/halsa>.

| To | Do this |
|---|---|
| turn off all fast replies | set `$env:TWIN_SNABBA_SVAR = '0'` before starting |
| turn off one part | for example `$env:TWIN_FORE = '0'` |
| use the backup brain (Q8_0 in llama.cpp) | `.\start_tvillingen.ps1 -Hjarna llama` |
| teach the speech-to-text more words | edit `brain/data/tolk_ord.txt` (words and names) and `tolk_namn.txt` (one name per line) |

Stop the twin before changing a switch, because the start script leaves running services alone.

## What is in the repository

The code comments and most other documents are in Swedish.

| Folder | Contents |
|---|---|
| [brain](brain) | The brain: memory, tools, persona and start script. Our engine changes are in [brain/tensorfold](brain/tensorfold) |
| [twin/app](twin/app) | The web app and the conversation logic |
| [twin/asr](twin/asr) | The streaming Swedish speech-to-text |
| [twin/voice](twin/voice), [twin/avatarforcing](twin/avatarforcing), [twin/gpu](twin/gpu) | The voice, the face and their shared process |
| [twin/turslut_sv](twin/turslut_sv) | Training and measuring turn detection in Swedish |
| [twin/meet](twin/meet) | The twin as a participant in Google Meet |
| [twin/whatsapp](twin/whatsapp) | The twin on WhatsApp |
| [twin/llf](twin/llf) | Recording station for Live Link Face |
| [twin/eval](twin/eval) | Measurements of the voice, the movements and the whole chain |
| [research](research) | Dated investigations and results |
| [docs](docs) | The figures on this page, drawn by `make_diagrams.py` |
| `twin/demo`, `twin/ditto`, `twin/gaussian`, `twin/metahuman` | Earlier attempts at the face |

[HANDOVER.md](HANDOVER.md) holds the history, the requirements and the working rules.

## Known limitations

- Only complete questions are under the 0.5 s goal so far.
- The twin cuts in too early in about one reply in eight, both before and after the optimisation. It mostly happens with short
  statements and replies with a pause in the middle.
- The streaming speech-to-text sometimes mishears short or unclear words.
- The greeting at the start plays as sound without lip movement.
- If two memories contradict each other, the answer can switch between them.
- GPU memory is almost full, so other heavy programs on the card make replies slower.

## Licences

[TensorFold](https://github.com/ashhart/TensorFold) and VoxCPM2 are Apache 2.0, llama.cpp is MIT and Smart Turn is BSD-2.
**Avatar Forcing is CC BY-NC 4.0 and may not be used commercially.**
