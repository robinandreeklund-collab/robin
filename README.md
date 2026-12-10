# Robin: a digital twin that answers before the silence gets awkward

https://github.com/user-attachments/assets/e23a889e-dd02-4e83-91fd-fed6d8318194

*The twin explains how it works, live. Sam, the host, is an AI too, with questions recorded in advance. The brain on the right
shows each part of the system with its measured time. [Watch it in 1080p](docs/twin-demo.mp4) or [see how it was made](docs/demo-script.md).*

Open a browser, say something, and Robin answers: with Robin's face, Robin's voice and Robin's memories. Except that it is
an AI, and the ears, the brain, the voice and the face all run on **one graphics card at home**.

The hard part is not getting an answer. It is getting it *quickly enough to feel like a conversation*.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/silence-dark.svg">
  <img alt="The silence before the twin answers: 1.27 seconds before the optimisation, 0.55 seconds now." src="docs/silence-light.svg">
</picture>

The gaps are medians drawn to scale. The waveforms are only illustrations.

**On this page:** [How a conversation works](#how-a-conversation-works) · [The architecture](#the-architecture) · [Where we have optimised](#where-we-have-optimised) · [What we optimise next](#what-we-optimise-next) · [Privacy](#privacy-and-safety) · [Running it](#running-it)

## How a conversation works

Most voice assistants are a relay race: listen, *then* think, *then* speak. The twin does the steps on top of each other. While
you are still talking, it is already reading up on the topic, drafting an answer and preparing the first phrase.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <img alt="Your voice goes through Hear, Wait for you, Think, Speak and Show, and comes back as video and sound. While you are still speaking, the brain and the voice already prepare an answer." src="docs/how-it-works-light.svg">
</picture>

This is what a reply looks like from the inside. The times are medians, counted from your last word:

| Time | What happens |
|---:|---|
| while you talk | The ears write down your words as they come. The face listens and moves with you. The brain reads the background it will need. |
| −0.09 s | The brain starts on the answer that is finally used. Earlier drafts, based on half the question, have been thrown away. |
| 0.26 s | The first phrase is written, and the voice starts on it. |
| 0.27 s | The twin is sure that you have finished. Only now may it save anything or use a tool. |
| 0.39 s | The voice has its first sound, and the face starts drawing the lips to match. |
| **0.55 s** | **You hear the answer.** The rest is written, spoken and drawn while it plays. |

## The architecture

One program, **the app**, conducts everything. The other services each do one thing and never talk to each other, so any of
them can be replaced, restarted or measured on its own. That is how we could swap the brain's engine and speed up the voice
on the same day.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <img alt="You connect to the app. The app calls speech-to-text, voice and face in one shared process on the graphics card, the brain and memory search in separate processes on the same card, and recognition, the memory database and home control on the processor." src="docs/architecture-light.svg">
</picture>

Three decisions shape the design:

1. **Ears, voice and face share a process.** Windows makes separate programs take turns on the graphics card. Inside one
   process they can run at the same time, and the most urgent work goes first.
2. **The brain gives way.** It writes much faster than anyone speaks, so it has the lowest priority on the card and rests for up
   to 0.4 s while the voice makes its first sound.
3. **Drafts are harmless.** An answer prepared in advance cannot save a memory or switch off a lamp. It gets that right only
   when your turn is over and the draft is used.

<details>
<summary><b>Every part, with model, port and code</b></summary>

| Part | Model or technology | Port | Code |
|---|---|---:|---|
| App and conversation logic | Python and a web page without a framework | 8790 | [twin/app](twin/app) |
| Speech to text, Swedish | KB-Whisper large in our own streaming engine | 8796 | [twin/asr](twin/asr) |
| Speech to text, other languages | Whisper large-v3-turbo | in the app | [twin/app](twin/app) |
| Turn detection | Silero VAD, Smart Turn and text rules | in the app | [lyssna.py](twin/app/lyssna.py) |
| Persona, memory and tools | Python and SQLite | in the app | [robin_brain](brain/robin_brain) |
| Brain | Qwen 3.5 9B, 5 bits per weight (FITQ), in TensorFold 1.4.2 with our changes | 1234 | [brain/tensorfold](brain/tensorfold) |
| Memory search | bge-m3 and a reranker | 8799 | [reranker_server.py](brain/reranker_server.py) |
| Voice | VoxCPM2 with a LoRA trained on Robin's voice | 8797 | [twin/voice](twin/voice) |
| Face | Avatar Forcing with CUDA graphs and TensorRT | 8794 | [twin/avatarforcing](twin/avatarforcing) |
| Face and speaker recognition | local, on the processor | 8792 | [twin/voice](twin/voice) |
| Home control | Home Assistant in WSL | 8123 | [hemmet.py](brain/robin_brain/hemmet.py) |

</details>

## Where we have optimised

The biggest win was not a faster model. It was to stop waiting.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/timeline-dark.svg">
  <img alt="Timeline. Before: the twin is heard 1.27 s after your last word. Now: 0.55 s, because thinking starts 0.09 s before the last word." src="docs/timeline-light.svg">
</picture>

| | Before | Now |
|---|---:|---:|
| All replies, median | 1.27 s | **0.55 s** |
| Complete questions | 1.27 s | **0.43 s** |
| Home commands (only three replies) | 1.20 s | 0.64 s |
| Greetings, short statements and other requests | 1.44 s | 0.77 s |
| Answered in under 0.5 s | 0% | 43% |
| Audio dropouts | 0 | 0 |

The same 23 recorded replies from Robin, played through the whole chain in real time on 10 December 2026. "Now" is three runs
together.

### Part by part

| Part | What we did | Effect |
|---|---|---|
| **Turn taking** | Complete questions end after 96 ms of silence. Greetings still get 600 ms, because more often follows. | Knows you have finished after 0.27 s instead of 0.59 |
| **Ears** | Our own streaming engine checks the previous text in one step and writes only what is new. | Text while you speak, which makes drafts possible |
| **Brain: head start** | Reads the background in advance, drafts the answer and drops it within 5 ms if your words change. | Starts 0.09 s *before* your last word instead of 0.59 s after |
| **Brain: engine** | Our own decoder for short steps, reused calculations and 5-bit weights in [TensorFold](brain/tensorfold). | [16–27% faster than stock TensorFold](#against-stock-tensorfold). 3 GB less memory than 8-bit |
| **Voice** | The voice prompt is saved instead of recalculated, and each piece of sound runs as ready-made CUDA graphs. | First sound 93 → 38 ms with everything running |
| **Face** | CUDA graphs, a TensorRT image decoder, and a first block that needs only 0.44 s of sound. | Image decoder 24 → 8.8 ms |
| **Playback** | Speech starts in the frame already on screen, instead of after the queued listening frames. | Within two frames of the picture on screen, and no queue to wait for |

### Against stock TensorFold

The brain runs in TensorFold 1.4.2 with our changes. This is the same version with and without them, on the same model and the
same RTX 5090. Generation is 16–27% faster, and all 360 answers we compared were identical, word for word.

<img alt="Bar chart, TensorFold 1.4.2 with stock kernels against the same version with our changes. Tokens per second: 131 to 167 on long prompts without drafting, 185 to 216 with drafting, 215 to 250 on short prompts with drafting. Time to first token on long prompts: 186 to 172 ms without drafting, 249 to 179 ms with drafting." src="docs/tensorfold-comparison.png" width="800">

- **Most of the speed comes from our decoder for 1–8 rows**, about 12%. Reusing rotated input adds about 4%.
- **The faster first token comes from the server, not the kernels.** It stays when all three kernel changes are switched off.
- **Splitting the work for the card's 170 units gave nothing measurable** in this test.

Stock 1.4.2 cannot load this model, so we added loading support to it and left its kernels and server untouched. The brain had
the card to itself during the test, with the voice and face idle. Our changes are in [brain/tensorfold](brain/tensorfold).

### What did not work

Dead ends are results too. These were measured and dropped:

- **The brain inside the voice process.** The brain wrote almost three times as fast while the voice was speaking, but answers
  were heard 0.03 s *later*, and in one run the whole process froze.
- **Higher graphics priority for the brain.** The whole chain became slower. This was measured with the previous voice.
- **More frequent speech-to-text passes**, and **letting the voice keep free graphics memory**. No gain.
- **Overlapping kernel launches in the engine.** No measurable gain for this model, and a risk at every upgrade.

## What we optimise next

**The goal is under 0.5 s for every kind of reply.** Complete questions are there in the median. The rest are not. This is where we look next,
with the largest remaining waits first. The gains are estimates until they have been measured.

| Next step | Why | Possible gain |
|---|---|---|
| **1. Better turn taking in Swedish** | Short statements wait 0.6 s on purpose, and the twin still cuts in too early in about one reply in eight. A better judge of "finished or just pausing?" would improve both. | Largest for short replies, not estimated |
| **2. Draw the face in advance** | It takes about 0.16 s from the voice's first sound until you hear it. The first frames could be ready before your turn ends. | About 0.07 s, mostly on replies that are already fast |
| **3. A face model with shorter blocks** | The face is drawn ten frames at a time. Five would need less sound before it can start, but the model must be retrained. | Not estimated |
| **4. The last milliseconds of the voice** | Most of the gain is already taken. | About 0.02 s |
| **5. Less crowding on the graphics card** | The brain drops from 250 to 61 tokens/s while the voice is speaking. Sharing a process solved that, so the freeze is worth understanding. | Steadier long answers rather than a faster start |
| **6. Follow TensorFold** | [A script](brain/tensorfold/bevaka.py) checks for new versions and whether our changes still fit on top. | Depends on what they release |

Speed is not everything. These also need fixing:

- The process shared by the ears, voice and face has frozen twice: once with the brain inside it, and once during a normal
  start. The cause is not known yet. A restart fixes it.
- The twin can pick up an old conversation as if it were still going on, and answer something you never asked.
- Short or unclear words, and some names, are misheard.
- The greeting at the start plays without lip movement.
- If two memories contradict each other, the answer can switch between them.

<details>
<summary><b>Measurements in the browser and in Google Meet</b></summary>

Made earlier on 10 December, before the faster voice.

| In the browser, 30 replies played into the real page | Result |
|---|---:|
| All replies, median | 0.67 s |
| Complete questions, median | 0.50 s |
| Pauses in video or sound | 0 |
| Skipped frames | 1 |
| Replies that got through | 28 of 30 |

| Google Meet, local rehearsal | Fast replies off | Fast replies on |
|---|---:|---:|
| Swedish, 5 questions, median | 0.88 s | 0.47–0.51 s |
| English, 6 questions, median | not measured | 0.79 s |

Delay in the microphone and speakers is not included. Answers in Meet often open with a short reaction, so those times are not
directly comparable with the app.

</details>

## Privacy and safety

- **The models run at home.** Photos, video, voice samples, memories and conversations are in folders that git ignores:
  `twin/private/`, `twin/voice/ljud|samtal|prov/` and `brain/data/`. The demo video above is the exception, and Robin approved it.
- **Some things do leave the house.** A conversation in Google Meet or on WhatsApp passes through that service, and some home
  commands are sent to Google as text.
- **Nothing is done in advance.** Drafts that try to save something or use a tool were tested on a copy of the database, and all
  11 cases passed.
- **Access rules are in the code, not in the model.** Children never see private memories. The twin has no tools in Meet or on
  WhatsApp.
- **The family is protected.** The children's voices are never saved, and family photos are used only for face recognition.

## Running it

You need Windows 11, an RTX 5090 and plenty of RAM. The models, the built engine and Robin's own data are not in the
repository, so it cannot be cloned and started as is.

```powershell
.\start_tvillingen.ps1            # start whatever is not running
.\start_tvillingen.ps1 -Status    # show the status
.\start_tvillingen.ps1 -Stoppa    # stop everything except Home Assistant
```

Then open <http://127.0.0.1:8790>. The app warms up for about a minute. Its status is at <http://127.0.0.1:8790/halsa>.

<details>
<summary><b>Switches</b></summary>

Stop the twin before changing a switch, because the start script leaves running services alone.

| To | Do this before starting |
|---|---|
| turn off all conversation shortcuts below | `$env:TWIN_SNABBA_SVAR = '0'` |
| turn off streaming speech to text | `$env:TWIN_STROM = '0'` |
| turn off reading ahead | `$env:TWIN_FORLAS = '0'` |
| turn off drafts | `$env:TWIN_FORE = '0'` |
| turn off the faster end of turn | `$env:TWIN_SNABB = '0'` |
| use the previous voice path | `$env:VOX_SNABB = '0'` |
| use the previous engine (TensorFold 1.3.10) | `$env:TWIN_FITQ_INST = 'inst'` |
| use the backup brain (8-bit in llama.cpp) | start with `-Hjarna llama` |
| teach the speech-to-text more words | edit `brain/data/tolk_ord.txt` (words and names) and `tolk_namn.txt` (one name per line) |

</details>

## Finding your way around

The code comments and most other documents are in Swedish.

| Folder | Contents |
|---|---|
| [brain](brain) | Memory, tools, persona and start script. Our engine changes are in [brain/tensorfold](brain/tensorfold) |
| [twin/app](twin/app) | The web app and the conversation logic |
| [twin/asr](twin/asr), [twin/voice](twin/voice), [twin/avatarforcing](twin/avatarforcing) | The ears, the voice and the face |
| [twin/gpu](twin/gpu) | The process they share |
| [twin/turslut_sv](twin/turslut_sv) | Training and measuring turn detection in Swedish |
| [twin/meet](twin/meet), [twin/whatsapp](twin/whatsapp) | The twin in Google Meet and on WhatsApp |
| [twin/llf](twin/llf) | Recording station for Live Link Face |
| [twin/eval](twin/eval) | Measurements of the voice, the movements and the whole chain |
| [docs](docs) | The figures on this page, drawn by `make_diagrams.py` |
| `twin/demo`, `twin/ditto`, `twin/gaussian`, `twin/metahuman` | Earlier attempts at the face |

## Licences

[TensorFold](https://github.com/ashhart/TensorFold) and VoxCPM2 are Apache 2.0, llama.cpp is MIT and Smart Turn is BSD-2.
**Avatar Forcing is CC BY-NC 4.0 and may not be used commercially.**
