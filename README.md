# Robin: a digital twin of a real person, built at home to see how close we can get

https://github.com/user-attachments/assets/e23a889e-dd02-4e83-91fd-fed6d8318194

*The twin explains how it works, live. Sam, the host, is an AI too, with a made-up voice and questions recorded in advance.
The panel on the right shows each part of the system with its measured time. [Watch it in 1080p](docs/twin-demo.mp4) or
[see how it was made](docs/demo-script.md).*

Open a browser, say something, and Robin answers, with Robin's face, Robin's voice and Robin's memories. Except that it is
not Robin. It is an AI, and the ears, the brain, the voice and the face all run on **one graphics card at home**. Nothing is
sent to a cloud model.

**On this page:** [Why this exists](#why-this-exists) · [What it can do](#what-it-can-do) · [How a conversation works](#how-a-conversation-works) · [The architecture](#the-architecture) · [Where we have optimised](#where-we-have-optimised) · [What we learned about the risks](#what-we-learned-about-the-risks) · [What is next](#what-is-next) · [Privacy](#privacy-and-safety) · [Running it](#running-it)

## Why this exists

This is a **demonstration and research project, not a product.** It has one question at its core:

> How close can a model running on ordinary hardware get to *mirroring a specific, real person*, in how he looks, sounds,
> remembers and talks?

Robin is both the builder and the subject. Every photo, voice sample and memory comes from him, with his consent, and the
twin is only ever used with people who know it is an AI.

We build it for two reasons:

1. **To understand the possibilities.** A twin that answers in under a second, in your own voice and with your own memories,
   could talk with your children while you travel, sit in a meeting you cannot attend, or keep a part of a person available
   for the people who need it. We want to know what actually works, measured, not what a demo video suggests.
2. **To understand the risks.** If one person can build this at home in under two weeks, then convincing copies of real people are
   no longer a research problem. We want to see first-hand where the line goes: what makes a copy feel real, what gives it
   away, which safeguards hold, and what it means to have a digital presence that can speak for you.

Everything here, including the failures, is published so that others can see the state of the art as it really is.

### What it is not

- **Not a way to impersonate someone.** The twin presents itself as an AI. In Google Meet it joins as "Robin (AI)", and its
  persona tells it to say plainly that it is the twin and not Robin, whenever anyone asks.
- **Not a copy of anyone else.** The only real person it imitates is Robin. Other voices in the demos are synthetic.
- **Not ready to run for you.** The models trained on Robin, his data and the built engine are not in the repository.

## What it can do

- **Talk in real time**, in Swedish, English and German, with the first sound in about half a second.
- **Look and sound like Robin.** The face is drawn frame by frame to match the voice. The voice is trained on his speech.
- **Remember.** Memories are layered: shared with the family, about one person, or private to Robin.
- **Know who it is talking to**, from the face and the voice, and change its tone and rules for a child, an adult or a stranger.
- **Do things.** Shopping lists, reminders, lights and other home control, and help with homework on a shared whiteboard.
- **Join other channels.** A Google Meet call as a guest, and WhatsApp messages and voice notes.

## The hard part: the silence

Getting an answer is easy. Getting it *quickly enough to feel like a conversation* is not.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/silence-dark.svg">
  <img alt="The silence before the twin answers: 1.27 seconds before the optimisation, 0.55 seconds now." src="docs/silence-light.svg">
</picture>

The gaps are medians drawn to scale. The waveforms are only illustrations.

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
| Persona, memory, skills and tools | Python and SQLite | in the app | [robin_brain](brain/robin_brain) |
| Brain | Qwen 3.5 9B, 5 bits per weight (FITQ), in TensorFold 1.4.2 with our changes | 1234 | [brain/tensorfold](brain/tensorfold) |
| Memory search | bge-m3 and a reranker | 8799 | [reranker_server.py](brain/reranker_server.py) |
| Voice | VoxCPM2 with a LoRA trained on Robin's voice | 8797 | [twin/voice](twin/voice) |
| Face | Avatar Forcing, five frames per block, with CUDA graphs and TensorRT; upscaled by Real-ESRGAN or NVIDIA's ULTRA | 8794 | [twin/avatarforcing](twin/avatarforcing) |
| Shared GPU process and its watchdog | PyTorch, one CUDA stream per part | – | [twin/gpu](twin/gpu) |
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
| **Face** | CUDA graphs, a TensorRT image decoder, and five frames per block instead of ten, with the model retrained for it. | Image decoder 24 → 8.8 ms. The mouth starts 0.4 s earlier |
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

## What we learned about the risks

Building a convincing copy of a real person taught us as much about the risks as about the technology.

- **Speed is what makes it feel human.** At 1.3 s of silence the twin felt like a machine you take turns with. At about
  0.5 s it starts to feel like a conversation. In our experience the silence, more than image quality, decides whether it
  feels like talking to a recording or to a person.
- **The cost is low.** One consumer graphics card, open models, and less than two weeks from the first commit to the video
  above. Anyone thinking about deepfakes should assume that a talking, remembering copy of a real person is already within
  reach of one motivated individual.
- **What still gives it away:** short or unclear words are misheard, it sometimes cuts in too early, the face has a limited set
  of expressions, and it can state a memory with more confidence than it deserves. These gaps are shrinking.
- **Rules must live in code, not in the model.** A model can be talked into anything. Who may see which memory, which tools a
  channel has, and that a draft may never act, are all enforced by the program around it.
- **Honesty has to be designed in.** The twin says it is an AI when asked, joins calls under a name that says so, and uses a
  separate public persona with no family details when it talks to strangers.
- **A digital presence keeps what it hears.** Something said once can come back later, out of context. Being able to see,
  correct and make the twin forget what it knows matters as much as what it can say.

## What is next

**The goal is under 0.5 s for every kind of reply.** Complete questions are there in the median. The rest are not. The gains
below are estimates until they have been measured.

| Next step | Why | Possible gain |
|---|---|---|
| **1. Better turn taking in Swedish** | Short statements wait 0.6 s on purpose, and the twin still cuts in too early in about one reply in eight. A better judge of "finished or just pausing?" would improve both. | Largest for short replies, not estimated |
| **2. Draw the face in advance** | It takes about 0.16 s from the voice's first sound until you hear it. The first frames could be ready before your turn ends. | About 0.07 s, mostly on replies that are already fast |
| **3. A sharper face for free** | NVIDIA's ULTRA upscaling gives more detail in hair and skin without the old upscaler's stripes, but it costs 0.09 s, mostly because it keeps the card busy while the twin listens. | 0.09 s, then it can be the default |
| **4. A richer face** | Training on recordings from an iPhone with [Live Link Face](twin/llf), for more expressions and natural movement. | Realism rather than speed |
| **5. Less crowding on the graphics card** | The brain drops from 250 to 61 tokens/s while the voice is speaking. | Steadier long answers rather than a faster start |
| **6. Follow TensorFold** | [A script](brain/tensorfold/bevaka.py) checks for new versions and whether our changes still fit on top. | Depends on what they release |

### Known problems

- The process shared by the ears, voice and face froze three times. The likely cause, found on 11 December 2026: all three
  recorded their CUDA graphs on PyTorch's one shared capture stream, so they shared one cuBLAS workspace, and two graphs
  replayed at the same time could wait on each other forever. Each part now records on a capture stream of its own. 26
  replies in a row have run without a freeze since; the [watchdog](twin/gpu/vakt.py) stays in case it comes back.
- Anything else drawing on the graphics card slows the whole chain. On 11 December 2026, 30 hidden browser windows left
  behind by a screenshot script halved the brain's writing speed during replies. [The whole-chain test](twin/eval/hel_kedja.py)
  now warns before measuring if the card is already busy.
- The twin can pick up an old conversation as if it were still going on, and answer something you never asked.
- Short or unclear words, and some names, are misheard.
- If two memories contradict each other, the answer can switch between them.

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
  The public persona never mentions family, places or dates.

## Running it

You need Windows 11, an RTX 5090 and plenty of RAM. The models, the built engine and Robin's own data are not in the
repository, so it cannot be cloned and started as is. The code is here to read, learn from and adapt.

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

Every folder has a README in English. Code comments, identifiers and the twin's own prompts are in Swedish, because the twin
speaks Swedish.

| Folder | Contents |
|---|---|
| [brain](brain) | Memory, tools, skills, persona and the brain's start script. Our engine changes are in [brain/tensorfold](brain/tensorfold) |
| [twin/app](twin/app) | The web app and the conversation logic |
| [twin/asr](twin/asr), [twin/voice](twin/voice), [twin/avatarforcing](twin/avatarforcing) | The ears, the voice and the face |
| [twin/gpu](twin/gpu) | The process they share, and its watchdog |
| [twin/turslut_sv](twin/turslut_sv) | Training and measuring turn detection in Swedish |
| [twin/meet](twin/meet), [twin/whatsapp](twin/whatsapp) | The twin in Google Meet and on WhatsApp |
| [twin/llf](twin/llf) | Recording station for Live Link Face |
| [twin/eval](twin/eval) | Measurements of the voice, the movements and the whole chain |
| [docs](docs) | The figures on this page, drawn by `make_diagrams.py` |
| [twin](twin), [twin/demo](twin/demo), [twin/gaussian](twin/gaussian), `twin/ditto`, `twin/metahuman` | Earlier attempts at the face, kept for what they taught us |

## Licences

[TensorFold](https://github.com/ashhart/TensorFold) and VoxCPM2 are Apache 2.0, llama.cpp is MIT and Smart Turn is BSD-2.
**Avatar Forcing is CC BY-NC 4.0 and may not be used commercially.**
