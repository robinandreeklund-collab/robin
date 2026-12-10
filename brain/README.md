# The brain: language model, memory, persona, skills and tools

This folder holds everything the twin thinks with: the start script for the language model, and the Python package
[robin_brain](robin_brain) that builds each prompt, searches the memory, picks a skill and runs the tools.

## How it fits the system

The web app ([twin/app](../twin/app)) imports `robin_brain` and calls three local services:

| Service | What | Address | Started by |
|---|---|---|---|
| Language model | Qwen 3.5 9B, 5 bits per weight (FITQ), in TensorFold 1.4.2 with [our changes](tensorfold) | `127.0.0.1:1234`, model name `robin-hjarna` | [hjarnan.ps1](hjarnan.ps1) |
| Memory search | fine-tuned bge-m3 embeddings and the bge-reranker-v2-m3 cross-encoder | `127.0.0.1:8799` | [reranker_server.py](reranker_server.py) |
| Home control | Home Assistant in WSL | `localhost:8123` | outside this repo |

The server speaks the OpenAI chat API, so the code does not care which engine is behind it. The backup engine is the same
model in 8-bit (Q8_0) in llama.cpp's `llama-server`, on the same port and under the same name.

Everything the twin saves (memories, shopping list, reminders, conversations) is in `data/tvilling.db` (SQLite). The whole
`data/` folder is gitignored.

## Running it

Normally the top-level [start_tvillingen.ps1](../start_tvillingen.ps1) starts the brain together with everything else. To run
the brain on its own:

```powershell
.\brain\hjarnan.ps1                 # start the brain if it is not running (FITQ in TensorFold by default)
.\brain\hjarnan.ps1 -Motor llama    # the backup: Q8_0 in llama.cpp
.\brain\hjarnan.ps1 -Stoppa         # stop both engines
```

`-Motor` (engine) defaults to `$env:TWIN_HJARNA`, and otherwise to `fitq`. `$env:TWIN_FITQ_INST = 'inst'` starts the previous
engine (TensorFold 1.3.10). The binaries and models are outside the repository, under `%LOCALAPPDATA%\Tvillingen`.

The memory service runs in the voice's Python environment, because the brain's environment has no PyTorch:

```powershell
twin\voice\.venv\Scripts\python.exe brain\reranker_server.py
```

To chat with the brain in a terminal, without face or voice:

```powershell
cd brain
powershell -ExecutionPolicy Bypass -File setup.ps1          # Python environment, and the backup model files via LM Studio
.venv\Scripts\python.exe chat.py                             # talk as Robin
.venv\Scripts\python.exe chat.py --vem <name> --visa-verktyg # talk as someone else (vem = who), and show tool calls
```

Always use `127.0.0.1`, not `localhost`. On Windows, `localhost` tries IPv6 first, and every call then waited about 2 s
(measured 2026-11-30).

## The engine settings

These are set in [hjarnan.ps1](hjarnan.ps1). The measurements were recorded on 10 December 2026 on the RTX 5090.

| Setting | Why |
|---|---|
| FITQ, 5.0 bits per weight | Our own conversion (2026-12-09), 6.95 GB, KL divergence 0.0035 against bf16. About 220–240 tokens/s with drafting against 156 for Q8_0 in llama.cpp, prompt reading 0.29 s against 0.44 s for 4,800 tokens, and about 3 GB less graphics memory. |
| `--drafter` with depth 1 | The model's own MTP layer guesses one token ahead and the main model checks it. Same answers, about 20% faster. Depth 2–3 cost more than they gave in Swedish. |
| `--prompt-cache-gib 6`, `TF_QWEN_REQUEST_STARTS=1` | The whole fixed system prompt (about 6,800 tokens) is reused. With 2 GiB, saved states were thrown out from the fourth question on: time to first token 0.30 → 0.22 s. |
| `TF_CUT_REPLY=0`, `TF_CUT_MIN=256` | No state is saved at the end of the question, which changes every time anyway. Time to first token 0.26 → 0.18 s. |
| `--spill-gib 0` | No prompt states on disk. Without it TensorFold saved up to 32 GB there, with no faster answers. |
| `--embedding-residency host` | The token table (2.0 GB) lives in normal RAM: 11.2 → 9.3 GiB on the card, same answers and same speed. |
| `--vision` | The brain sees the camera image. Camera JPEGs are decoded with libjpeg-turbo. |
| `--context 12288 --parallel 2` | Two slots: the conversation, and background work or a draft answer. |
| `TF_CUT_TEXT='</bakgrund'` | Only with `TWIN_FORLAS=1`: the engine saves a state before each background block, so reading ahead ([forlas.py](robin_brain/forlas.py)) can continue from there. |
| graphics priority `idle` | The brain writes far faster than anyone speaks, so it waits when the voice and face need the card. |

## Memory search

Before each reply, [hamtning.py](robin_brain/hamtning.py) makes one embedding of what was said and weighs meaning, exact
words, people and places, recency, certainty and how often a memory has been needed. The reranker then sorts the top 10
candidates. No language model is called. Measured on 3 December 2026:

| | Recall at 1 | Recall at 5 |
|---|---:|---:|
| bge-m3 alone | 0.648 | 0.851 |
| with the reranker, 10 candidates | 0.724 | 0.890 |
| with the reranker, 30 candidates | 0.721 | 0.896 |

Both models are fine-tuned on Robin's own memories (2026-12-05, [minnessok](minnessok)). The fine-tuned weights are in
`data/modeller/` and are gitignored, because they contain the family's memories. Without them the service uses the base
models. On the graphics card, 10 candidates take 9 ms and the query embedding 10 ms (2026-12-06). If the service does not
answer, the brain falls back to plain bge-m3. The vectors in the database must be made with the same model as the queries;
[minnessok/omindexera.py](minnessok/omindexera.py) rebuilds them.

## Persona and skills

| File | Used when |
|---|---|
| `data/persona.md` | Normally. The real persona, gitignored because it names family and friends. |
| [persona.md](persona.md) | A template, used only if `data/persona.md` is missing. |
| [persona_publik.md](persona_publik.md) | With strangers (`vem=publik`: Google Meet, public demos). No names, places or dates. |
| [persona_demo.md](persona_demo.md) | With the demo memory (`TWIN_DEMO_MINNE`). Says who the twin is, but not how it is built: that comes from memory. |

A skill describes how Robin acts in one kind of situation, and in which mood. Each is a folder with a `SKILL.md`: a header
with name, description, trigger words, mood and who it is for, then instructions in Robin's own voice. Before each reply at
most one skill is chosen, by trigger word or by meaning. Its text goes into the prompt and its mood steers the voice. See
[skills.py](robin_brain/skills.py).

| Skill | Situation | Mood | For |
|---|---|---|---|
| [beratta](skills/beratta) | Telling a story | storytelling | everyone |
| [bestamd](skills/bestamd) | Setting limits | firm | children |
| [busig](skills/busig) | Playing and joking | playful | everyone |
| [gratulera](skills/gratulera) | Celebrating | happy | everyone |
| [jobbprat](skills/jobbprat) | Work talk | neutral | Robin |
| [laggdags](skills/laggdags) | Bedtime | calm | children |
| [laxhjalp](skills/laxhjalp) | Homework | neutral | children |
| [laxhjalp_matte](skills/laxhjalp_matte) | Maths homework (the answers are computed in code, [matte.py](robin_brain/matte.py)) | calm | everyone |
| [peppa](skills/peppa) | Encouraging | happy | everyone |
| [senior_utvecklare](skills/senior_utvecklare) | Senior developer | neutral | everyone |
| [trosta](skills/trosta) | Comforting | calm | everyone |

These are starting versions. The training room writes improved versions to `brain/data/skills/` (gitignored), and those win
over a starting version with the same name.

## Tools and access rules

The tools are in [tools.py](robin_brain/tools.py): shopping list, reminders, remembering, changing and forgetting memories,
children's school timetables, home control, a drawing board, gestures and a training mode.

**Access rules are in the code, not in the model.** A tool the listener may not use is never sent to the model, and the
arguments are checked again when the tool runs.

- **Memory has three layers:** `familj` (family: everyone), `person` (the person it is about, and Robin) and `privat` (private:
  only Robin). A child never sees private memories or other people's personal ones. When Robin saved a private surprise
  trip and a child later asked about trips, the twin knew nothing (tested 2026-11-30).
- **Children get a smaller tool set.** No training mode and no voice-sample tools.
- **Home control** ([hemmet.py](robin_brain/hemmet.py)) controls devices in Home Assistant directly and answers from the state
  Home Assistant reports afterwards. Devices not in Home Assistant get a text command to Google Assistant instead. The twin
  never unlocks a door or turns off an alarm. Children may only control lights, media, fans, the vacuum cleaner and scenes.
  Sensitive actions (locking, heating, opening a gate or blind, arming an alarm) need confirmation first. The token is in
  `data/ha_token.txt`.
- **Strangers** go through a privacy guard ([vakt.py](robin_brain/vakt.py)): prompt injection gets a fixed reply without the
  model, questions probing for private details are declined, and every sentence is checked for names, places and contact
  details before it reaches the voice. The twin has no tools in Meet or on WhatsApp.

## The code

| File | What |
|---|---|
| [twin.py](robin_brain/twin.py) | Builds the prompt (persona, date, who is talking, background, memories), streams the answer and runs the tools |
| [config.py](robin_brain/config.py) | Addresses, model names and sampling settings. Everything can be changed with environment variables |
| [memory.py](robin_brain/memory.py), [hamtning.py](robin_brain/hamtning.py) | Fact memory with layers, validity periods and sources, and the search before each reply |
| [bakgrund.py](robin_brain/bakgrund.py), [komprimering.py](robin_brain/komprimering.py) | Turning conversations into memories, in the background when it has been quiet for a while |
| [somn.py](robin_brain/somn.py) | Nightly clean-up of memory: duplicates, contradictions, a diary and fading of unused opinions |
| [entiteter.py](robin_brain/entiteter.py), [episoder.py](robin_brain/episoder.py) | People, pets and places with nicknames, and what each conversation was about |
| [forlas.py](robin_brain/forlas.py) | Reading the background while the person is still talking (`TWIN_FORLAS=1`, FITQ engine only) |
| [skills.py](robin_brain/skills.py), [stamning.py](robin_brain/stamning.py) | Skills, and a simple mood that carries over between conversations |
| [tools.py](robin_brain/tools.py), [hemmet.py](robin_brain/hemmet.py), [schema.py](robin_brain/schema.py) | Tools, home control and school timetables |
| [vakt.py](robin_brain/vakt.py) | The privacy guard for strangers |
| [traning.py](robin_brain/traning.py), [intervju.py](robin_brain/intervju.py), [likhet.py](robin_brain/likhet.py) | The training room, the interview mode and a test of how much the twin resembles Robin |
| [tid.py](robin_brain/tid.py), [nu.py](robin_brain/nu.py) | Time and date, Swedish holidays, and what the camera sees right now |
| [chat.py](chat.py) | Terminal chat for testing |
| `test_*.py` | Tests of memory, tools, home control, the guard and more |

## Limits

- If two memories contradict each other, the answer can switch between them.
- The 9B model sometimes gets arithmetic wrong, which is why maths answers are computed in code.
- The backup engine cannot read ahead, so `start_tvillingen.ps1 -Hjarna llama` turns reading ahead off.
- `-Hjarna fitqdll` runs the brain inside the voice's process. It froze in a test on 10 December 2026, so it is not used.

## History

- **2026-11-30:** the first brain was Qwen 27B (4-bit) in LM Studio, with bge-m3 as embeddings. It wrote about 92 tokens/s.
- **2026-12-06:** the brain moved to Qwen 3.5 9B in Q8_0 (cleaner Swedish than 4-bit, same time to the first word), and from
  LM Studio to its own `llama-server`.
- **2026-12-09:** FITQ in TensorFold became the default, first with a 35B mixture-of-experts model and then, the same day, with
  the 9B model used today. The 35B model only runs in the old 1.3.10 engine.
- **2026-12-10:** the engine moved from TensorFold 1.3.10 to 1.4.2 with our changes, see [tensorfold](tensorfold).
