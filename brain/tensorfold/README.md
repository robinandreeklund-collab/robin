# Our changes to TensorFold

The brain runs in [TensorFold](https://github.com/ashhart/TensorFold) (Apache 2.0) version **1.4.2**, with the patch in this
folder on top.

## How it fits the system

[hjarnan.ps1](../hjarnan.ps1) starts the engine on `127.0.0.1:1234` with the Qwen 3.5 9B model in FITQ, 5 bits per weight.
The engine is built for Windows outside the repository, in `%LOCALAPPDATA%\Tvillingen\fitq\inst-1.4.2`.

| File | What |
|---|---|
| [tvillingen.patch](tvillingen.patch) | All our changes (about 800 added lines), applied directly to the tag `v1.4.2` |
| [bevaka.py](bevaka.py) | Checks for new TensorFold versions, and whether our changes still apply on top (bevaka = watch) |
| [tvillingen-1.3.10.patch](tvillingen-1.3.10.patch) | The patch for the previous engine, kept as a fallback |

FITQ loading and the FITQ kernels are part of TensorFold itself now, so the third-party patches the old engine needed are no
longer used.

## Building

```powershell
git apply --whitespace=nowarn tvillingen.patch
zig build native native-dll -Dsm=120 -Doptimize=fast -Dstrip=true
```

You need Zig 0.17.0, CUDA 13.5 and the MSVC 2022 Build Tools.

## What the patch changes

| Change | Why |
|---|---|
| FITQ for dense Qwen 3.5 (9B), the MTP drafting layer, and the token table in normal RAM | The 9B brain at 5.0 bits per weight, with 3 GB less graphics memory than Q8_0 |
| Our own FITQ decoder for 1–8 rows | About 12% faster generation (194 → 216 tokens/s) |
| Rotated input reused between layers that share it | About 4% faster generation |
| Images on CUDA, with the image tower read in bf16 next to a FITQ model | The brain sees the camera image |
| `TF_CUT_TEXT`, `TF_CUT_REPLY`, `TF_CUT_MIN` | The prompt cache saves states where the twin's prompts actually differ |
| `POST /v1/hold?ms=N` | The engine rests while the voice computes its first sound |
| A dropped connection is noticed after 5 ms instead of 50 | A discarded draft answer frees the graphics card at once |
| `tensorfold.dll` | The brain can run inside the voice's process (`-Hjarna fitqdll`, not used: it froze in a test) |

## Our changes against stock 1.4.2

Measured on 10 December 2026 on the RTX 5090. The same FITQ model in both. Stock 1.4.2 cannot load it, so that build got only
the loading support: its kernels and server are TensorFold's own. Medians of six alternating rounds. All 360 compared answers
were identical at temperature 0.

| | Stock 1.4.2 | With our changes |
|---|---:|---:|
| Generation without MTP, the twin's questions | 131 tokens/s | 167 tokens/s |
| Generation with MTP, the twin's questions | 185 tokens/s | 216 tokens/s |
| Generation with MTP, short questions | 215 tokens/s | 250 tokens/s |
| First token with MTP, the twin's questions | 249 ms | 179 ms |

With one change switched off at a time (four rounds, with MTP), the decoder gives about 12%, the reused rotation about 4%, and
splitting the work for the card's 170 units nothing measurable. With all three off, the first token still comes after 177 ms,
so that gain comes from the server changes. The switches are `TF_FITQ_WN=0`, `TF_Q35_FITQ_ROT_REUSE=0` and
`TF_FITQ_SPLIT_OLD=1`.

## 1.4.2 against 1.3.10

Measured on 10 December 2026 on the RTX 5090, with the same model and settings as the twin, the engines run in turn:

| | 1.3.10 | 1.4.2 |
|---|---:|---:|
| First token, the twin's questions | 164–176 ms | 168–172 ms |
| Generation, the twin's questions | 228–233 tokens/s | 230–235 tokens/s |
| Same answer at temperature 0 | – | 30 of 30 |

The speed is the same. We moved to make it easier to take in TensorFold's future changes. Overlapping kernel launches (PDL)
from the old patch gave the 9B brain nothing measurable and were dropped.

## Going back to the previous engine

`$env:TWIN_FITQ_INST = 'inst'` before `start_tvillingen.ps1` starts 1.3.10, which is still in `fitq\inst`.
[tvillingen-1.3.10.patch](tvillingen-1.3.10.patch) belongs to it: TensorFold `2866350d` plus Morrowmake's
`0001-fitq-qwen4-cuda` and `0002-qwen4-sampler-and-gdn-optimizations`. The older 35B brain in FITQ only runs there.

## New versions

```powershell
python brain/tensorfold/bevaka.py               # compare against the latest release
python brain/tensorfold/bevaka.py --mot v1.4.3  # or against a given tag (mot = against)
```

The script shows whether TensorFold has released something new, whether our changes apply to it without conflicts, and
which release notes concern our brain. It only reads: it fetches from GitHub and tries the merge in memory, without touching
the working folder, the running engine or the graphics card. It needs the clone `fitq\tf142` with the branch
`tvillingen/1.4.2`.

After moving the changes to a new version:

1. Build into a new folder.
2. Compare answers and speed against the engine that is running.
3. Copy the folder to the real `%LOCALAPPDATA%` from Robin's own terminal.
4. Change `inst-1.4.2` in [brain/hjarnan.ps1](../hjarnan.ps1) and [twin/gpu/fitq_hjarna.py](../../twin/gpu/fitq_hjarna.py).

## Limits

- Only tested on Windows with an RTX 5090 (`-Dsm=120`).
- The patch is written against `v1.4.2`. Every new TensorFold version needs a new check with `bevaka.py`.
