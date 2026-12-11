# The live face: Avatar Forcing

This folder runs the twin's face. It uses [Avatar Forcing](https://arxiv.org/abs/2601.00664) (KAIST, CVPR 2026). The model predicts motion codes from the voice and from the person on the other side, a decoder turns them into frames of Robin's photo, and our own layers sit on top: stabilisation, gestures, replayed real laughs, mouth emphasis, upscaling, TensorRT and CUDA graphs.

`af_motor.py` is the engine, `af_server.py` serves it, and `diag_mun.py` measures it against a real recording of Robin. How the face fits into the whole twin, and what is next, is in the [main README](../../README.md).

## Switches

Every switch is an environment variable read at start. Set it in the terminal before starting `twin/gpu/tvilling_gpu.py`, or before running `diag_mun.py`.

| Variable | Default | What it does | Status |
|---|---|---|---|
| `AF_BLOCK` | `10` in code, `5` from `start_tvillingen.ps1` | Frames per block, `5` or `10`. With 5 the first frame needs 0.4 s of audio instead of 0.8 s. | **Default in the live twin since 2026-12-11** (Robin's choice). With `AF_BLOCK=5` the trained 5-frame student (`private/destill/block5.pt`, from `destill5.py`) loads by itself and is folded into the weights at start (`AF_BLOCK_LORA_IHOP=0` keeps it separate). `AF_BLOCK_LORA=0` runs without it, or give a path (for example `block5_fm.pt`). Back to the old: `$env:AF_BLOCK='10'` or `TWIN_ANSIKTE_GAMMALT=1` before start. Lip sync is lower than with 10-frame blocks (r 0.30 against 0.51). |
| `AF_MELLAN` | `0` | `1` decodes a true in-between pose for every frame, the average of neighbouring motion codes. The browser plays 50 frames per second. | Works in the test: no ghosting, the same lip sync (r 0.51), about 40 % more decode time. **To do:** Robin compares it on and off in the app on his 240 Hz screen before we pick the default. |
| `AF_SKARV` | `5` | Number of frames over which a block seam is faded. It may now be longer than a block. | 8 and 10 gave no measurable gain, so it stays as it is. |
| `AF_VSR` | empty (off) | Quality level for NVIDIA's video super resolution (`nvidia-vfx`, installed in `twin/gpu/.venv`), for example `ULTRA`. It replaces Real-ESRGAN and the photo detail; `start_tvillingen.ps1` then also sets `AF_UPPSKALA=0`, `AF_DETALJ=0`, `AF_STORLEK=1280`. `0` means off. The full-frame CUDA graph is skipped on that path. | Chosen with `byt_uppskalning.ps1 ultra` or `gammal` in the repo root (saved in `twin/private/uppskalning.txt`, restarts only voice and face); without that file the old upscaling is used. `ULTRA` keeps nearly as much hair and skin texture as today's path, without its streaks; about 1.4 GB more GPU memory. In the full chain it costs about 0.09 s before the answer is heard (p50 0.590 s against 0.504 s), so it is not the default in `main`; see the [main README](../../README.md). |
| `AF_VSR_LYSS`, `AF_VSR_TYST_S`, `AF_VSR_FONSTER_S` | `vila`, `0.25`, `4` | With `AF_VSR`: listening frames are drawn without ULTRA from when the user has been quiet for `TYST_S` seconds after speaking within `FONSTER_S` seconds, until they speak again or the answer starts, so that ULTRA does not take the card from the brain when a turn starts. `alltid` = ULTRA always, `aldrig` = only on speaking frames. | Helped a little: p50 0.613 → 0.590 s. |
| `AF_EURO_BETA` | `0` (off) | A value above 0 replaces the fixed head-jitter filter with a One Euro filter: firm smoothing when the head is almost still, little delay when it moves fast. `AF_EURO_MIN` (Hz, default 1.0) sets the smoothing at rest. | Tested: more head jerk than the fixed filter (0.138 and 0.149 against 0.123), so it stays off. |
| `AF_DARR_TAU` | `2.5` | The strength of the fixed jitter filter. | In use. |
| `AF_DETALJ` | `1.0` | Fine detail carried over from the source photo during upscaling (0 = off). | In use. |
| `AF_UPPSKALA` | `1` | Real-ESRGAN upscaling (`sr.py`). | In use. |
| `AF_STORLEK` | `1280` | Output size in pixels. | In use. |
| `AF_TRT`, `AF_GRAF` | on in the live process | TensorRT decoder and CUDA graphs. The 5-frame block gets its own engine file. | In use. |
| `AF_TID` | off | `1` logs the time each part of a block takes. | Debug only. |

## Measured (clip "minne", variant a, 2026-12-10)

| Setup | Lip sync r | Lip closure m/b/p | Audio before first frame | Head jerk |
|---|---:|---:|---:|---:|
| 10 frames per block (today) | 0.51 | 0.63 | 0.8 s | 0.12 |
| 5 frames per block | 0.23 | 0.25 to 0.5 | 0.4 s | 0.10 |
| 10 frames per block, 50 fps | 0.51 | 0.63 | 0.8 s | not comparable* |

\* The jerk metric compares neighbouring frames, so at 50 fps it amplifies tracking noise.

## The 5-frame student (2026-12-11)

`destill5.py` trains a LoRA on top of the face model so that two 5-frame blocks match the teacher's 10-frame block, with the same noise, history and audio windows as at run time. `--fm` trains with flow matching on the teacher's half blocks instead of regression through the sampler.

| Clip "minne" | 10 frames | 5, no training | 5, regression (2000 steps, 1.9 h) | 5, flow matching (+1500 steps, 24 min) |
|---|---:|---:|---:|---:|
| Lip sync r | 0.51 | 0.23 | 0.30 | 0.34 |
| Lip closure m/b/p | 0.63 | 0.25 | 0.63 | 0.25 |
| First 2 s r | 0.73 | 0.15 | 0.28 | 0.31 |
| Nod | 0.91 | 0.79 | 0.64 | 0.97 |
| Mouth movement in speech (real 0.177) | 0.164 | 0.124 | 0.118 | 0.150 |
| Audio before first frame | 0.8 s | 0.4 s | 0.4 s | 0.4 s |

At start-up the always-on 5-frame LoRA is folded into the weights (`elev.sla_ihop`, W += scale·B·A; `AF_BLOCK_LORA_IHOP=0` keeps it separate), so it costs no extra matrix multiplies. Folded, with the card otherwise free, the same clip took 44.8 s (58 s unfolded), with sync 0.297 (0.301 unfolded) and first 2 s 0.288 (0.278). Lip closure moved from 5/8 to 3/8 words, which is within the noise of 8 words. **Speed, corrected (2026-12-11).** The `sek` figure from `diag_mun.py` also includes writing the video and the mediapipe landmark pass afterwards, so it is not the twin's speed. Timed around the rendering alone, with the live process's fast paths (twin/gpu/.venv, TensorRT decoder, CUDA graphs, torch.compile; 768 px, 1000 frames = 40 s of audio), 10-frame blocks took 13.8 s and the folded 5-frame student 16.1 s: 17 % more, both far below real time. `AF_TID=1` per block: noise removal 14 ms and conditions 3 ms in both, decoding 28 ms (10 frames) against 14 ms (5 frames). The fixed per-block costs are what make 5-frame blocks a little dearer per frame. Earlier `sek` comparisons (30.2/44.8 s without fast paths, 24.2/54.3 s with them) were dominated by the measuring step and are not valid speed numbers; why that step took 38 s after the 5-frame run against 10 s after the 10-frame run is not yet known. The 5-frame TensorRT engine is saved as its own file (`_b5`). The first run straight after building it crashed in `_decode_hel` (".numpy() is not supported for tensor subclasses"); loading it from disk works.

5-frame blocks with VSR ULTRA at 1280 px: sync 0.302, first 2 s 0.259, lip closure 7/8, 54.4 s (10-frame blocks with ULTRA: 51.2 s). Peak GPU memory was 6.0 GB above the baseline, against 4.6 GB at 768 px without ULTRA, so ULTRA at 1280 px costs about 1.4 GB.

Regression learns an average: the first half cannot see the second half's noise, so mouth and nods are damped, but lip closure matches. Flow matching brings the movement back and gives the best sync, but loses lip closure. The numbers come from one clip, and lip closure counts few events, so it is coarse. Next: measure over all ten eval clips, and try both losses together.

## Still to do

- Try `AF_MELLAN` and `AF_BLOCK=5` in the live process.
- Test the TensorRT decoder with 5-frame blocks.
- Decide on `AF_VSR=ULTRA` after Robin has seen it in motion, and count its GPU memory.
- Get the 5-frame student to the lip sync of 10-frame blocks: all ten eval clips, regression plus flow matching together.
- Fix the hitch at the change from talking to listening.
