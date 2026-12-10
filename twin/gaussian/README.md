# twin/gaussian: a photorealistic 3D head with TalkingGaussian

A 3D head of Robin, trained on a few minutes of his own video, that speaks any audio: audio in, video out, with mouth
movements, blinks and head movements learned from how he moves.

> **Status: superseded.** This was the second attempt at the face, built on 2026-11-29 and 2026-11-30. The current face
> is [Avatar Forcing](../avatarforcing). The code stays here as a working recipe for TalkingGaussian on an RTX 5090.

## What it taught us

- **A person-specific 3D model is fast.** One second of speech renders in 0.15 s, against 0.44–0.65 s for
  [MuseTalk](../demo).
- **Head tracking decides the sharpness.** With MediaPipe's head pose alone the face was smeared. After bundle
  adjustment it was sharp (see below).
- **The model only knows what the camera saw.** Turns beyond 6–10° showed sides of the head that the recording lacks,
  and the background streaks at the edges where the head moved a lot.
- **The mouth opens a little less** than in the original.

## How it fits

The base is [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian) (ECCV 2024, research code), pinned to a
tested commit. This folder adapts it to an RTX 5090:

- **PyTorch with CUDA 12.8**, built for `sm_120` (Blackwell), with small compile fixes.
- **HuBERT** as the audio model instead of DeepSpeech, which is trained only on English. HuBERT works better for Swedish.
- **MediaPipe** replaces OpenFace (blinks and expressions) and EasyPortrait/mmcv (teeth masks). They are two of the hardest
  dependencies to install, and they do not work with recent PyTorch.
- **No Basel Face Model.** [`mp_tracking.py`](mp_tracking.py) replaces TalkingGaussian's 3D face tracking, which needs
  a registration for BFM. MediaPipe gives the starting head pose. Bundle adjustment then refines the head pose per
  frame, the focal length and 46 rigid face points together. MediaPipe's pose alone had a 3.8 px error and a smeared
  face. After refinement the error was 1.05 px and the face was sharp. [`check_tracking.py`](check_tracking.py)
  measures the error.

[`gs_server.py`](gs_server.py) served the model live to the app of that time (see below).

**Privacy:** the recording, the extracted frames and the trained model are in `TalkingGaussian/` (data and output),
which git ignores. Videos of Robin are never in the repository.

## Tested

On **2026-11-30**, on an RTX 5090 in WSL2 (Ubuntu 24.04), with a 3-minute phone video (4K, 60 fps):

| Step | Time |
|---|---|
| Preprocessing | about 10 min |
| Training | about 25 min (mouth 7, face 13, fusion 2) |
| Rendering | about 150–200 frames/s |

The test video covers the last 17 s, which were not used in training: a sharp, recognisable face with the right head
angle. The mouth opens a little less than in the original, and the background streaks at the edges.

Fixes that were needed: `#include <cstdint>` in the rasteriser, no `set -u` (conda's activation scripts use unset
variables), no pytorch3d, `libgles2 libegl1` for MediaPipe in WSL, and `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for
PyTorch 2.6 and later.

## What you need

- RTX 5090 on **Linux or Windows with WSL2** (Ubuntu 22.04 or 24.04), NVIDIA driver 570 or later
- Miniconda or Miniforge, git, ffmpeg
- **RAM:** training loads every frame into memory, about 32 GB per 5,000 frames (3 minutes is about 4,500 frames). With
  32 GB of RAM, record about 3 minutes.
- About 30 GB of disk

## Running

1. **Record** as described in [INSPELNING.md](INSPELNING.md) (in Swedish).
2. **Install** (once, about 20–40 min). It creates the conda environment `twin-gs` with Python 3.10:
   ```bash
   ./setup.sh
   ```
   In WSL you also need `apt install git ffmpeg build-essential libgl1 libgles2 libegl1`.
3. **Train:**
   ```bash
   ./run.sh min_inspelning.mp4 robin
   ```
   At the end it renders a test video where the twin says the same thing as the held-out end of the recording, next to
   the original. That is the most honest comparison. The paths are printed when it finishes.
4. **Make it say something new:**
   ```bash
   ./speak.sh hej.wav robin      # -> TalkingGaussian/output/robin/speak_hej.mp4
   ```

## What each step does

| Step | What | Tool |
|---|---|---|
| Crop | Fixed square around head and shoulders, 512×512, 25 fps | [`prepare_video.py`](prepare_video.py) (MediaPipe) |
| Preprocessing | Frames, face parsing (skin, hair, neck), background, torso, landmarks | TalkingGaussian `process.py` (tasks 1 and 3–7) |
| Head tracking | Head pose per frame and focal length (MediaPipe and bundle adjustment) | [`mp_tracking.py`](mp_tracking.py) (replaces tasks 8–9) |
| Audio | HuBERT features per frame | `hubert.py` |
| Expressions and teeth | Blinks, brows, cheeks (action units) and teeth masks | [`mp_features.py`](mp_features.py) (MediaPipe) |
| Training | Mouth branch, face branch, fusion | `train_mouth.py`, `train_face.py`, `train_fuse.py` |
| Rendering | Audio to video | `synthesize_fuse.py` |

## Live in the app (2026-11-30)

`gs_server.py` is a face server with the same interface as the MuseTalk server ([`twin/demo/face_server.py`](../demo/face_server.py)):
`/info`, `/idle.mp4` and `/stream`. The app only had to change address:

```powershell
.\twin\gaussian\start_3d.ps1        # the 3D face in WSL, port 8793, about 2 min to start
$env:TWIN_FACE_URL='http://127.0.0.1:8793'; brain\.venv\Scripts\python.exe twin\app\server.py
```

`start_3d.ps1` assumes the WSL distribution `Ubuntu-24.04`, Miniforge and a trained model in a copy of this folder
inside WSL. The port can be changed with `GS_PORT`. This setup has not been tested against today's app, which expects
the Avatar Forcing server on port 8794.

- **Idle:** a calm stretch of the recording (head, torso, blinks) played back and forth, 630 frames, rendered with a
  closed mouth. Speech continues in the same sequence, so the head never jumps.
- **Mouth:** HuBERT on the audio chunks with 1 s of earlier context, and an 8-frame window as in training.
- **Measured:** 1 s of speech renders in 0.15 s. In the whole chain: no stutter over 54 s of speech, first sound and
  picture after 1.1–1.8 s. Frames are 512×512 and the browser scales them up.
- **Gestures** (`titta_hoger`, `titta_vanster`, `titta_upp`, `titta_ner`, `luta_huvudet`, `nicka`, `skaka_huvudet`: look
  right, left, up, down, tilt, nod, shake): the head turns by moving the camera around a point at the neck, with smooth
  curves per gesture. The angles are small (6–10°), because larger turns showed sides of the head the recording does
  not have. The hole in the torso image where the face was is filled with OpenCV inpainting instead of
  TalkingGaussian's stretched neck pixels, which showed as streaks under the chin. The filled backgrounds are cached in
  `data/robin/gs_bakgrund_*.npy`. The first start takes about 5 minutes, later starts about 2.

## Limits

- Head turns are limited to what the recording covers. A recording where the head also turns to the sides would be
  needed for larger turns.
- The mouth opens a little less than in the original.
- The background streaks at the edges where the head moved a lot.
- Training holds every frame in RAM, which limits the length of the recording.
