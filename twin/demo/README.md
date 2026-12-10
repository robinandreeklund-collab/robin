# twin/demo: lip sync on real video with MuseTalk

MuseTalk 1.5 redraws the mouth in a real video of Robin so that it follows a new audio clip.

> **Status: superseded.** This was the first face of the twin, built in late November 2026. The current face is
> [Avatar Forcing](../avatarforcing). The code stays here because it works and because later attempts reuse its ideas.

## What it taught us

- **Redrawing only the mouth looks like real video.** Blinks, head movement and skin come from the recording, so
  nothing looks warped. The cost: the head moves as it did in the recording, not with what is being said.
- **Lip sync is fast enough for real time.** On the RTX 5090 it runs at about twice real time. Saving PNG frames to disk
  was the slow part, so frames have to be streamed instead.
- **An idle loop plus a bank of gestures** (look left, nod ...) that all start and end in the same pose lets the face
  switch between listening, talking and gesturing without visible jumps. The face servers that followed
  ([twin/gaussian](../gaussian), [twin/ditto](../ditto), [Avatar Forcing](../avatarforcing)) keep the same idea and
  the same basic interface (`/info`, `/idle.mp4`).
- **The limits were the mouth itself.** It is drawn at 256×256 and looks softer than the rest of the face, and
  MuseTalk was trained mostly on Chinese and English.

## How it fits

`run_demo.py` renders a video file from a recording and an audio clip. That is the original demo, made on an
ASUS ROG Flow Z13 (Ryzen AI Max+ 395, Radeon 8060S, gfx1151) while waiting for the RTX 5090.

`face_server.py` was the twin's live face at the end of November 2026: it keeps MuseTalk in memory and turns audio into video on
port 8791. The app of that time used it through `TWIN_FACE_URL`. It has not been tested against today's app.

No custom CUDA code is needed, only plain PyTorch. MuseTalk's mmpose/mmcv step (DWPose) cannot be built on AMD or
Windows, so [`mp_preprocessing.py`](mp_preprocessing.py) replaces it with MediaPipe. The rest of MuseTalk runs
unchanged.

**Privacy:** photos, videos and voice recordings of Robin go in `twin/demo/private/`, which git ignores. They are never
in the repository. The `MuseTalk/` and `LivePortrait/` checkouts and `.venv/` are ignored as well.

## Setup

```powershell
winget install Gyan.FFmpeg      # if ffmpeg is missing
cd twin\demo
powershell -ExecutionPolicy Bypass -File setup.ps1
```

The script detects the graphics card:

- **NVIDIA** (RTX 5090, sm_120): PyTorch with CUDA 12.8.
- **Otherwise** (the Z13's gfx1151): PyTorch from AMD's TheRock builds, since regular ROCm wheels do not support the card.

It creates `.venv` with Python 3.11 (or 3.12 if 3.11 is missing), installs the dependencies, clones MuseTalk and
downloads the weights (about 3.8 GB). MediaPipe's `face_landmarker.task` is shared with `twin/gaussian`.

## Running: a video from a recording

Put the material in `twin/demo/private/`:

- **Video:** 10–60 s, facing the camera, still, the face visible in every frame, preferably 25 fps. The advice in
  [INSPELNING.md](../gaussian/INSPELNING.md) applies, but the video can be shorter. Mostly listening with a closed
  mouth is best, since the mouth is generated anyway.
- **Audio:** a voice memo (wav, mp3 or m4a).

```powershell
.venv\Scripts\python.exe run_demo.py --video private\robin.mp4 --audio private\memo.wav --name robin
# a new audio clip without preparing the video again:
.venv\Scripts\python.exe run_demo.py --video private\robin.mp4 --audio private\memo2.wav --name robin --reuse
```

The result is in `MuseTalk\results\v15\avatars\robin\vid_output\<audio file name>.mp4`.

Other flags: `--batch-size` (default 8) and `--skip-save` (lip sync only, nothing written to disk; for measuring).

## Running: a video from a single photo

Without a video, start from a photo. **LivePortrait** animates it, and MuseTalk adds the mouth. Tried on 2026-11-29
with a selfie and the Windows Swedish voice Bengt.

```powershell
git clone --depth 1 https://github.com/KwaiVGI/LivePortrait.git
.venv\Scripts\python.exe -m pip install onnxruntime pyyaml scipy lmdb rich "tyro==0.8.5" pykalman scikit-image onnx
# the weights (about 630 MB) in LivePortrait\pretrained_weights:
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as s; s('KwaiVGI/LivePortrait', local_dir='LivePortrait/pretrained_weights', allow_patterns=['liveportrait/*','insightface/*'])"
ffmpeg -i private\robin.jpg -vf scale=1024:-2 private\robin_1024.jpg
```

**Idle motion of its own** ([`idle_motion.py`](idle_motion.py)) is the better choice. It needs no one else's video.
It drives LivePortrait's retargeting directly: calm head movements (smooth swings, at most `--amp` degrees, default
2.5) and blinks (about 0.2 s, every 2 to 6 seconds, sometimes double). 20 s takes about 1.5 minutes.

```powershell
.venv\Scripts\python.exe idle_motion.py private\robin_1024.jpg private\robin_tomgang.mp4 --seconds 20
.venv\Scripts\python.exe run_demo.py --video private\robin_tomgang.mp4 --audio private\rost.wav --name robin_tomgang
```

**Or borrow motion from an example video:**

```powershell
.venv\Scripts\python.exe run_liveportrait.py -s private\robin_1024.jpg -d LivePortrait\assets\examples\driving\d14.mp4 -o private\lp --animation_region pose
ffmpeg -i private\lp\robin_1024--d14.mp4 -r 25 -an private\robin_rorelse.mp4
.venv\Scripts\python.exe run_demo.py --video private\robin_rorelse.mp4 --audio private\rost.wav --name robin_foto
```

`--animation_region pose` takes only the head movement, because the example videos have exaggerated expressions
(rolling eyes, grimaces). That also means there are **no blinks**. [`run_liveportrait.py`](run_liveportrait.py) runs
LivePortrait without MIOpen and with UTF-8 output. On the Z13, LivePortrait took about 4 minutes for 18 s and MuseTalk
about 4.5 minutes including preparation. Not real time.

## Running: the live face server

```powershell
.venv\Scripts\python.exe motion_bank.py private\robin_1024.jpg private\rorelsebank.mp4   # idle loop + gestures
.venv\Scripts\python.exe face_server.py                                                    # port 8791
```

A motion bank ("rörelsebank") is one video, an idle loop followed by gestures, plus a `.json` manifest with the same
name. `face_server.py` reads `private\rorelsebank.mp4` by default; choose another with `--video` and `--name`. The
first start prepares the bank for MuseTalk, which takes a few minutes.

| Endpoint | What it does |
|---|---|
| `GET /info` | `{"frames", "fps", "gestures"}` |
| `GET /idle.mp4` | the idle loop, without sound |
| `POST /render?state=S&add=G` (wav body) | an mp4 where the mouth follows the audio and gesture `G` is done as soon as possible. Headers `X-State` and `X-Resume` say where the next clip and the idle loop continue |
| `POST /render?state=S` (empty body) | a silent clip that finishes pending gestures, or 204 |
| `POST /stream` | streaming: frames per audio chunk, for the real-time chain |

Other banks:

- [`bygg_bank.py`](bygg_bank.py) builds a bank from a phone recording with time markers: a 12.6 s idle loop from the
  calmest listening part, Robin's real gestures, and a talking frame with visible teeth.
- [`bygg_bank_v4.py`](bygg_bank_v4.py) builds bank v4 ("studio style", 2026-12-01) from generated expression clips that
  all start in the same frame: 40 s of idle loop and 24 gestures and expressions, 768×1024, 25 fps.

Two experiments are off by default:

- `TWIN_TANDREF=1` swaps the reference half of the idle frames for a talking frame with teeth. Measured on 2026-11-30 it
  gave a blurrier mouth and moustache and worse sync and teeth (sync 0.38 against 0.39, teeth 75% against 81%).
- `TWIN_MUNSKARPA=1` turns on a small network that sharpens the mouth from 256 to 512 px, trained only on Robin
  ([`mun_data.py`](mun_data.py) makes the training pairs, [`mun_skarpa.py`](mun_skarpa.py) trains it). It needs the
  weights in `private/mun_skarpa.pt` and was never switched on in the twin.

## Measurements

**RTX 5090, 2026-11-30.** MuseTalk's example, 1,500 frames (60 s of audio), `--batch-size 20`:

| Step | Time | Frames/s |
|---|---:|---:|
| Preparing the video (first time) | about 70 s | |
| Lip sync, saved frames and mp4 (`--reuse`) | 50 s | about 30 |
| Lip sync only (`--reuse --skip-save`) | 28 s | **about 53** |

Lip sync runs at twice real time and uses about 3.4 GB of graphics memory. In the live face server, one second of speech
took 0.44–0.65 s to render (measured 2026-11-30).

**Z13 (AMD), 2026-11-29.** MuseTalk's example video: 200 frames (8 s) in about 22 s, so **about 9 frames/s**. Not real
time (25 fps), but enough for a demo rendered to a file. A full run with `--reuse` takes about a minute.

## AMD pitfalls (gfx1151, ROCm only)

On NVIDIA these workarounds are skipped.

- `run_demo.py` sets `MIOPEN_FIND_MODE=FAST`. Without it MIOpen's search for convolution kernels can sit for over an
  hour without progress.
- MIOpen's batchnorm crashes (`miopenStatusUnknownError`) on gfx1151, so the face parser and LivePortrait run with
  PyTorch's own kernels.
- A Python process that has used the GPU sometimes hangs on exit after the job is done. Check `vid_output/`, and kill
  the process if it is still there.

## Limits

- The head moves as in the source video, not according to what is said.
- MuseTalk is trained mostly on Chinese and English. Swedish sounds such as "sj" and "y" come out approximate.
- The mouth region is 256×256 and can look softer than the rest of the face at 4K. Use 1080p.
