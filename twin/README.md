# The first face: a 2D model from one photo

> **This is the earliest experiment, from 29 November 2026, and it has been replaced.** The twin's face today is
> [Avatar Forcing](avatarforcing), which draws video from the voice in real time. See the
> [top-level README](../README.md) for how the whole twin works.

This folder is also the root of the twin itself: the app, ears, voice and face live in the subfolders listed in the
top-level README. This page describes only the files directly in it: [build_model.py](build_model.py) and
[index.html](index.html).

## How it fits the system

The 2D face turns a single portrait photo into an animated face that breathes, blinks, moves its eyes and head a little, and
moves its mouth when it talks. It has no conversation of its own. It was the first body for the twin, before there was a
brain or a voice.

The web app ([twin/app](app)) still falls back to it when no face server answers on port 8794, as long as a model has been
built into `twin/private/`.

## How it works

1. `build_model.py` finds 478 face landmarks in the photo, including the irises and depth, with MediaPipe Face Landmarker.
2. Rings around the head (hair, ears, neck) and a grid for the body and background are added, and everything is
   triangulated into a mesh of about 650 points.
3. The mouth is left open in the mesh. When the jaw drops, a dark mouth cavity shows. With `--teeth`, the teeth are cut out
   of a photo with a smile, scaled, colour-corrected for indoor light and attached to the upper lip. Without it, simple
   drawn teeth are used.
4. Weights are computed for head movement (3D rotation using MediaPipe's depth), jaw, mouth corners, eyebrows and breathing.
5. `index.html` deforms the mesh 60 times a second in WebGL:
   - **At rest:** blinks with a natural rhythm (sometimes double), eye movements (saccades), breathing, small head movements
     and a light smile that varies.
   - **Talking:** the mouth follows the loudness, and its width follows the sound's timbre (wider for i and e, narrower for o
     and u). Eyebrows and nods follow the stresses.
   - **Sound sources:** the microphone, an audio file such as a voice memo, or a demo mode with pretend speech and no sound.

## Running it

```bash
python -m venv venv && ./venv/bin/pip install mediapipe scipy pillow numpy
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
./venv/bin/python build_model.py MY_PHOTO.jpg --teeth SMILE_PHOTO.jpg --task face_landmarker.task --out private
```

`--teeth` is optional. Then open `private/tvilling.html` (tvilling = twin) in a browser. The file stands alone, with the
photo and the model embedded. `M` shows the mesh, `H` hides the buttons, and `?demo` in the address starts the pretend
speech at once.

`private/` is in `.gitignore`, so photos and built models never end up in git.

## Choosing a photo

Best is a straight, front-on photo with a neutral face, even light, open eyes and a closed mouth. The teeth come from a photo
with a wide smile. Photos with sunglasses, a cap or a hat, or taken from the side, do not work as the base.

## Limits

- It is a 2D deformation of one photo. Large head turns, a real tongue, and expressions that are not in the photo cannot be
  shown.
- The teeth come from a single photo, so they always look the same.
- There is no lip sync per speech sound, only loudness and timbre.

## History

The next step planned here was video of Robin and a neural face model on the graphics card. Within a few days several were
tried, each in its own folder: [demo](demo) (MuseTalk lip sync on recorded video), [gaussian](gaussian) (TalkingGaussian),
[ditto](ditto) and [metahuman](metahuman). [Avatar Forcing](avatarforcing) is the one in use today. The idea from this first
version stayed: sound in, movement out, so the app and the brain did not need to change.
