# Demo video: how the twin works

A video of about four minutes, in English. The twin presents itself live. Sam, an AI host with a synthetic voice, asks the
questions. Robin does not speak in the video.

Nothing the twin says is scripted. Its answers come from a separate demo memory, searched with the same embedding model and the
same reranker as the real one. Robin's private memories, the home camera and all tools are off.

## On screen

- **Left:** the twin, with subtitles.
- **Right:** a 3D brain. Each area lights up when that part of the system works, with its measured time: hearing, timing, vision,
  memory, thinking, voice and face.
- **Top right:** the time from Sam's last word to the first sound of the answer. Microphone and speaker delay are not included.
- **Bottom:** a timeline with Sam's voice, the twin's voice and the brain's drafts. Pink dots are memory searches. Grey drafts were
  thrown away.

## Sam's questions

They are in [fragor_arkitektur.txt](../twin/meet/fragor_arkitektur.txt). Two of them do something special:

- **The picture:** Sam shows a snapshot of the brain on screen, taken at that moment, and asks what the twin sees.
- **The interruption:** Sam cuts the twin off five seconds into an answer and asks what happened inside the system.

## Record it

1. Put the facts in the demo memory. Edit [demo_minnen.txt](../twin/app/demo_minnen.txt), one memory per line, and run:

   ```powershell
   brain\.venv\Scripts\python.exe brain\demo_minne.py
   ```

2. Start the twin with the demo memory. If the app is already running, stop it first, or it will not see the setting:

   ```powershell
   $env:TWIN_DEMO_MINNE = "$PWD\brain\data\demo_minne.db"; .\start_tvillingen.ps1
   ```

3. Record Sam's questions:

   ```powershell
   brain\.venv\Scripts\python.exe twin\app\demo_sam.py
   ```

4. Record the video. It is saved in `twin/private/demo/`, which git ignores:

   ```powershell
   node twin\app\demo_spela_in.mjs
   ```

To watch it live instead, open `http://127.0.0.1:8790/?panel=1&sam=1&sprak=en&vem=publik`. Leave out `&sam=1` to ask the questions
yourself.

## Publish a new version

1. Make the two files for GitHub from the latest recording:

   ```powershell
   .\twin\app\demo_exportera.ps1
   ```

2. Copy the 1080p file into the repository:

   ```powershell
   Copy-Item twin\private\demo\twin-demo.mp4 docs\twin-demo.mp4
   ```

3. GitHub only shows a player for videos uploaded in its own editor. Open a new issue on GitHub and drop
   `twin/private/demo/twin-demo-readme.mp4` into the text box. Copy the `user-attachments` address that appears, and close the page
   without creating the issue.
4. Put that address on a line of its own at the top of [README.md](../README.md), in place of the old one. Commit and push.

## What each file does

| File | Job |
|---|---|
| [demo_minnen.txt](../twin/app/demo_minnen.txt) | What the twin knows in the demo |
| [persona_demo.md](../brain/persona_demo.md) | How it talks, with nothing about the technology |
| [fragor_arkitektur.txt](../twin/meet/fragor_arkitektur.txt) | Sam's questions. One sentence each: a pause in the middle counts as the end of the question |
| [panel.html](../twin/app/panel.html) and [hjarna3d.js](../twin/app/hjarna3d.js) | The overlay and the 3D brain |
| [demo_spela_in.mjs](../twin/app/demo_spela_in.mjs) | Records the page's own picture and sound, never the desktop |

## To improve next time

- The answer about the picture: the brain in the picture is at rest, but the twin says that some areas are active. Ask which areas it
  can see instead.
- The ending: the twin thanks everyone but does not say goodbye.

## Before it is published

- Robin watches the whole video and says where it may go.
- Check every claim the twin makes. It is a language model and can get things wrong.
- Avatar Forcing is licensed CC BY-NC 4.0: the video must be non-commercial. The end card names it.
