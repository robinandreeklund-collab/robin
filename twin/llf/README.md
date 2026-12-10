# twin/llf: recording station for Live Link Face

The computer shows one instruction at a time ("read the sentence", "listen and nod", "laugh" ...) and starts and stops
the recording on an iPhone through Live Link Face (LLF).

> **Status: current.** The takes are training material for the face, [Avatar Forcing](../avatarforcing).

## How it fits

When a take is done, the phone sends the video (with sound) and its blendshape CSV to the computer on its own.
Everything lands in `twin/private/livelinkface/<date>/<take>/`, which git ignores. Nothing is uploaded anywhere: the
traffic stays between the phone and the computer on the home network. Videos of Robin are never in the repository.

Afterwards, [`kontroll.py`](kontroll.py) checks each take before it is used for training.

**Phone:** tested with an iPhone 14 Pro. The ARKit mode needs the TrueDepth camera. The Android app has no documented
remote control; see [Manual mode](#manual-mode-android-or-when-osc-does-not-answer).

## 1. Once: settings

**Same Wi-Fi.** The computer and the phone must be on the same home network: not the guest network, and not mobile data
on the phone.

**The computer's IP.** The server prints it at start ("Datorns IP mot telefonen", the computer's IP towards the phone).
`ipconfig` shows it too.

**The phone's IP.** On the iPhone: Settings → Wi-Fi → (i) next to the network → IP Address. LLF also shows it under
Settings → Wi-Fi Address. Enter it at the top of the recording page, or start the server with `--telefon <IP>`.

**In the LLF app** (the gear at the top left):

1. **Capture mode: Live Link (ARKit).** It records a .mov with sound and streams blendshapes live. MetaHuman Animator
   mode also works for video (tested, see below), but Epic does not describe how `/RecordStopConfirm` and `/Transport`
   behave there, so start with ARKit.
2. **OSC Server: Enabled.** The phone's port is shown under Listener (8000 on the tested phone, which is also the
   server's default). If it is something else, start the server with `--osc-telefon <port>`. Target can stay None:
   the server sets it itself (`/OSCSetSendTarget`).
3. **RTSP Server: Enabled** (port 8554, path `stream`). With `--rtsp` the computer also records the stream itself
   (`video.mp4`, H.264 1080×1440, about 60 fps, with sound). It is a backup if the transfer from the phone fails, and it
   works without OSC. Needs ffmpeg.
4. **Live Link → Targets:** nothing to add. The server asks the app to add the computer as a target
   (`/AddLiveLinkAddress`, port 11111) and leaves existing targets alone. To add it yourself, enter the computer's IP
   and start the server with `--inte-livelink-mal` ("not a Live Link target").
5. **Timecode:** System Timer is enough.
6. Keep the app **open in the foreground** with the screen on while recording. iOS pauses it in the background.

**Windows Firewall:** the phone must reach the computer on UDP 8000 (OSC replies), TCP 8796 (files) and UDP 11111
(Live Link). Allow these for Python, on the private network only, and preferably only from the home subnet.

**Port 8796 is also the twin's speech-to-text port.** If the twin is running, start the station with another file
port, for example `--tcp-port 8798`, and open that port in the firewall instead.

**Tested on 2026-12-07 with an iPhone 14 Pro in MetaHuman Animator mode:** `/RecordStart`, `/RecordStop` and
`/Transport` worked. The phone returned relative paths (`20261207_<slate>_<take>/<slate>_<take>_iPhone.mov`). The .mov
(1080×1440, about 60 fps, AAC sound) and the .csv came across. In that mode no ARKit blendshapes are streamed on 11111,
so `livelink.csv` would be empty and is deleted.

## 2. Each time: record

```powershell
python twin/llf/server.py --telefon <phone IP> --rtsp
```

When running from a git worktree, point `LLF_MAPP` at the main checkout's folder first, so the files land in its
`twin/private/`:

```powershell
$env:LLF_MAPP = "<main checkout>\twin\private\livelinkface"; python twin/llf/server.py --telefon <phone IP> --rtsp
```

Open **http://127.0.0.1:8795** in the browser on the computer (`--lan` opens it to the home network, `--http-port`
changes the port). Put the phone on a tripod with the front camera towards you, at eye level, about 40–60 cm away.

Check the line at the top of the page:

- **Telefon …: svarade för … s sedan · batteri …** (phone answered … s ago, battery …) means OSC works both ways.
- **Live Link: … bilder/s** (frames/s) means blendshapes arrive. It only shows in ARKit mode.

Then, for each instruction:

- **● Spela in** (record; Space or R): the phone starts recording with the instruction's id as slate and a running
  number as take. The page counts down 3–2–1, then shows a red frame and **● SPELAR IN** (recording), and the time
  counts down.
- When the time is up the take stops by itself. **■ Stoppa** (stop; Space) stops it earlier.
- The files are fetched straight away. The status line says "2/2 filer sparade" (2 of 2 files saved). A long take can
  take a while over Wi-Fi. **A new take is blocked until the files have arrived.**
- **↺ Gör om** (redo) records the same instruction again as the next take. The previous one is kept.
- **Nästa →** (next; right arrow), left arrow goes back, and **Hoppa över** (skip; S). Click the list on the left to
  pick any instruction.
- **Hämta saknade filer** (fetch missing files) asks the phone to send again any file from today that did not arrive.

A take only counts as done if the phone confirmed the stop or the RTSP recording was saved. The whole list is about
12 minutes of recording, 15–20 minutes with pauses. If you restart the server on the same day, it continues where you
left off (`station_status.json` in the day's folder).

## What is saved

```
twin/private/livelinkface/<date>/
  station_status.json          which instructions are done, the phone's IP
  las_sv_1_01/                 <instruction id>_<take>
    <slate>_<take>_iPhone.mov  video and sound from the phone (via /Transport)
    <slate>_<take>_iPhone.csv  LLF's own blendshape CSV (via /Transport)
    video.mp4                  the computer's own recording of the RTSP stream (with --rtsp)
    livelink.csv               blendshapes received live, one row per frame: time, subject, frame, sub-frame, fps, 61 curves
    info.json                  the instruction, script, start/stop and countdown times, the phone's replies, received files
```

A file being received is written as `<name>.del` and renamed when it is complete.

## Checking the takes

```powershell
twin\avatarforcing\.venv\Scripts\python.exe twin/llf/kontroll.py twin/private/livelinkface/<date>
```

For each take (the phone's .mov, otherwise the computer's `video.mp4`) it measures:

- **Face:** visible in every frame (sampled at 10 frames/s), size, position and how much it moves.
- **Framing:** whether the fixed crop used in training (the same calculation as `twin/avatarforcing/trana_data.py`) fits
  in the picture.
- **Picture:** sharpness in the face, brightness, and movement in the background (a TV, for example).
- **Sound:** peak, clipping, noise floor and speech level.
- **Sync:** mouth opening (`JawOpen` in LLF's CSV) against the loudness of the sound, as the best offset in ms.
- **Frames:** dropped frames, CSV rows against video frames, and rows without face data.

It writes `kontroll.json` and `kontroll_ark.jpg` (one picture per take) in the day's folder. It needs ffmpeg, MediaPipe's
`face_landmarker.task` (from `twin/gaussian`) and the reference portrait used for training, which is private and not in
git.

## Changing the instructions

Everything is in [instruktioner.json](instruktioner.json). Each instruction has:

- `id`: becomes the slate name. Use only a–z, 0–9 and `_`.
- `titel`: the title.
- `instruktion`: what to do.
- `manus`: the script, shown in large type. Line breaks with `\n`.
- `sekunder`: how long the take lasts. 0 means you stop it yourself.

The order in the file is the order on the page. The page rereads the file all the time, so just reload it.

## The protocol (Epic's documentation)

Source: Epic, *Recording Face Animation on iOS Device*
(dev.epicgames.com/documentation/en-us/unreal-engine/recording-face-animation-on-ios-device-in-unreal-engine).

| The computer sends | Arguments | The phone replies |
|---|---|---|
| `/OSCSetSendTarget` | IP (string), port (int32) | `/OSCSetSendTargetConfirm` |
| `/AddLiveLinkAddress` | IP (string), port (int32) | – |
| `/BatteryQuery` | – | `/Battery` level (float32) |
| `/RecordStart` | slate (string), take (int32) | `/RecordStartConfirm` timecode (string) |
| `/RecordStop` | – | `/RecordStopConfirm` timecode, CSV path, MOV path (strings) |
| `/Transport` | "IP:port" (string), path (string) | connects over TCP to IP:port and sends the file |

`/Transport`: the phone opens a TCP connection to the computer and sends the file size as an int32 (big-endian), then
the file. One file per command.

Epic does not document the Live Link packets on UDP 11111. [livelink.py](livelink.py) follows the format from community
sources (version 6, 61 float32 values, big-endian). Packets that do not match are ignored. If `livelink.csv` is
missing or looks wrong while the page shows frames/s, the format may have changed.

## Testing without a phone

```powershell
python twin/llf/test_osc.py
```

It checks the OSC encoding byte for byte against the example in the OSC 1.0 specification, and the Live Link packets.

The whole flow also runs against a fake phone. It answers as LLF does according to the documentation and sends made-up
files.

```powershell
python twin/llf/falsk_telefon.py --port 9000
```

```powershell
python twin/llf/server.py --telefon 127.0.0.1 --osc-telefon 9000 --osc-lyssna 8001
```

## Manual mode (Android, or when OSC does not answer)

```powershell
python twin/llf/server.py --manuell
```

The page works the same way, but you press record in the app yourself when the countdown starts, and stop when the page
tells you. Instructions and times are saved in `info.json`. Then copy the takes from the phone to the computer and match
them to the instructions by time:

```powershell
python twin/llf/importera.py <folder with the takes> --kor
```

Without `--kor` ("run") it only shows what would be copied.

## Troubleshooting

- **"Telefon: inget svar än"** (no answer yet). Check the phone's IP and OSC port, that OSC is on in the app, that the
  app is open, and that the firewall lets Python in.
- **No `/RecordStartConfirm` within 3 s.** Check that the phone is recording and that the OSC target is set.
- **"telefonen bekräftade inte stoppet"** (the phone did not confirm the stop). The take is still in the app. Copy it by
  hand and use `importera.py`.
- **The file transfer times out** (300 s per file by default). Raise it with `--transport-timeout 900`, then use
  **Hämta saknade filer**.
- **A port is busy.** Change it with `--http-port` or `--tcp-port`. On Windows the server refuses to share a port
  silently, so you get an error instead.
