"""Kollar en inspelning från mobilen (inspelningsläget): bildfrekvens/tappade bildrutor, och per steg ansiktets
storlek, ljus, skärpa, munöppning och huvudvridning. Sparar en bild per stegtyp för att titta på.

  brain\\.venv\\Scripts\\python.exe twin\\eval\\kolla_inspelning.py twin\\private\\video\\inspelning_<id>.mp4
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
TASK = str(HERE.parent / "gaussian" / "face_landmarker.task")


def frame_times(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", video], capture_output=True, text=True).stdout.split()
    return np.sort(np.array([float(x) for x in out if x not in ("", "N/A")]))


def main(video):
    sys.stdout.reconfigure(encoding="utf-8")
    meta = json.loads(Path(video).with_suffix(".json").read_text(encoding="utf-8"))
    t = frame_times(video)
    dt = np.diff(t)
    print(f"bildrutor {len(t)}, {len(t) / (t[-1] - t[0]):.2f} bilder/s i snitt, median {1 / np.median(dt):.1f}, "
          f"luckor >50 ms: {int((dt > 0.05).sum())}, >100 ms: {int((dt > 0.1).sum())}, längsta {dt.max() * 1000:.0f} ms")
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=TASK), num_faces=1,
        output_facial_transformation_matrixes=True, output_face_blendshapes=True))
    cap = cv2.VideoCapture(video)
    out_dir = Path(video).parent.parent / "eval" / "inspelning"
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    rows = []
    for s in meta["steg"]:
        mid = (s["start"] + s["slut"]) / 2
        vals = []
        for tt in np.linspace(s["start"] + 0.3, s["slut"] - 0.2, 5):
            cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000)
            ok, fr = cap.read()
            if not ok:
                continue
            h, w = fr.shape[:2]
            small = cv2.resize(fr, (w // 3, h // 3))
            r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            if not r.face_landmarks:
                vals.append(None)
                continue
            p = np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]])
            x0, y0 = p.min(0); x1, y1 = p.max(0)
            face = cv2.cvtColor(fr[int(y0):int(y1), int(x0):int(x1)], cv2.COLOR_BGR2GRAY)
            bs = {c.category_name: c.score for c in r.face_blendshapes[0]}
            yaw, pitch, roll = Rotation.from_matrix(np.array(r.facial_transformation_matrixes[0])[:3, :3]).as_euler("yxz", degrees=True)
            vals.append(dict(fh=(y1 - y0) / h, top=y0 / h, cx=(x0 + x1) / 2 / w, ljus=face.mean(),
                             skarpa=cv2.Laplacian(cv2.resize(face, (256, 256)), cv2.CV_64F).var(),
                             jaw=bs.get("jawOpen", 0), yaw=yaw, pitch=pitch, roll=roll))
        ok_vals = [v for v in vals if v]
        if not ok_vals:
            rows.append((s["id"], "INGET ANSIKTE"))
            print(f"{s['id']:18} INGET ANSIKTE")
            continue
        m = {k: float(np.mean([v[k] for v in ok_vals])) for k in ok_vals[0]}
        mx = {k: float(np.max(np.abs([v[k] for v in ok_vals]))) for k in ("yaw", "pitch", "roll", "jaw")}
        print(f"{s['id']:18} {s['typ']:7} ansikte {m['fh']:.2f} topp {m['top']:.2f} x {m['cx']:.2f} ljus {m['ljus']:.0f} "
              f"skärpa {m['skarpa']:.0f} mun {m['jaw']:.2f} (max {mx['jaw']:.2f}) vrid max {mx['yaw']:.0f}/{mx['pitch']:.0f}/{mx['roll']:.0f}"
              f"{'' if len(ok_vals) == len(vals) else f'  ({len(vals) - len(ok_vals)} utan ansikte)'}")
        key = s["typ"] if s["typ"] != "gest" else s["id"].rsplit("_", 1)[0]
        if key not in seen:
            seen.add(key)
            cap.set(cv2.CAP_PROP_POS_MSEC, mid * 1000)
            ok, fr = cap.read()
            if ok:
                cv2.imwrite(str(out_dir / f"{key}.jpg"), cv2.resize(fr, (540, 960)))
    print("bilder:", out_dir)


if __name__ == "__main__":
    main(sys.argv[1])
