"""Ersätter MuseTalks `musetalk/utils/preprocessing.py` med MediaPipe.

Originalet kräver mmpose/mmcv (DWPose) och S3FD, som inte går att bygga på AMD/Windows.
MuseTalk behöver bara en ansiktsruta per bild: bredden från käklinjen, nederkanten vid hakan
och överkanten lika långt ovanför näsan (iBUG-punkt 29) som hakan ligger under den.
Samma funktioner och samma returvärden som originalet.
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from tqdm import tqdm

TASK = Path(__file__).resolve().parent.parent / "gaussian" / "face_landmarker.task"

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
BRIDGE, NOSE_TIP, CHIN = 168, 4, 152

coord_placeholder = (0.0, 0.0, 0.0, 0.0)

_landmarker = None


def _detect(frame):
    global _landmarker
    if _landmarker is None:
        _landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(TASK)), num_faces=1))
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    res = _landmarker.detect(img)
    if not res.face_landmarks:
        return None
    h, w = frame.shape[:2]
    return np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]])


def read_imgs(img_list):
    print("reading images...")
    return [cv2.imread(p) for p in tqdm(img_list)]


def face_box(p, upperbondrange=0):
    """Ansiktsrutan (x1, y1, x2, y2) som MuseTalk räknar den från DWPose, ur MediaPipes 478 punkter."""
    # iBUG 27–30 ligger jämnt fördelade från näsroten till nästippen; 29 är två tredjedelar ned.
    nose29 = p[BRIDGE] + (p[NOSE_TIP] - p[BRIDGE]) * 2 / 3
    nose29[1] += upperbondrange
    jaw = p[FACE_OVAL][p[FACE_OVAL][:, 1] >= p[BRIDGE][1]]
    chin_y = p[CHIN][1]
    upper = max(0, nose29[1] - (chin_y - nose29[1]))
    return int(jaw[:, 0].min()), int(upper), int(jaw[:, 0].max()), int(chin_y)


def get_landmark_and_bbox(img_list, upperbondrange=0):
    frames = read_imgs(img_list)
    coords_list = []
    print("ansiktsrutor med MediaPipe...")
    for frame in tqdm(frames):
        p = _detect(frame)
        if p is None:
            coords_list.append(coord_placeholder)
            continue
        x1, y1, x2, y2 = face_box(p, upperbondrange)
        h, w = frame.shape[:2]
        coords_list.append((max(0, x1), y1, min(w, x2), min(h, y2)))
    missing = sum(c == coord_placeholder for c in coords_list)
    if missing:
        # bilder utan ansikte (profil, hand framför ansiktet): närmaste bilds ruta, så att masker och latenter går
        # att räkna (MuseTalk kraschar på tomma rutor). Munnen blir ändå bara synlig där ansiktet syns.
        ok = [i for i, c in enumerate(coords_list) if c != coord_placeholder]
        for i, c in enumerate(coords_list):
            if c == coord_placeholder and ok:
                coords_list[i] = coords_list[min(ok, key=lambda j: abs(j - i))]
        print(f"Varning: inget ansikte i {missing} av {len(frames)} bilder (närmaste ruta används)")
    return coords_list, frames


def get_bbox_range(img_list, upperbondrange=0):
    return f"Total frame: {len(img_list)}, bbox_shift {upperbondrange} (MediaPipe)"
