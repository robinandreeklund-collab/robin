"""Bygger "modellen av mig" från ett porträttfoto.

Steg:
  1. Hittar 478 ansiktspunkter (MediaPipe Face Landmarker), inklusive iris och djup (z).
  2. Lägger till ringar runt huvudet (hår/öron/hals) och ett rutnät för kropp och bakgrund.
  3. Triangulerar allt till ett nät. Munhålan lämnas öppen så att munnen kan öppnas.
  4. Räknar ut vikter för huvudrörelse, käke, mungipor, ögonbryn och andning.
  5. Skriver model.json och (valfritt) en fristående HTML-fil med bild och modell inbäddade.

Användning:
  python build_model.py FOTO.jpg --task face_landmarker.task --out private/
"""

import argparse
import base64
import io
import json
import math
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps
from scipy.spatial import Delaunay

# --- MediaPipe-index -------------------------------------------------------
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]
INNER_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
INNER_LOWER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
OUTER_UPPER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
OUTER_LOWER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
# Ögon: övre och undre ögonlock, matchade punkt för punkt (hörn utelämnade).
L_EYE_UP = [246, 161, 160, 159, 158, 157, 173]
L_EYE_LO = [7, 163, 144, 145, 153, 154, 155]
L_EYE_CORNERS = [33, 133]
L_LID_SKIN = [247, 30, 29, 27, 28, 56, 190]
R_EYE_UP = [466, 388, 387, 386, 385, 384, 398]
R_EYE_LO = [249, 390, 373, 374, 380, 381, 382]
R_EYE_CORNERS = [263, 362]
R_LID_SKIN = [467, 260, 259, 257, 258, 286, 414]
L_IRIS = [468, 469, 470, 471, 472]
R_IRIS = [473, 474, 475, 476, 477]
L_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
R_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]


def detect(path, task):
    opts = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=task), num_faces=1)
    det = vision.FaceLandmarker.create_from_options(opts)
    res = det.detect(mp.Image.create_from_file(str(path)))
    if not res.face_landmarks:
        raise SystemExit("Hittade inget ansikte i bilden.")
    return res.face_landmarks[0]


def inside_poly_np(p, poly, margin=0.0):
    x, y = p
    ins = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1:
            ins = not ins
    if not ins or margin <= 0:
        return ins
    # avstånd till kanten
    d = min(np.linalg.norm(np.array(p) - (a + np.clip(np.dot(np.array(p) - a, b - a) / (np.dot(b - a, b - a) + 1e-9), 0, 1) * (b - a)))
            for a, b in zip(poly, np.roll(poly, -1, axis=0)))
    return d > margin


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def build(photo, task, max_side=1400):
    img = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    tmp = io.BytesIO()
    img.save(tmp, "PNG")
    tmp_path = Path(photo).with_suffix(".twin-tmp.png")
    tmp_path.write_bytes(tmp.getvalue())
    try:
        lms = detect(tmp_path, task)
    finally:
        tmp_path.unlink(missing_ok=True)

    W, H = img.size
    face = np.array([[p.x * W, p.y * H, p.z * W] for p in lms])  # x, y, djup (px)
    oval = face[FACE_OVAL, :2]
    c = oval.mean(axis=0)
    face_w = np.ptp(oval[:, 0])
    face_h = np.ptp(oval[:, 1])
    chin_y = face[152, 1]
    top_y = face[10, 1]

    # --- ringar runt huvudet --------------------------------------------
    def ring(scale_side, scale_up, scale_down):
        pts = []
        for p in oval:
            d = p - c
            n = d / (np.linalg.norm(d) + 1e-6)
            s = scale_side + (scale_up - scale_side) * max(0.0, -n[1]) + (scale_down - scale_side) * max(0.0, n[1])
            q = c + d * s
            pts.append([np.clip(q[0], 1, W - 2), np.clip(q[1], 1, H - 2)])
        return np.array(pts)

    ring1 = ring(1.18, 1.55, 1.12)   # hår, öron, hals
    ring2 = ring(1.55, 2.0, 1.45)    # övergång till bakgrund/axlar

    # --- rutnät för bakgrund och kropp ------------------------------------
    grid = []
    nx, ny = 9, 12
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = i / nx * (W - 1), j / ny * (H - 1)
            edge = i in (0, nx) or j in (0, ny)
            # Undvik rutnätspunkter inne i huvudet (ring2 täcker det).
            inside = ((x - c[0]) / (face_w * 0.95)) ** 2 + ((y - c[1]) / (face_h * 1.0)) ** 2 < 1.0
            if edge or not inside:
                grid.append([x, y])
    grid = np.array(grid)

    # --- extra punkter runt iris (flyttas stelt med blicken) ----------------
    def eye_poly(up, lo, cor):
        top = [cor[0]] + up + [cor[1]]
        return face[top + lo[::-1], :2]

    iris_extra, iris_groups = [], []
    for iris, up, lo, cor in ((L_IRIS, L_EYE_UP, L_EYE_LO, L_EYE_CORNERS),
                              (R_IRIS, R_EYE_UP, R_EYE_LO, R_EYE_CORNERS)):
        ctr = face[iris[0], :2]
        R = np.mean([np.linalg.norm(face[i, :2] - ctr) for i in iris[1:]])
        poly = eye_poly(up, lo, cor)
        grp = list(iris)
        for rr in (1.0, 1.35):
            for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                q = ctr + rr * R * np.array([np.cos(a), np.sin(a)])
                if inside_poly_np(q, poly, margin=1.5):
                    grp.append(len(face) + len(iris_extra))
                    iris_extra.append(q)
        iris_groups.append(grp)
    iris_extra = np.array(iris_extra).reshape(-1, 2)

    n_face = len(face)
    pts2d = np.vstack([face[:, :2], iris_extra, ring1, ring2, grid])
    kind = ([0] * (n_face + len(iris_extra)) + [1] * len(ring1) + [2] * len(ring2) + [3] * len(grid))
    depth = np.concatenate([
        face[:, 2],
        np.full(len(iris_extra), float(np.mean(face[L_IRIS + R_IRIS, 2]))),
        np.full(len(ring1), face_w * 0.35),   # bakom ansiktsplanet: öron/bakhuvud
        np.full(len(ring2), face_w * 0.35),
        np.zeros(len(grid)),
    ])

    # --- vikter --------------------------------------------------------
    x, y = pts2d[:, 0], pts2d[:, 1]
    kind = np.array(kind)

    # Huvudrörelse
    w_head = np.zeros(len(pts2d))
    w_head[kind == 0] = 1.0
    below = y > chin_y
    w_head[(kind == 1)] = np.where(below[kind == 1], 0.55, 1.0)
    w_head[(kind == 2)] = np.where(below[kind == 2], 0.08, 0.3)

    # Käke
    m_inner = face[INNER_UPPER + INNER_LOWER, :2].mean(axis=0)
    t = (y - m_inner[1]) / (chin_y - m_inner[1])
    fv = smoothstep(-0.02, 0.35, t) * np.where(t > 1.25, np.clip(1 - (t - 1.25) / 0.9, 0.25, 1), 1)
    fh = np.exp(-((x - m_inner[0]) / (0.55 * face_w)) ** 2)
    w_jaw = fv * fh
    w_jaw[kind == 1] *= 0.45
    w_jaw[kind >= 2] = 0
    w_jaw[INNER_UPPER] = 0
    w_jaw[OUTER_UPPER] = 0
    w_jaw[INNER_LOWER[1:-1]] = 1
    w_jaw[OUTER_LOWER[1:-1]] = 1
    w_jaw[[78, 308, 61, 291]] = 0.45

    # --- triangulera med munnen "öppnad" så att munhålan blir egna trianglar
    # Öppna med samma käkvikter som animationen använder, så att läpparnas
    # punktringar behåller sin ordning och munhålan blir egna trianglar.
    tri_pts = pts2d.copy()
    tri_pts[:, 1] += w_jaw * face_h * 0.05
    tri = Delaunay(tri_pts).simplices

    cavity_poly = tri_pts[INNER_UPPER + INNER_LOWER[-2:0:-1]]

    def inside_poly(p, poly):
        x, y = p
        ins = False
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1:
                ins = not ins
        return ins

    upper_only = set(INNER_UPPER[1:-1])
    lower_only = set(INNER_LOWER[1:-1])
    keep = []
    for t in tri:
        ts = set(int(v) for v in t)
        spans = bool(ts & upper_only) and bool(ts & lower_only)
        if spans or inside_poly(tri_pts[t].mean(axis=0), cavity_poly):
            continue
        keep.append(t.tolist())

    # Mungipor (bredd/leende)
    mouth_half = abs(face[291, 0] - face[61, 0]) / 2
    w_mouth = (np.exp(-((y - m_inner[1]) / (0.07 * face_h)) ** 2)
               * np.exp(-((x - m_inner[0]) / (0.45 * face_w)) ** 2))
    w_mouth[kind >= 2] = 0

    # Ögonbryn
    brow_c = [face[L_BROW, :2].mean(axis=0), face[R_BROW, :2].mean(axis=0)]
    eye_top = min(face[L_EYE_UP, 1].min(), face[R_EYE_UP, 1].min())
    w_brow = np.zeros(len(pts2d))
    for bc in brow_c:
        g = np.exp(-((x - bc[0]) / (0.16 * face_w)) ** 2 - ((y - bc[1]) / (0.09 * face_h)) ** 2)
        w_brow = np.maximum(w_brow, g)
    w_brow *= smoothstep(eye_top + 2, eye_top - face_h * 0.05, y)
    w_brow[kind >= 2] = 0

    # Andning (kropp under hakan)
    w_body = np.clip((y - chin_y) / (H - chin_y), 0, 1)
    w_body = np.where(y > chin_y, 1 - w_body, 0) * (kind >= 1)

    r = lambda a: [round(float(v), 2) for v in a]
    model = {
        "version": 1,
        "W": W, "H": H,
        "nFace": n_face,
        "x": r(x), "y": r(y), "d": r(depth),
        "tri": keep,
        "wHead": r(w_head), "wJaw": r(w_jaw), "wMouth": r(w_mouth),
        "wBrow": r(w_brow), "wBody": r(w_body),
        "face": {
            "cx": float(c[0]), "cy": float(c[1]), "w": float(face_w), "h": float(face_h),
            "chinY": float(chin_y), "topY": float(top_y),
            "mouthX": float(m_inner[0]), "mouthY": float(m_inner[1]), "mouthHalf": float(mouth_half),
        },
        "idx": {
            "innerUpper": INNER_UPPER, "innerLower": INNER_LOWER,
            "outerUpper": OUTER_UPPER, "outerLower": OUTER_LOWER,
            "lEyeUp": L_EYE_UP, "lEyeLo": L_EYE_LO, "lEyeCorners": L_EYE_CORNERS, "lLidSkin": L_LID_SKIN,
            "rEyeUp": R_EYE_UP, "rEyeLo": R_EYE_LO, "rEyeCorners": R_EYE_CORNERS, "rLidSkin": R_LID_SKIN,
            "lIris": iris_groups[0], "rIris": iris_groups[1],
        },
    }
    return img, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--task", required=True, help="face_landmarker.task (MediaPipe)")
    ap.add_argument("--out", default="private")
    ap.add_argument("--template", default=str(Path(__file__).with_name("index.html")))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img, model = build(args.photo, args.task)

    img.save(out / "photo.jpg", "JPEG", quality=92)
    (out / "model.json").write_text(json.dumps(model, separators=(",", ":")))

    # Fristående HTML (bild + modell inbäddade) – fungerar utan server.
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    html = Path(args.template).read_text()
    inject = (f"<script>window.TWIN_MODEL={json.dumps(model, separators=(',', ':'))};"
              f"window.TWIN_IMAGE='data:image/jpeg;base64,{b64}';</script>")
    html = html.replace("<!--TWIN_EMBED-->", inject)
    (out / "tvilling.html").write_text(html)
    print(f"Klart: {len(model['x'])} punkter, {len(model['tri'])} trianglar -> {out}/")


if __name__ == "__main__":
    main()
