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
import tempfile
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


def detect(path, task, num_faces=1):
    opts = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=task), num_faces=num_faces)
    det = vision.FaceLandmarker.create_from_options(opts)
    res = det.detect(mp.Image.create_from_file(str(path)))
    if not res.face_landmarks:
        raise SystemExit("Hittade inget ansikte i bilden.")
    return res.face_landmarks if num_faces > 1 else res.face_landmarks[0]


def load_image(path, max_side):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return img


def landmarks_of(img, task, num_faces=1):
    tmp_path = Path(tempfile.gettempdir()) / f"twin-{id(img)}.png"  # /tmp finns inte på Windows
    img.save(tmp_path, "PNG")
    try:
        return detect(tmp_path, task, num_faces)
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_teeth(photo, task, target_face):
    """Klipper ut munnens insida (tänderna) ur ett leende foto av samma person.

    Tänderna skalas till målfotots storlek och färgkorrigeras mot målfotots hud.
    Returnerar en RGBA-bild och kurvorna för övre/undre inre läpp i bildens koordinater.
    """
    from PIL import ImageDraw, ImageFilter
    img = load_image(photo, 2400)
    faces = landmarks_of(img, task, num_faces=4)
    best = None
    for fl in faces:
        P = np.array([[p.x * img.width, p.y * img.height] for p in fl])
        w = np.linalg.norm(P[308] - P[78])
        opening = P[14, 1] - P[13, 1]
        if best is None or w * max(opening, 0) > best[0]:
            best = (w * max(opening, 0), P)
    P = best[1]
    if P[14, 1] - P[13, 1] < 8:
        raise SystemExit("Tandfotot: hittade ingen öppen mun med synliga tänder.")

    # Rotera så att mungiporna ligger vågrätt, skala till målets munbredd.
    ang = math.degrees(math.atan2(P[308, 1] - P[78, 1], P[308, 0] - P[78, 0]))
    tw = np.linalg.norm(target_face[308, :2] - target_face[78, :2])
    sw = np.linalg.norm(P[308] - P[78])
    scale = tw / sw
    poly = P[INNER_UPPER + INNER_LOWER[-2:0:-1]]
    x0, y0 = poly.min(axis=0) - 12
    x1, y1 = poly.max(axis=0) + 12
    ctr = np.array([(x0 + x1) / 2, (y0 + y1) / 2])

    def tf(pts):  # källbild -> utklippets koordinater
        a = math.radians(-ang)
        d = pts - ctr
        r = np.stack([d[:, 0] * math.cos(a) - d[:, 1] * math.sin(a),
                      d[:, 0] * math.sin(a) + d[:, 1] * math.cos(a)], axis=1)
        return r * scale

    crop = img.crop((int(x0) - 40, int(y0) - 40, int(x1) + 40, int(y1) + 40))
    off = np.array([int(x0) - 40, int(y0) - 40])
    crop = crop.rotate(ang, resample=Image.BICUBIC, center=tuple(ctr - off), expand=False)
    cw, ch = crop.size
    crop = crop.resize((max(1, round(cw * scale)), max(1, round(ch * scale))), Image.LANCZOS)
    origin = (ctr - off) * scale  # var ctr hamnar i det skalade utklippet

    up = tf(P[INNER_UPPER]) + origin
    lo = tf(P[INNER_LOWER]) + origin
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in np.vstack([up, lo[-2:0:-1]])], fill=255)
    mask = mask.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(1.2))

    # Färgkorrigering: solljus och gulstick bort, mot en naturlig elfenbensvit i
    # målfotots neutrala ljus. Behåller ljusheten (tandkonturer/skuggor) men tar
    # bort det mesta av den ursprungliga färgtonen.
    arr = np.asarray(crop).astype(np.float32)
    m = np.asarray(mask) > 128
    lum = arr.mean(axis=2, keepdims=True)
    bright = np.percentile(lum[m], 85)
    k = 226.0 / max(bright, 1.0)
    tint = np.array([1.0, 0.965, 0.905], dtype=np.float32)
    arr = np.clip(lum * k * tint + (arr - lum) * 0.2, 0, 255)
    out = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
    out.putalpha(mask)
    return out, up, lo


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


def build(photo, task, max_side=1400, teeth_photo=None):
    img = load_image(photo, max_side)
    lms = landmarks_of(img, task)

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
    fv = smoothstep(-0.02, 0.2, t) * np.where(t > 1.25, np.clip(1 - (t - 1.25) / 0.9, 0.25, 1), 1)
    fh = np.exp(-((x - m_inner[0]) / (0.55 * face_w)) ** 2)
    w_jaw = fv * fh
    w_jaw[kind == 1] *= 0.45
    w_jaw[kind >= 2] = 0
    w_jaw[INNER_UPPER] = 0
    w_jaw[OUTER_UPPER] = 0
    # Hela underläppen (alla punktringar) följer käken fullt, annars korsar ringarna varandra.
    lower_lip = [146, 91, 181, 84, 17, 314, 405, 321, 375,
                 95, 88, 178, 87, 14, 317, 402, 318, 324,
                 96, 89, 179, 86, 15, 316, 403, 319, 325,
                 77, 90, 180, 85, 16, 315, 404, 320, 307]
    w_jaw[lower_lip] = 1
    w_jaw[[62, 76, 292, 306, 183, 407]] = np.minimum(w_jaw[[62, 76, 292, 306, 183, 407]], 0.3)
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

    teeth_img = None
    if teeth_photo:
        teeth_img, t_up, t_lo = extract_teeth(teeth_photo, task, face)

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
    if teeth_img is not None:
        model["teeth"] = {
            "w": teeth_img.width, "h": teeth_img.height,
            "up": [[round(float(a), 2), round(float(b), 2)] for a, b in t_up],
            "lo": [[round(float(a), 2), round(float(b), 2)] for a, b in t_lo],
        }
    return img, model, teeth_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--task", required=True, help="face_landmarker.task (MediaPipe)")
    ap.add_argument("--teeth", help="Foto där du ler med synliga tänder (valfritt)")
    ap.add_argument("--out", default="private")
    ap.add_argument("--template", default=str(Path(__file__).with_name("index.html")))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img, model, teeth = build(args.photo, args.task, teeth_photo=args.teeth)

    img.save(out / "photo.jpg", "JPEG", quality=92)
    (out / "model.json").write_text(json.dumps(model, separators=(",", ":")))

    # Fristående HTML (bild + modell inbäddade) – fungerar utan server.
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    html = Path(args.template).read_text()
    teeth_js = ""
    if teeth is not None:
        teeth.save(out / "teeth.png")
        tb = io.BytesIO()
        teeth.save(tb, "PNG")
        teeth_js = f"window.TWIN_TEETH='data:image/png;base64,{base64.b64encode(tb.getvalue()).decode()}';"
    inject = (f"<script>window.TWIN_MODEL={json.dumps(model, separators=(',', ':'))};"
              f"window.TWIN_IMAGE='data:image/jpeg;base64,{b64}';{teeth_js}</script>")
    html = html.replace("<!--TWIN_EMBED-->", inject)
    (out / "tvilling.html").write_text(html)
    print(f"Klart: {len(model['x'])} punkter, {len(model['tri'])} trianglar -> {out}/")


if __name__ == "__main__":
    main()
