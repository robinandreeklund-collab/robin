"""Inspelningsläget: mobilen spelar in avatarvideon (twin/INSPELNING.md) och servern tar emot den bit för bit.

  GET  /inspelning                         sidan (inspelning.html), öppnas i mobilen via https://<datorn>:8790/inspelning
  POST /api/inspelning/koll      (jpeg)    kamerakoll före start: ansiktets storlek/läge, ljus, motljus, skärpa ->
                                           {"ok", "tips": [...], "matt": {...}}
  POST /api/inspelning/bit?id=X&n=N&typ=T  en bit av videon (MediaRecorder), läggs till i filen i ordning
  POST /api/inspelning/klar?id=X  (json)   stegens tidsmarkeringar + info -> sparas bredvid videon

Allt sparas i twin/private/video/ (gitignorerat, laddas aldrig upp någonstans).

HTTPS: mobilens webbläsare ger bara kameran till säkra sidor. server.py lyssnar med både http och https på samma
port (tittar på första byten); certifikatet är självsignerat och skapas här första gången (brain/data/cert/).
"""
import json
import re
import ssl
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
VIDEO = REPO / "twin" / "private" / "video"
CERT = REPO / "brain" / "data" / "cert"
TASK = REPO / "twin" / "gaussian" / "face_landmarker.task"
OPENSSL = r"C:\Program Files\Git\usr\bin\openssl.exe"

_lock = threading.Lock()
_next = {}       # id -> nästa bitnummer som får skrivas
_pending = {}    # id -> {n: bytes} bitar som kom i fel ordning
_lm = None


# ---------- HTTPS ----------

def lan_ips():
    import socket
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.1.1", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
        ips.add(info[4][0])
    return sorted(ip for ip in ips if not ip.startswith("127."))


def ssl_context():
    """Självsignerat certifikat för datorns IP-adresser (skapas en gång, giltigt i 10 år)."""
    CERT.mkdir(parents=True, exist_ok=True)
    crt, key = CERT / "tvilling.crt", CERT / "tvilling.key"
    if not crt.exists():
        san = ",".join(["DNS:localhost", "IP:127.0.0.1"] + [f"IP:{ip}" for ip in lan_ips()])
        subprocess.run([OPENSSL, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                        "-keyout", str(key), "-out", str(crt), "-subj", "/CN=Tvillingen",
                        "-addext", f"subjectAltName={san}"], check=True, capture_output=True)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(crt), str(key))
    return ctx


# ---------- kamerakoll ----------

def _landmarker():
    global _lm
    if _lm is None:
        import mediapipe as mp  # noqa: F401
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        _lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(TASK)), num_faces=1,
            output_facial_transformation_matrixes=True))
    return _lm


def koll(jpeg: bytes) -> dict:
    """Säger vad som behöver ändras innan inspelningen, i den ordning det spelar roll."""
    import mediapipe as mp
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "tips": ["Jag får ingen bild från kameran."], "matt": {}}
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    with _lock:
        res = _landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if not res.face_landmarks:
        return {"ok": False, "tips": ["Jag ser inget ansikte. Sätt dig framför kameran och titta in i den."],
                "matt": {"ljus": float(gray.mean())}}
    p = np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]])
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    fh, cx, cy = (y1 - y0) / h, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
    face = gray[int(max(0, y0)):int(y1), int(max(0, x0)):int(x1)]
    ljus = float(face.mean())
    bak = float(np.delete(gray, np.s_[int(max(0, y0)):int(y1)], axis=0).mean()) if y1 - y0 < h else ljus
    skarpa = float(cv2.Laplacian(cv2.resize(face, (256, 256)), cv2.CV_64F).var())
    left, right = float(gray[int(y0):int(y1), int(x0):int(cx * w)].mean()), float(gray[int(y0):int(y1), int(cx * w):int(x1)].mean())
    from scipy.spatial.transform import Rotation
    yaw, pitch, roll = Rotation.from_matrix(np.array(res.facial_transformation_matrixes[0])[:3, :3]).as_euler("yxz", degrees=True)
    tips = []
    if fh < 0.22:
        tips.append("Flytta kameran närmare dig.")
    elif fh > 0.50:
        tips.append("Flytta kameran lite längre bort.")
    if not 0.38 <= cx <= 0.62:  # höger/vänster beror på vilken kamera, så säg det enkelt
        tips.append("Sätt dig mer mitt framför kameran.")
    if y0 / h < 0.06:
        tips.append("Det behövs lite luft ovanför huvudet. Sänk kameran eller luta den nedåt lite.")
    elif cy > 0.55:
        tips.append("Ansiktet är för långt ner. Höj kameran till ögonhöjd.")
    if ljus < 70:
        tips.append("Det är för mörkt. Tänd en lampa bakom kameran eller sätt dig vänd mot ett fönster.")
    elif ljus > 215:
        tips.append("Ansiktet är överexponerat. Dämpa ljuset lite.")
    if bak > ljus + 45:
        tips.append("Motljus: det är ljusare bakom dig än på ansiktet. Vänd dig så att ljuset kommer framifrån.")
    if abs(left - right) > 40:
        tips.append("Ena sidan av ansiktet är mycket mörkare. Försök få jämnare ljus framifrån.")
    if abs(yaw) > 12 or abs(pitch) > 15:
        tips.append("Titta rakt in i kameralinsen.")
    if skarpa < 25 and not tips:
        tips.append("Bilden är suddig. Torka av linsen och tryck på ditt ansikte i bilden för att fokusera.")
    m = dict(ansikte=round(fh, 2), x=round(cx, 2), y=round(cy, 2), ljus=round(ljus), bak=round(bak), skarpa=round(skarpa),
             vridning=round(float(yaw)), lutning=round(float(pitch)), bredd=w, hojd=h)
    return {"ok": not tips, "tips": tips or ["Allt ser bra ut!"], "matt": m}


# ---------- uppladdning ----------

def _safe(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z_-]", "", s)[:40]


def ext_for(typ: str) -> str:
    return ".mp4" if "mp4" in typ else ".webm"


def bit(rid: str, n: int, typ: str, data: bytes) -> dict:
    """Bitarna skrivs i ordning; en bit som kommer för tidigt väntar tills föregående har kommit."""
    rid = _safe(rid)
    VIDEO.mkdir(parents=True, exist_ok=True)
    f = VIDEO / f"inspelning_{rid}{ext_for(typ)}"
    with _lock:
        nxt = _next.setdefault(rid, 0)
        if n < nxt:
            return {"ok": True, "dubblett": True, "bytes": f.stat().st_size if f.exists() else 0}
        _pending.setdefault(rid, {})[n] = data
        with open(f, "ab") as out:
            while _next[rid] in _pending[rid]:
                out.write(_pending[rid].pop(_next[rid]))
                _next[rid] += 1
        return {"ok": True, "bytes": f.stat().st_size, "vantar": len(_pending[rid])}


def klar(rid: str, info: dict) -> dict:
    rid = _safe(rid)
    files = list(VIDEO.glob(f"inspelning_{rid}.*"))
    video = next((f for f in files if f.suffix in (".mp4", ".webm")), None)
    info["sparad"] = time.strftime("%Y-%m-%d %H:%M:%S")
    info["video"] = video.name if video else None
    info["bytes"] = video.stat().st_size if video else 0
    with _lock:
        info["saknade_bitar"] = len(_pending.get(rid, {}))
    (VIDEO / f"inspelning_{rid}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"inspelning klar: {info['video']} ({info['bytes'] / 1e6:.0f} MB, {len(info.get('steg', []))} steg)", flush=True)
    return {"ok": True, "video": info["video"], "mb": round(info["bytes"] / 1e6, 1)}
