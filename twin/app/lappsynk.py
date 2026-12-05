"""Läppsynken, mätt på en inspelning av det mötet ser (generalrepetitionens motet_ser.webm eller Meet-demons mp4).

1. Förskjutningen: munöppningen bild för bild (mediapipe Face Mesh, inre läpparna genom ansiktshöjden) mot ljudets
   energi i steg om 10 ms, korskorrelerade. Positivt = ljudet kommer före bilden.
2. Läppslut: vid varje ord som börjar på m, b eller p (Whispers ordtider) ska läpparna vara stängda just före
   vokalen. Andel ord där munöppningen inom +-2 bilder (efter förskjutningen) går under en stängd-gräns.
3. Bildrutor vid de ord som missar sparas för granskning i en egen mapp (lokalt, gitignorerad: Robins ansikte).

  brain\\.venv\\Scripts\\python.exe twin\\app\\lappsynk.py <video> [--ut mapp] [--sprak en]"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
FPS = 25


def las(video: str, tmp: Path):
    mp4, wav = tmp / "cfr.mp4", tmp / "ljud.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", f"fps={FPS}", "-an", "-c:v", "libx264", "-crf", "16",
                    str(mp4)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    import wave
    with wave.open(str(wav)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return mp4, a


def mun(mp4: Path):
    """Munöppningen per bild, räknad i Avatar Forcings venv (face_alignment och dess vikter finns där)."""
    repo = Path(__file__).resolve().parents[2]
    ut = mp4.with_suffix(".npy")
    subprocess.run([str(repo / "twin" / "avatarforcing" / ".venv" / "Scripts" / "python.exe"),
                    str(repo / "twin" / "app" / "lappsynk_mun.py"), str(mp4), str(ut)], check=True)
    return np.load(ut), None


def envelope(a: np.ndarray, hop: int = 160) -> np.ndarray:
    n = len(a) // hop
    return np.sqrt(np.array([np.mean(a[i * hop:(i + 1) * hop] ** 2) for i in range(n)]) + 1e-10)


def forskjutning(mo: np.ndarray, env: np.ndarray, fran_s: float = 0.0, till_s: float = 1e9) -> tuple[float, float, float]:
    """(förskjutning i ms, korrelation, stavelsernas förskjutning i ms) inom [fran_s, till_s]. Positivt = ljudet före
    bilden. Munöppningen interpoleras till 10 ms-steg. Den första mäter hela talets form (r ~0,4-0,5, bred topp), den
    andra bara stavelserytmen (högpass 0,5 s: smal topp, låg r); stämmer de överens är mätningen säker."""
    t_m = np.arange(len(mo)) * 40 + 20
    ok = ~np.isnan(mo)
    t = np.arange(len(env)) * 10 + 5
    m10 = np.interp(t, t_m[ok], mo[ok])
    y0 = np.log(env + 1e-4)
    inom = (t >= fran_s * 1000) & (t <= till_s * 1000)

    def bast(x, y, mask):
        b = (0, -9.0)
        for lag in range(-40, 41):  # +-400 ms
            if lag >= 0:
                a_, b_, s_ = y[:len(y) - lag], x[lag:], mask[:len(y) - lag]
            else:
                a_, b_, s_ = y[-lag:], x[:len(x) + lag], mask[-lag:]
            if s_.sum() < 200:
                continue
            c = float(np.corrcoef(a_[s_], b_[s_])[0, 1])
            if c > b[1]:
                b = (lag * 10, c)
        return b
    hp = lambda x, w=50: x - np.convolve(x, np.ones(w) / w, mode="same")
    tal = np.convolve(y0 > np.percentile(y0[inom], 50), np.ones(30) / 30, mode="same") > 0.8
    lag1, c1 = bast(m10, y0, inom)
    lag2, _ = bast(hp(m10), hp(y0), inom & tal)
    return lag1, c1, lag2


def laps(mo: np.ndarray, a: np.ndarray, lag_ms: float, sprak: str):
    """Ord som börjar på m/b/p: stängs läpparna? -> (andel, lista med missar (ord, tid, minsta öppning))."""
    from faster_whisper import WhisperModel
    m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
    segs, _ = m.transcribe(a, language=sprak, word_timestamps=True, vad_filter=True)
    ord_ = [w for s in segs for w in (s.words or [])]
    tal = mo[~np.isnan(mo)]
    stangd = np.percentile(tal, 12)  # stängda läppar: de lägsta 12 % av munöppningen under talet
    traff, miss = 0, []
    for w in ord_:
        t = w.word.strip().lower().lstrip("\"'(")
        if not t or t[0] not in "mbp":
            continue
        tid = w.start + lag_ms / 1000  # när bilden för ljudet visas
        i = int(round(tid * FPS))
        omr = mo[max(0, i - 2):i + 3]
        omr = omr[~np.isnan(omr)]
        if not len(omr):
            continue
        if omr.min() <= stangd * 1.15:
            traff += 1
        else:
            miss.append((w.word.strip(), round(w.start, 2), round(float(omr.min()), 4)))
    n = traff + len(miss)
    return (traff / n if n else 0.0), miss, float(stangd), n


def main():
    video = sys.argv[1]
    sprak = sys.argv[sys.argv.index("--sprak") + 1] if "--sprak" in sys.argv else "en"
    utdir = Path(sys.argv[sys.argv.index("--ut") + 1]) if "--ut" in sys.argv else None
    td = Path(tempfile.mkdtemp(prefix='lappsynk_'))  # mappen tas inte bort: cv2 håller filen öppen på Windows
    if True:
        mp4, a = las(video, td)
        mo, cap = mun(mp4)
        env = envelope(a)
        lag, c, lag2 = forskjutning(mo, env)
        seg_fil = Path(video).with_name(Path(video).stem + "_segment.json")
        if seg_fil.exists():  # läppsynksprovet: en mätning per försprång (intervjuare.mjs med forskjut=)
            seg = json.loads(seg_fil.read_text(encoding="utf-8"))
            for f in sorted({x["forskjut"] for x in seg if x["forskjut"] is not None}):
                delar = [x for x in seg if x["forskjut"] == f]
                res = [forskjutning(mo, env, x["start_s"], x["slut_s"]) for x in delar]
                print(f"försprång {f:4d} ms i sidan: ljudet före bilden {np.median([r[0] for r in res]):.0f} ms "
                      f"(stavelser {np.median([r[2] for r in res]):.0f} ms, r {np.median([r[1] for r in res]):.2f}, {len(delar)} svar)")
        andel, miss, stangd, n = laps(mo, a, lag, sprak)
        print(json.dumps({"bilder": len(mo), "ansikte_hittat": round(float(np.mean(~np.isnan(mo))), 3),
                          "forskjutning_ms": lag, "korrelation": round(c, 3), "stavelser_ms": lag2,
                          "lappslut_mbp": round(andel, 3), "mbp_ord": n, "missar": miss[:15]}, ensure_ascii=False, indent=1))
        if utdir and miss:  # bildrutorna vid missarna, för att granska bild för bild
            import cv2
            utdir.mkdir(parents=True, exist_ok=True)
            cap2 = cv2.VideoCapture(str(mp4))
            alla = []
            while True:
                ok, f = cap2.read()
                if not ok:
                    break
                alla.append(f)
            for ordet, t, _ in miss[:8]:
                i = int(round((t + lag / 1000) * FPS))
                rad = [cv2.resize(alla[k], (320, 180)) for k in range(max(0, i - 3), min(len(alla), i + 4))]
                if rad:
                    cv2.imwrite(str(utdir / f"miss_{t:07.2f}_{ordet.strip('.,!?')}.jpg"), np.hstack(rad))


if __name__ == "__main__":
    main()
