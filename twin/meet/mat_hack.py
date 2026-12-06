"""Mäter hack i tvillingens svar utan Meet: kör demofrågorna (med Sams bilder) mot /api/rt som mötesroboten gör, och
spelar upp paketen i en simulerad mötessida (samma schemaläggning som sida.js: varje paket direkt efter det förra).

Två sorters hack räknas:
  frysning  ett paket kom efter att det förra hade spelats klart: bild och ljud står still (stall)
  lucka     tystnad mitt i talet längre än --lucka s (tankepaus efter "Hmm, so..." eller mellan meningar)

  python twin/meet/mat_hack.py [--fragor twin/meet/fragor_demo3.txt] [--scener DIR] [--buffert 0.05] [--bara 2,7]

Scenbilderna (whiteboard.png, kod.png ...) ritas av scener.js; utan --scener skickas ingen bild."""
import argparse
import base64
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def jpeg(p: Path) -> str | None:
    if not p.exists():
        return None
    from PIL import Image
    b = io.BytesIO()
    Image.open(p).convert("RGB").save(b, "JPEG", quality=80)
    return base64.b64encode(b.getvalue()).decode()


def tysta_luckor(pcm: np.ndarray, sr: int, min_s: float) -> list[tuple[float, float]]:
    """Tysta sträckor (RMS per 20 ms under tröskeln) längre än min_s, mellan första och sista ljudet."""
    hop = sr // 50
    n = len(pcm) // hop
    if n == 0:
        return []
    rms = np.sqrt((pcm[: n * hop].astype(np.float32).reshape(n, hop) ** 2).mean(axis=1))
    tal = rms > 300
    if not tal.any():
        return []
    a, b = np.argmax(tal), n - np.argmax(tal[::-1])
    out, start = [], None
    for i in range(a, b):
        if not tal[i] and start is None:
            start = i
        elif tal[i] and start is not None:
            if (i - start) / 50 >= min_s:
                out.append((round(start / 50, 2), round((i - start) / 50, 2)))
            start = None
    return out


def kor(server: str, text: str, sprak: str, bild: str | None, buffert: float, lucka: float) -> dict:
    body = {"text": text, "vem": "publik", "kanal": "meet", "frame": 0, "skarm": {"w": 600, "h": 600}, "sprak": sprak}
    if bild:
        body["bild"] = bild
    req = urllib.request.Request(f"{server}/api/rt", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    tl = []
    slut, frys, frysningar, ljud, forsta, done, texter = None, 0.0, [], [], None, {}, []
    with urllib.request.urlopen(req, timeout=180) as r:
        for rad in r:
            if not rad.strip():
                continue
            ev = json.loads(rad)
            nu = time.perf_counter() - t0
            if ev.get("type") == "av" and (ev.get("audio") or ev.get("frames")):
                a = np.frombuffer(base64.b64decode(ev["audio"]), np.int16) if ev.get("audio") else np.zeros(0, np.int16)
                dur = max(len(a) / (ev.get("sr") or 24000), len(ev.get("frames") or []) / 25)
                if slut is None:
                    forsta, slut = nu, nu + buffert
                elif nu > slut:  # paketet kom för sent: allt stod still så här länge
                    frysningar.append((round(slut - forsta, 2), round(nu - slut, 3)))
                    frys += nu - slut
                    slut = nu
                slut += dur
                ljud.append(a)
                if ev.get("text"):
                    texter.append(ev["text"])
            elif ev.get("type") == "done":
                done = ev.get("marks") or {}
                tl = ev.get("tidslinje") or []
    pcm = np.concatenate(ljud) if ljud else np.zeros(0, np.int16)
    return {"forsta_s": round(forsta or 0, 2), "langd_s": round(len(pcm) / 24000, 1),
            "frysningar": [f for f in frysningar if f[1] >= 0.02], "frys_s": round(frys, 2),
            "luckor": tysta_luckor(pcm, 24000, lucka), "fyllnad_s": done.get("fyllnad_s", 0),
            "forsta_ord": done.get("first_token"), "llm_klar": done.get("llm_klar"), "text": " ".join(texter), "tidslinje": tl,
            "fras1_ut": done.get("fras1_ut"), "rost_forsta": done.get("rost_forsta"),
            "kvar_s": (slut or 0) - (time.perf_counter() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fragor", default=str(HERE / "fragor_demo3.txt"))
    ap.add_argument("--scener", default="")
    ap.add_argument("--server", default="http://127.0.0.1:8790")
    ap.add_argument("--buffert", type=float, default=0.05, help="s i mottagaren före första paketet (sida.js lev: ~0,05)")
    ap.add_argument("--lucka", type=float, default=0.45, help="tystnad mitt i talet som räknas som hack (s)")
    ap.add_argument("--bara", default="", help="frågenummer, t.ex. 2,7")
    ap.add_argument("--ut", default="")
    ap.add_argument("--visa", action="store_true", help="skriv röstens och fyllnadens tidslinje per svar")
    a = ap.parse_args()
    rader = [r.strip() for r in Path(a.fragor).read_text(encoding="utf-8").splitlines() if r.strip() and not r.startswith("#")]
    bara = {int(x) for x in a.bara.split(",") if x}
    alla = []
    for i, r in enumerate(rader, 1):
        if bara and i not in bara:
            continue
        m = re.match(r"^(sv|en|de)\|(?:(visa|avbryt)=([\w.]+)\|)?(.*)$", r)
        sprak, typ, arg, text = m.groups()
        bild = jpeg(Path(a.scener) / f"{arg}.png") if typ == "visa" and a.scener else None
        res = kor(a.server, text, sprak, bild, a.buffert, a.lucka)
        res.update(nr=i, fraga=text)
        alla.append(res)
        print(f"{i:2d} först {res['forsta_s']:.2f} s, {res['langd_s']:5.1f} s tal | frysningar {len(res['frysningar'])} "
              f"({res['frys_s']:.2f} s) {res['frysningar'][:4]} | luckor {res['luckor'][:4]} | fyllnad {res['fyllnad_s']} "
              f"| första ord {res['forsta_ord']} fras1 {res['fras1_ut']} röst {res['rost_forsta']} klar {res['llm_klar']}", flush=True)
        if a.visa:
            print("     ", res["tidslinje"][:14])
        time.sleep(max(0.0, res["kvar_s"]) + 1.5)  # som ett möte: Sam väntar ut svaret och frågar sedan
    n_f = sum(len(x["frysningar"]) for x in alla)
    n_l = sum(len(x["luckor"]) for x in alla)
    print(f"\nTOTALT {len(alla)} svar: {n_f} frysningar ({sum(x['frys_s'] for x in alla):.2f} s), {n_l} luckor > {a.lucka} s, "
          f"fyllnad {sum(x['fyllnad_s'] or 0 for x in alla):.1f} s, första ljud median "
          f"{sorted(x['forsta_s'] for x in alla)[len(alla) // 2]:.2f} s")
    if a.ut:
        Path(a.ut).write_text(json.dumps(alla, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
