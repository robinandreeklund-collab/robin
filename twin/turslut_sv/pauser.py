"""Alla pauser i Robins riktiga tal, som appen hör dem: underlaget för att mäta och träna turslutet.

Varje replik räknas en gång: inspelningarna från 6-7 december är till största delen våra egna tester som spelat upp äldre
repliker (321 av 552 filer), så de används inte. En replik och dess kopior får samma grupp, och grupper delas aldrig mellan
träning och test.

  samtal    repliker till tvillingen: pauserna mitt i, och slutet
  berattar  längre svar (träningsrummet): pauserna mitt i, och slutet
  fritt     fritt tal i video och telefoninspelningar: bara pauserna mitt i

För varje paus sparas röstdetektorns tystnad och bedömarens svar var 32:e ms, texten som taltolken hade, och ljudet fram till
pausen. Ut: twin/private/turslut_sv/rent/ (privat, gitignorerad).

  twin/gpu/.venv/Scripts/python.exe twin/turslut_sv/pauser.py
"""
import http.client
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

TWIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TWIN / "app"))
import lyssna  # noqa: E402
import turslut  # noqa: E402

SR = 16000
UT = TWIN / "private" / "turslut_sv" / "rent"
FRITT = ["fragor_svar_01", "fragor_svar_02", "fritt_sv_dag_01", "fritt_sv_dag_02", "fritt_sv_minne_01", "fritt_sv_minne_02"]


def las(f) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def rumsbrus(x: np.ndarray, n: int, rng) -> np.ndarray:
    """n prov tystnad byggd av filens egna tystaste 20 ms-bitar, så att slutet inte avslöjas av digital tystnad."""
    h = 320
    b = x[: len(x) // h * h].reshape(-1, h)
    e = (b ** 2).mean(1)
    b = b[e <= np.percentile(e[e > 0], 8)] if (e > 0).any() else b
    f = np.hanning(h + 1)[:h]
    ut = np.zeros(n + 2 * h, np.float32)
    for i in range(0, n + h, h // 2):
        ut[i: i + h] += b[rng.integers(len(b))] * f
    return ut[h: h + n]


def tolka(x: np.ndarray, c=[None]) -> str:
    c[0] = c[0] or http.client.HTTPConnection("127.0.0.1", 8796, timeout=60)
    c[0].request("POST", "/tolka?sid=", (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return lyssna.rensa(json.loads(c[0].getresponse().read())["text"])


def kallor():
    d = json.loads((TWIN / "private" / "turslut_sv" / "dubbletter.json").read_text())
    for f in d["unika"]:
        p = TWIN.parent / f
        if p.parent.name in ("2026-12-06", "2026-12-07"):
            continue
        j = json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) if p.with_suffix(".json").exists() else {}
        if j:
            yield ("berattar" if j.get("kalla") else "samtal"), f"{p.parent.name}_{p.stem}", p
    for t in FRITT:
        yield "fritt", t, TWIN / "private" / "livelinkface" / "2026-12-07" / t / "video.mp4"
    for p in sorted((TWIN / "private" / "video").glob("*.mp4")):
        yield "fritt", p.stem, p
    for p in sorted((TWIN / "voice" / "ljud").glob("*.mp3")):
        yield "fritt", p.stem, p


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    UT.mkdir(parents=True, exist_ok=True)
    vad, rng, rader, ljud = lyssna._vad(), np.random.default_rng(0), [], {}
    for typ, grupp, f in kallor():
        x = las(f)
        if len(x) < SR // 2:
            continue
        tal = vad(x)
        if not tal:
            continue
        if typ != "fritt":  # slutet: filens egen tystnad, sedan mer av samma rum
            x = np.concatenate([x, rumsbrus(x, 2 * SR, rng)])
        for i, t in enumerate(tal):
            slut = i == len(tal) - 1
            if slut and typ == "fritt":
                break
            # repliken börjar efter den senaste långa tystnaden (högst 20 s bakåt), som i appen
            a = i
            while a > 0 and tal[a]["start"] - tal[a - 1]["end"] < 1.6 * SR and t["end"] - tal[a - 1]["start"] < 20 * SR:
                a -= 1
            borjan = max(0, tal[a]["start"] - int(0.3 * SR))
            s, nasta = t["end"], (len(x) if slut else tal[i + 1]["start"])
            rad = []
            for ms in range(64, 704, 32):
                n = s + ms * 16
                if n > nasta:
                    break
                z = x[borjan:n]
                sp = vad(z)
                if sp:
                    rad.append([ms, round((len(z) - sp[-1]["end"]) / 16), round(turslut.sannolikhet(z, "sv")[0], 4)])
            if not rad:
                continue
            nr = len(rader)
            rader.append({"nr": nr, "typ": typ, "grupp": grupp, "slut": slut, "paus_ms": None if slut else round((nasta - s) / 16),
                          "tal_s": round((s - borjan) / SR, 2), "text": tolka(x[borjan: s + 1600]), "rad": rad})
            ljud[f"n{nr}"] = (np.clip(x[max(borjan, s - 8 * SR): min(nasta, s + 704 * 16)], -1, 1) * 32767).astype(np.int16)
            rader[-1]["tal_prov"] = s - max(borjan, s - 8 * SR)
        print(typ, grupp, len(rader), flush=True)
    (UT / "pauser.json").write_text(json.dumps(rader, ensure_ascii=False), encoding="utf-8")
    np.savez(UT / "ljud.npz", **ljud)
    for typ in ("samtal", "berattar", "fritt"):
        r = [z for z in rader if z["typ"] == typ]
        print(typ, "grupper", len({z["grupp"] for z in r}), "slut", sum(z["slut"] for z in r), "pauser", sum(not z["slut"] for z in r))


if __name__ == "__main__":
    main()
