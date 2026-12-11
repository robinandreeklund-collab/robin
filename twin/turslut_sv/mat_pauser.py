"""Hur fort och hur säkert avslutas Robins repliker? Läser pauser.py:s underlag och följer reglerna i lyssna.py.

  väntan    ms riktig tystnad tills repliken räknas som klar (bara riktiga slut)
  avbryter  andel pauser mitt i en replik där tvillingen hade börjat svara

  twin/gpu/.venv/Scripts/python.exe twin/turslut_sv/mat_pauser.py [--visa]
"""
import json
import sys
from pathlib import Path

import numpy as np

TWIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TWIN / "app"))
import lyssna as L  # noqa: E402

UT = TWIN / "private" / "turslut_sv" / "rent"


def behov_idag(text: str, p: float, vad: int) -> int:
    """Tystnaden (röstdetektorns ms) som lyssna.py kräver på svenska med TWIN_SNABB=1."""
    need = L.LONG_MS if L.looks_unfinished(text) else L.FRAGA_MS if text.endswith("?") else L.PAUSE_MS
    if need < L.LONG_MS and vad >= L.SNABB_FRAGA and text[-1:] in ("?", ".", "!"):
        if L.HALSNING.match(text):
            return L.SNABB_HALSNING
        if L.hel_fraga(text):
            return L.SNABB_FRAGA
        if p >= L.SMART_P_SV:
            return L.SMART_MS if text.endswith("?") else L.SMART_PUNKT_SV_MS
    return need


def tid(r: dict, behov=behov_idag, p=None):
    """ms efter talet när repliken räknas som klar. Pauser mitt i: None om talet fortsatte först."""
    text = r["text"].rstrip()
    for i, (ms, vad, p0) in enumerate(r["rad"]):
        if text and vad >= behov(text, p0 if p is None else p[i], vad):
            return ms
    ms, vad, p0 = r["rad"][-1]
    t = ms + max(0, (behov(text, p0 if p is None else p[-1], vad) if text else L.LONG_MS) - vad)
    return t if r["slut"] or t < r["paus_ms"] else None


def matt(rader, behov=behov_idag, p=None) -> dict:
    t = [(r, tid(r, behov, None if p is None else p[r["nr"]])) for r in rader]
    s = [x for r, x in t if r["slut"]]
    m = [x is not None for r, x in t if not r["slut"]]
    return {"slut": len(s), "vantan_p50": int(np.median(s)) if s else None, "vantan_p75": int(np.percentile(s, 75)) if s else None,
            "vantan_medel": int(np.mean(s)) if s else None, "pauser": len(m), "avbryter": sum(m),
            "avbryter_pct": round(100 * sum(m) / max(1, len(m)), 1)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    R = json.loads((UT / "pauser.json").read_text(encoding="utf-8"))
    for typ in ("samtal", "berattar", "fritt"):
        r = [z for z in R if z["typ"] == typ]
        print(typ, matt(r))
        g = {z["grupp"] for z in r if not z["slut"] and tid(z) is not None}
        if typ != "fritt":
            print(f"   repliker som avbryts minst en gång: {len(g)} av {len({z['grupp'] for z in r})}")
    if "--visa" in sys.argv:
        for z in R:
            t = tid(z)
            if not z["slut"] and t is not None and z["typ"] != "fritt":
                print(f"AVBRYTER {t:4d} ms, pausen {z['paus_ms']:5d}, p {max(x[2] for x in z['rad']):.2f}  {z['text'][-80:]}")
        for z in R:
            if z["slut"] and z["typ"] == "samtal" and tid(z) >= 500:
                print(f"LÅNGSAM {tid(z):4d} ms, p {max(x[2] for x in z['rad']):.2f}  {z['text'][-80:]}")


if __name__ == "__main__":
    main()
