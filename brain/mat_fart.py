"""Hjärnans fart med och utan MTP (spekulativ avkodning). Laddar om robin-hjarna med och utan
--speculative-draft-mtp och mäter med LM Studios egen statistik (/api/v0): tid till första token och token/s,
dels ensam (ett svar i taget), dels under last (två samtidiga, som när vakten eller minnet går samtidigt).
Systemprompten är den publika personan, frågorna vardagliga på svenska och engelska, utan thinking.

  ..\\twin\\voice\\.venv\\Scripts\\python.exe mat_fart.py            # båda lägena
  ..\\twin\\voice\\.venv\\Scripts\\python.exe mat_fart.py --bara av  # bara ett
"""
import argparse
import json
import statistics as st
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:1234/api/v0/chat/completions"
MODELL = "qwen3.5-9b@q4_k_m"
LADDA = ["--gpu", "max", "--context-length", "12288", "--parallel", "2", "--identifier", "robin-hjarna", "-y"]
SYSTEM = (HERE / "persona_publik.md").read_text(encoding="utf-8")
FRAGOR = ["Hej! Hur har din dag varit?", "Vad jobbar du med just nu?", "Berätta om något roligt du gjort i helgen.",
          "Vad tycker du om att bygga saker själv i stället för att köpa färdigt?",
          "Hi! What are you building these days?", "How does it feel to talk to a copy of yourself?",
          "What's the hardest bug you've run into lately?", "Can you explain what a digital twin is, simply?"]


def lms(*args):
    r = subprocess.run(["lms", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if r.returncode:
        raise SystemExit(f"lms {' '.join(args)}: {(r.stdout + r.stderr)[-300:]}")


def fraga(q):
    body = json.dumps({"model": "robin-hjarna", "max_tokens": 220, "temperature": 0.7, "reasoning_effort": "none",
                       "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]}).encode()
    t0 = time.perf_counter()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=body,
                                                                headers={"Content-Type": "application/json"}), timeout=120))
    s = d.get("stats", {})
    return {"tps": s.get("tokens_per_second", 0), "ttft": s.get("time_to_first_token", 0),
            "tok": d.get("usage", {}).get("completion_tokens", 0), "vagg": time.perf_counter() - t0,
            "tecken": len(d["choices"][0]["message"]["content"] or "")}


def kor(lage, modell, utkast=None):
    lms("unload", "robin-hjarna")
    mtp = ["--speculative-draft-mtp"] + (["--speculative-draft-max-tokens", str(utkast)] if utkast else [])
    lms("load", modell, *LADDA, *(mtp if lage == "pa" else ["--no-speculative-draft-mtp"]))
    fraga("Hej")  # uppvärmning och promptcache för systemprompten
    ensam = [fraga(q) for q in FRAGOR for _ in range(2)]
    last = []
    for i in range(0, len(FRAGOR), 2):
        res = [None, None]
        tr = [threading.Thread(target=lambda j=j: res.__setitem__(j, fraga(FRAGOR[i + j]))) for j in (0, 1)]
        [t.start() for t in tr]
        [t.join() for t in tr]
        last += res

    def sam(r):
        return {"tok_per_s": round(st.median(x["tps"] for x in r), 1),
                "tecken_per_s": round(sum(x["tecken"] for x in r) / sum(x["vagg"] for x in r), 1),
                "forsta_token_s": round(st.median(x["ttft"] for x in r), 3),
                "token_per_svar": round(st.mean(x["tok"] for x in r))}
    return {"ensam": sam(ensam), "tva_samtidigt": sam(last)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bara", choices=["av", "pa"])
    ap.add_argument("--modell", default=MODELL, help="t.ex. en fil med MTP-huvud (unsloth/Qwen3.5-9B-MTP-GGUF)")
    ap.add_argument("--utkast", type=int, help="max antal utkasttoken per steg med MTP")
    a = ap.parse_args()
    ut = {}
    for lage in ([a.bara] if a.bara else ["av", "pa"]):
        ut[lage] = kor(lage, a.modell, a.utkast)
        print(lage, json.dumps(ut[lage], ensure_ascii=False), flush=True)
    # tillbaka till det vanliga läget
    lms("unload", "robin-hjarna")
    lms("load", MODELL, *LADDA, "--no-speculative-draft-mtp")
    namn = "mat_fart_mtp" + ("" if a.modell == MODELL else "_" + a.modell.split("/")[-1].lower()) + (
        f"_utkast{a.utkast}" if a.utkast else "")
    (HERE / "data" / f"{namn}.json").write_text(json.dumps(ut, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
