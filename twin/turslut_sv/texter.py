"""Svenska repliker för en svensk Smart Turn (research/stacken-under-huven-2026-12-06.md, steg 3).

Hjärnan (llama-server, 127.0.0.1:1234) skriver vardagliga repliker i många stilar. Inga riktiga personer eller
uppgifter: bara påhittade, allmänna repliker. Ut: twin/private/turslut_sv/texter.jsonl ({"text", "stil"}).

  brain/.venv/Scripts/python.exe twin/turslut_sv/texter.py [--antal 3000]
"""
import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

UT = Path(__file__).resolve().parents[1] / "private" / "turslut_sv"
STILAR = [
    "korta frågor man ställer till en röstassistent eller en digital tvilling (1-8 ord)",
    "längre frågor med bisatser, som någon som tänker högt medan den frågar (12-30 ord)",
    "korta svar och reaktioner i ett samtal, t.ex. 'Ja, absolut.', 'Nej, det tror jag inte.' (1-6 ord)",
    "berättande repliker om vardagen: jobb, mat, helger, väder, träning, resor (10-30 ord)",
    "kommandon till ett smart hem: lampor, värme, musik, påminnelser, timer (3-12 ord)",
    "repliker där talaren tvekar med 'eh', 'alltså', 'liksom', 'typ', 'du vet' mitt i (8-25 ord)",
    "åsikter och resonemang med 'för att', 'men', 'eftersom', 'så att' (12-30 ord)",
    "frågor om teknik, AI, datorer och appar på vardagssvenska (6-20 ord)",
    "repliker från ett barn eller en tonåring till en förälder, vardagligt språk (3-15 ord)",
    "artiga fraser och avslut: tacka, hälsa, be om något (2-10 ord)",
]


def fraga(prompt: str) -> str:
    body = {"model": "robin-hjarna", "messages": [{"role": "user", "content": prompt}], "max_tokens": 1800,
            "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "none"}
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:1234/v1/chat/completions",
                               data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}),
                               timeout=300)
    return json.loads(r.read())["choices"][0]["message"]["content"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--antal", type=int, default=3000)
    a = ap.parse_args()
    UT.mkdir(parents=True, exist_ok=True)
    fil = UT / "texter.jsonl"
    sett = set()
    if fil.exists():
        sett = {json.loads(r)["text"] for r in open(fil, encoding="utf-8")}
    rng = random.Random(len(sett))
    with open(fil, "a", encoding="utf-8") as f:
        while len(sett) < a.antal:
            stil = rng.choice(STILAR)
            svar = fraga(f"Skriv 40 olika repliker på naturlig talad svenska: {stil}. Variera ämnen, längd och "
                         f"ordval. Inga namn på riktiga personer, inga adresser eller nummer. En replik per rad, "
                         f"utan numrering eller citattecken, med skiljetecken som i talat språk.")
            nya = 0
            for rad in svar.splitlines():
                t = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", rad).strip().strip('"”“')
                if 2 <= len(t.split()) <= 40 and t not in sett and not re.search(r"\d{3,}", t):
                    sett.add(t)
                    f.write(json.dumps({"text": t, "stil": stil.split(":")[0][:40]}, ensure_ascii=False) + "\n")
                    nya += 1
            f.flush()
            print(f"{len(sett)} repliker (+{nya})", flush=True)


if __name__ == "__main__":
    main()
