"""Jämför språkmodeller för hjärnan med samma prov: grafikminne, fart/verktyg/bild (test_modell.py), minnesprovet i
sandlåda (minnesprov.py) och svenska provsamtal (test_samtal.py). Resultat i brain/data/modelljamforelse/.

Varje modell laddas ensam (robin-hjarna laddas ur under provet, så tvillingen svarar inte då), och Qwen 3.5 9B laddas
tillbaka som robin-hjarna efteråt (eller vinnaren, med --behall <modell>).

  brain\\.venv\\Scripts\\python.exe brain\\jamfor_modeller.py qwen3.5-9b google/gemma-4-12b mistralai/ministral-3-14b
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "modelljamforelse"
LMS = str(Path(os.environ["USERPROFILE"]) / ".lmstudio" / "bin" / "lms.exe")
PY = str(HERE / ".venv" / "Scripts" / "python.exe")
BILD = str(HERE.parent / "twin" / "private" / "eval" / "inspelning" / "hand.jpg")
TANKER_FORE_VERKTYG = {"qwen3.5-9b"}  # Qwen 9B anropar verktyg bara med tänkande ("low")


def sh(args, env=None, timeout=3600):
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout)
    return r.stdout + r.stderr


def vram() -> int:
    out = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(re.findall(r"\d+", out)[0])


def load(model: str, ident: str):
    sh([LMS, "unload", "--all"])
    time.sleep(3)
    sh([LMS, "load", "text-embedding-bge-m3", "--identifier", "robin-minne", "-y"])
    base = vram()
    out = sh([LMS, "load", model, "--identifier", ident, "-c", "8192", "--gpu", "max", "-y"], timeout=900)
    time.sleep(2)
    return base, vram(), out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    keep = "qwen3.5-9b"
    if "--behall" in args:
        i = args.index("--behall")
        keep = args[i + 1]
        args = args[:i] + args[i + 2:]
    models = [a for a in args if not a.startswith("--")]
    for model in models:
        name = model.replace("/", "_")
        log = OUT / f"{name}.txt"
        print(f"\n######## {model}", flush=True)
        base, used, out = load(model, "kandidat")
        lines = [f"modell {model}", f"grafikminne: {used - base} MB för modellen (totalt {used} MB)", out[-300:]]
        env = {**os.environ, "ROBIN_CHAT_MODEL": "kandidat"}
        if model not in TANKER_FORE_VERKTYG:
            env["ROBIN_REASONING"] = "none"
        for title, args, t in [("FART, VERKTYG, BILD", [PY, "test_modell.py", "kandidat", BILD], 900),
                               ("MINNESPROV", [PY, "minnesprov.py", "--bara-sandlada", "--etikett", name], 2400),
                               ("SAMTAL", [PY, "test_samtal.py"], 900)]:
            t0 = time.time()
            res = sh(args, env=env, timeout=t)
            lines += [f"\n===== {title} ({time.time() - t0:.0f} s)", res]
            summary = [l for l in res.splitlines() if re.search(r"TOTALT|verktyg \d|första ordet|bild \(|FEL|skrivväg", l)]
            print(f"== {title}\n" + "\n".join(summary[-12:]), flush=True)
        log.write_text("\n".join(lines), encoding="utf-8")
        print(f"grafikminne {used - base} MB, logg {log.name}", flush=True)
    print(f"\nladdar tillbaka {keep} som robin-hjarna", flush=True)
    sh([LMS, "unload", "--all"])
    sh([LMS, "load", "text-embedding-bge-m3", "--identifier", "robin-minne", "-y"])
    print(sh([LMS, "load", keep, "--identifier", "robin-hjarna", "-c", "8192", "--gpu", "max", "-y"])[-200:])


if __name__ == "__main__":
    main()
