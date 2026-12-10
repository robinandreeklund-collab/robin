"""Sams repliker till arkitekturvideon: läses in med Sams påhittade röst och kontrolleras av taltolken (twin/meet/intervjuare.mjs
--bara-ljud), och sparas i twin/private/demo/sam_arkitektur.json som sidan hämtar (?panel=1&sam=1). Kräver att tvillingen är igång.

  brain/.venv/Scripts/python.exe twin/app/demo_sam.py
"""
import base64
import json
import re
import subprocess
from pathlib import Path

TWIN = Path(__file__).resolve().parents[1]
FRAGOR = TWIN / "meet" / "fragor_arkitektur.txt"
ut = subprocess.run(["node", str(TWIN / "meet" / "intervjuare.mjs"), "--bara-ljud", "--fragor", str(FRAGOR)],
                    capture_output=True, text=True, encoding="utf-8", check=True).stdout
print(ut)
filer = [r.split("\t")[1].strip() for r in ut.splitlines() if re.match(r"(sv|en|de)\t", r)]
rader = [r for r in FRAGOR.read_text(encoding="utf-8").splitlines() if r.strip() and not r.startswith("#")]
assert len(filer) == len(rader), (len(filer), len(rader))
lista = []
for r, f in zip(rader, filer):
    m = re.match(r"\w\w\|(?:avbryt=([\d.]+)\|)?(?:visa=(\w+)\|)?(.*)", r)
    lista.append({"text": m[3], "avbryt": float(m[1]) if m[1] else None, "visa": m[2], "wav": base64.b64encode(Path(f).read_bytes()).decode()})
mal = TWIN / "private" / "demo" / "sam_arkitektur.json"
mal.parent.mkdir(parents=True, exist_ok=True)
mal.write_text(json.dumps(lista), encoding="utf-8")
print(len(lista), "repliker sparade i", mal)
