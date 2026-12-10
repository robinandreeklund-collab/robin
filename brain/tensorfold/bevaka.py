"""Bevakar TensorFold: finns en ny version, går våra ändringar att flytta dit, och vad i den rör vår hjärna?

Läser bara från GitHub och provflyttar i minnet (git merge-tree). Varken arbetsmappen, motorn som körs eller grafikkortet rörs.
    python brain/tensorfold/bevaka.py [--mot v1.4.3]
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

KLON = Path(os.environ["LOCALAPPDATA"]) / "Tvillingen/fitq/tf142"
BAS = "v1.4.2"                  # versionen våra ändringar ligger på
GREN = "tvillingen/1.4.2"       # våra commits ovanpå BAS
ARENDEN = {6802: "FITQ för Qwen4", 6811: "CUDA-grafer för Qwen4", 6275: "FITQ-formatet"}
ROR_OSS = re.compile(r"fitq|qwen ?3\.5|qwen3_5|q35|\bwindows\b|prompt.?cache|disconnect|programmatic|sm_120\b|5090", re.I)
INTE_OSS = re.compile(r"^- \**(metal|hip|vulkan|xpu|mlx_tf|vulkan_tf|hexagon)|on metal", re.I)


def git(*a, ok=(0,)):
    r = subprocess.run(["git", "-C", str(KLON), *a], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode not in ok:
        raise SystemExit(f"git {a[0]} misslyckades: {r.stderr.strip()[:400]}")
    return r.stdout


def version(tagg):
    return tuple(int(x) for x in tagg[1:].split("."))


p = argparse.ArgumentParser()
p.add_argument("--mot", help="en tagg eller gren att prova mot, annars senaste versionen")
mot = p.parse_args().mot
git("fetch", "-q", "--tags", "origin")
taggar = sorted((t for t in git("tag").split() if re.fullmatch(r"v\d+\.\d+\.\d+", t)), key=version)
ny = mot or taggar[-1]
print(f"Vår bas: {BAS}. Senaste version: {taggar[-1]}.")
if ny == BAS:
    print("INGET NYTT: ingen ny version.")
else:
    print(f"NY VERSION: {ny}, {git('rev-list', '--count', f'{BAS}..{ny}').strip()} commits efter {BAS}.")
    ut = git("merge-tree", "--write-tree", "--name-only", "--no-messages", f"--merge-base={BAS}", ny, GREN, ok=(0, 1)).splitlines()
    krockar = sorted(set(filter(None, ut[1:])))
    print(f"Provflytt: {len(krockar)} filer krockar." if krockar else "Provflytt: inga krockar.")
    for k in krockar:
        print("  " + k)
    gamla = set(git("show", f"{BAS}:CHANGELOG.md").splitlines())
    rader = [r for r in git("show", f"{ny}:CHANGELOG.md").splitlines()
             if r.startswith("- ") and r not in gamla and ROR_OSS.search(r) and not INTE_OSS.search(r)]
    print(f"Ändringar som kan röra oss ({len(rader)}):")
    for r in rader[:40]:
        print("  " + r[:330])
print("Ärenden vi följer:")
for n, vad in ARENDEN.items():
    r = subprocess.run(["gh", "api", f"repos/ashhart/TensorFold/issues/{n}"], capture_output=True, text=True, encoding="utf-8")
    d = json.loads(r.stdout) if r.returncode == 0 else None
    lage = "kunde inte läsas" if not d else "inlagd" if (d.get("pull_request") or {}).get("merged_at") else {"open": "öppen", "closed": "stängd"}[d["state"]]
    print(f"  #{n} {vad}: {lage}" + (f", senast ändrad {d['updated_at'][:10]}" if d else ""))
