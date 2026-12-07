"""Prov: Robins rörelsestil (LoRA, trana.py) tränad på inspelningsstationens tagningar (twin/llf, Live Link Face).

Använder trana_data.py och trana.py oförändrade, men med LLF-tagningarna som källa och en egen utmapp, så att
tvillingens nuvarande stil (private/trana/lora.pt) inte rörs:

  .venv\\Scripts\\python.exe llf_trana.py data   [dagsmapp]   -> private/trana_llf/data.npz
  .venv\\Scripts\\python.exe llf_trana.py trana  [steg] [r]   -> private/trana_llf/lora.pt
  .venv\\Scripts\\python.exe llf_trana.py jamfor [sekunder]   -> private/demo/llf_stil_jamforelse.mp4

Talavsnitten: telefonens .mov från tredje sekunden (där nedräkningen slutar, markeringen "instruktion_borjar")
till slutet. "Berätta ett minne" hålls utanför (heter prata_fritt_*, som trana.py:s kontroll) och används i
jämförelsevideon, så att den visar tal som modellen inte har sett.
Körs från huvudrepots twin/avatarforcing (vikterna och private/ finns där), AF_DIR pekar dit.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

AF = Path(os.environ.get("AF_DIR", r"C:\Users\robin\Documents\robin\twin\avatarforcing"))
sys.path.insert(0, str(AF))
os.chdir(AF)
LLF = AF.parent / "private" / "livelinkface"
UT = AF / "private" / "trana_llf"

# Tagningar med tal (namn i träningsdatan -> instruktions-id). Lyssnande, blinkningar och huvudrörelser är utan
# tal; LoRA:n används bara när tvillingen pratar, så de är inte med här.
TAL = {
    "prata_dag_llf": "fritt_sv_dag", "prata_fritt_minne": "fritt_sv_minne", "fritt_en": "fritt_en",
    "fragor_svar": "fragor_svar", "las_sv_1": "las_sv_1", "las_sv_2": "las_sv_2", "las_en_1": "las_en_1",
    "mbp_ord": "mbp_ord", "vokaler": "vokaler", "kanslor_sv": "kanslor_sv", "skratt": "skratt",
}


def senaste_tagningar(dag: Path):
    """Senaste godkända tagningen per instruktion (varv 2: ansiktet längre bort)."""
    ut = {}
    for d in sorted(dag.iterdir()):
        if not (d / "info.json").exists():
            continue
        info = json.loads((d / "info.json").read_text("utf-8"))
        slate, take = info["slate"], info["take"]
        mov = d / f"{slate}_{take}_iPhone.mov"
        if not mov.exists():
            continue
        if slate not in ut or take > ut[slate][2]:
            start = next((m["sek_fran_start"] for m in info.get("markeringar", []) if m["handelse"] == "instruktion_borjar"), 3.0)
            ut[slate] = (mov, start, take)
    return ut


def langd(f):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                                capture_output=True, text=True).stdout)


def data(dag):
    import trana_data as td
    tag = senaste_tagningar(dag)
    seg = []
    for namn, iid in TAL.items():
        if iid in tag:
            mov, start, take = tag[iid]
            seg.append((mov, round(start, 2), round(langd(mov) - 0.3, 2), namn))
            print(f"{namn}: {mov.parent.name} ({seg[-1][2] - seg[-1][1]:.0f} s)", flush=True)
    td.avsnitt = lambda: seg
    td.UT = UT
    # Halv upplösning redan vid avkodningen: utsnittet runt huvudet blir ca 500 px (skalas ändå till 512), och
    # beredningen går ca 4 gånger snabbare (den stora kostnaden är kanten och utsnittet per bild i full upplösning).
    hel = td.bilder
    td.bilder = lambda video, start, slut, bredd=540: hel(video, start, slut, bredd)
    td.main()


def trana(argv):
    import trana as tr
    tr.UT = UT
    sys.argv = ["trana.py", *argv]
    tr.main()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    steg = sys.argv[1] if sys.argv[1:] else "data"
    if steg == "data":
        data(Path(sys.argv[2]) if sys.argv[2:] else LLF / "2026-12-07")
    elif steg == "trana":
        trana(sys.argv[2:])
    elif steg == "jamfor":
        import llf_jamfor
        llf_jamfor.main(float(sys.argv[2]) if sys.argv[2:] else 25.0)
    else:
        sys.exit(__doc__)
