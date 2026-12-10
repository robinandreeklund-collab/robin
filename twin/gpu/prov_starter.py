"""Försöker framkalla låsningen vid uppstart: startar röst och ansikte om och om igen på egna portar, med vakten på.

  python twin/gpu/prov_starter.py <repo med de privata filerna> <mapp för loggar> [antal=30] [extra argument till tvilling_gpu.py]

Kräver att tvillingens egen röst- och ansiktsprocess är stoppad (grafikminnet). Koden och modellerna tas från repot som anges, men
tvilling_gpu.py och vakt.py härifrån. AF_FORSTA_ALLA sätts som i start_tvillingen.ps1. Stannar en start får
vakten larma och spara (300 s) innan processen dödas, och provet slutar där: läget är det vi är ute efter.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

HAR = Path(__file__).resolve().parent

if sys.argv[1] == "--barn":
    # tvilling_gpu.py med __file__ i det riktiga repot, så att modulerna och modellerna hittas
    fil = Path(sys.argv[2]) / "twin" / "gpu" / "tvilling_gpu.py"
    sys.path[:0] = [str(HAR), str(fil.parent)]
    sys.argv = [str(fil)] + sys.argv[3:]
    exec(compile((HAR / "tvilling_gpu.py").read_text("utf-8"), str(HAR / "tvilling_gpu.py"), "exec"),
         {"__name__": "__main__", "__file__": str(fil)})
    sys.exit()


def oppna_logg(fil):
    """Skriv-igenom, som Start-Process -RedirectStandardOutput: så kördes tjänsten när den låste sig 2026-12-10 13.42."""
    import _winapi
    import msvcrt
    h = _winapi.CreateFile(str(fil), _winapi.GENERIC_WRITE, 3, 0, 2, 0x80000000, 0)  # delad, CREATE_ALWAYS, WRITE_THROUGH
    return open(msvcrt.open_osfhandle(h, 0), "wb", buffering=0)


def doda(p):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)  # venv-python startar en till
    p.wait(30)


sys.stdout.reconfigure(encoding="utf-8")
repo, ut, antal = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3]) if len(sys.argv) > 3 else 30
ut.mkdir(parents=True, exist_ok=True)
miljo = {"AF_FORSTA_ALLA": "1", **os.environ, "TWIN_LOGGAR": str(ut), "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
         "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONDONTWRITEBYTECODE": "1"}
tider = []
for n in range(1, antal + 1):
    logg = ut / f"start_{n:02}.log"
    t0 = time.time()
    with oppna_logg(logg) as f:
        p = subprocess.Popen([str(repo / "twin/gpu/.venv/Scripts/python.exe"), "-u", str(HAR / "prov_starter.py"), "--barn", str(repo),
                              "--minne", "16", "--rost-port", "8897", "--ansikte-port", "8894"] + sys.argv[4:],
                             cwd=repo / "twin" / "gpu", env=miljo, stdout=f, stderr=subprocess.STDOUT)
    lage = None
    try:
        while lage is None:
            time.sleep(1)
            s = logg.read_text("utf-8", "replace")
            if "Avatar Forcing-ansiktsserver" in s:
                lage = "ok"
            elif p.poll() is not None:
                lage = f"avslutades med kod {p.returncode}"
            elif "LÅST:" in s or time.time() - t0 > 900:
                slut = time.time() + 120  # låt vakten skriva klart
                vl = ut / "vakt.log"
                while time.time() < slut and not (vl.exists() and "slut på larmet" in vl.read_text("utf-8", "replace")):
                    time.sleep(2)
                lage = "LÅST"
    finally:
        doda(p)
    tider.append(time.time() - t0)
    print(f"{time.strftime('%H:%M:%S')} start {n} av {antal}: {lage}, {tider[-1]:.0f} s", flush=True)
    if lage != "ok":
        print(f"se {logg} och {ut / 'vakt.log'}", flush=True)
        sys.exit(1)
    time.sleep(3)
print(f"klart: {antal} starter utan låsning, median {sorted(tider)[len(tider) // 2]:.0f} s")
