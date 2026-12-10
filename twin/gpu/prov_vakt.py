"""Provar vakten (vakt.py) på konstgjorda låsningar, varje fall i en egen liten process. Tvillingen rörs inte.

  python twin/gpu/prov_vakt.py            # utan grafikkort
  twin/gpu/.venv/Scripts/python.exe twin/gpu/prov_vakt.py --cuda   # också strömmarnas läge (cirka 0,5 GB grafikminne)
"""
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def fall(namn, mapp):
    from vakt import Vakt
    v = Vakt(mapp, grans_s=2, start_s=8, takt_s=0.5)
    if namn == "start":  # uppvärmning på 5 s är tillåten fast driftgränsen är 2 s
        v.steg("lång uppvärmning")
        time.sleep(5)
        v.drift()
        return
    if namn == "startlås":
        v.steg("ansiktet")
        time.sleep(13)
        return
    v.drift()
    if namn == "vila":  # inget jobb på 6 s, sedan många korta
        time.sleep(6)
        for _ in range(200):
            with v.jobb("ansikte"):
                time.sleep(0.005)
    elif namn == "lås":  # två trådar tar två lås i var sin ordning
        a, b = threading.Lock(), threading.Lock()

        def rosten():
            with v.jobb("röst"), a:
                time.sleep(0.3)
                with b:
                    pass

        def ansiktet():
            with v.jobb("ansikte"), b:
                time.sleep(0.3)
                with a:
                    pass
        for f in (rosten, ansiktet):
            threading.Thread(target=f, daemon=True, name=f.__name__).start()
        time.sleep(7)
    elif namn == "gil":  # ett C-anrop som inte släpper Pythons globala lås
        import ctypes

        def haller_gil():
            with v.jobb("röst"):
                ctypes.PyDLL("kernel32").Sleep(6000)
        time.sleep(1)  # driftgränsen gäller från vaktens nästa varv
        threading.Thread(target=haller_gil, daemon=True).start()
        time.sleep(8)
    elif namn == "långsamt":
        with v.jobb("taltolk"):
            time.sleep(6)
        time.sleep(0.5)
    elif namn == "cuda":
        import torch
        s, tom = torch.cuda.Stream(), torch.cuda.Stream()
        x = torch.randn(3000, 3000, device="cuda")
        v.cuda(röst=s, taltolk=tom)
        with v.jobb("röst"), torch.cuda.stream(s):
            slut = time.time() + 7
            while time.time() < slut:
                for _ in range(10):
                    x = torch.tanh(x @ x)
                time.sleep(0.01)
    elif namn == "kostnad":
        n = 200_000
        t = time.perf_counter()
        for _ in range(n):
            with v.jobb("ansikte"):
                pass
        print(f"kostnad per jobb: {(time.perf_counter() - t) / n * 1e6:.2f} µs")


VANTAT = {  # fall: (ska finnas i loggen, får inte finnas)
    "vila": ([], ["LÅST", "Timeout", "stod still"]),
    "start": ([], ["LÅST", "Timeout"]),
    "startlås": (["LÅST: start: ansiktet"], ["Timeout"]),
    "lås": (["LÅST", "in rosten", "in ansiktet", "pågår: röst", "C-stackar: ", "processortid"], ["gick inte att spara", "blev klart"]),
    "gil": (["Timeout", "in haller_gil", "vakten själv stod still"], []),
    "långsamt": (["LÅST: taltolk", "blev klart ändå"], []),
    "kostnad": ([], ["LÅST"]),
    "cuda": (["ström röst: arbete kvar på kortet", "ström taltolk: tom"], ["svarar inte"]),
}

if __name__ == "__main__":
    if len(sys.argv) == 3:
        sys.stdout.reconfigure(encoding="utf-8")
        fall(sys.argv[1], sys.argv[2])
        sys.exit()
    sys.stdout.reconfigure(encoding="utf-8")
    fel = 0
    for namn, (ska, inte) in VANTAT.items():
        if namn == "cuda" and "--cuda" not in sys.argv:
            continue
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as m:
            r = subprocess.run([sys.executable, "-B", __file__, namn, m], capture_output=True, timeout=120)
            logg = (Path(m) / "vakt.log").read_text("utf-8", "replace")
            dumpar = [f"{f.stat().st_size / 1e6:.1f} MB" for f in Path(m).glob("*.dmp")]
        brist = [f"saknar '{s}'" for s in ska if s not in logg] + [f"har '{s}'" for s in inte if s in logg]
        if r.returncode:
            brist.append(f"kod {r.returncode}: {r.stderr.decode('utf-8', 'replace')[-400:]}")
        fel += bool(brist)
        print(f"{'FEL ' if brist else 'ok  '} {namn}: {'; '.join(brist) or 'som väntat'} {dumpar or ''} {r.stdout.decode('utf-8').strip()}")
        if brist or "--visa" in sys.argv:
            print(logg)
    sys.exit(fel > 0)
