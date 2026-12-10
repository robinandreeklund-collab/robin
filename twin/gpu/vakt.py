"""Vakt för den gemensamma processen (tvilling_gpu.py): märker när ett jobb står still och sparar läget. Startar inget om.

Processen låste sig två gånger 2026-12-10 utan ett ord i loggen. Vid larm skrivs till <loggar>/vakt.log (överlever omstart):
alla Python-trådars stackar, vilka jobb som pågår, processortid, grafikkortets läge och om CUDA-strömmarna är tomma. Bredvid
sparas en liten minnesdump med C-stackarna (låsning-*.dmp, öppnas i WinDbg), som visar var i drivrutinen en tråd väntar.

  v = Vakt(); v.steg("rösten laddas")     # uppstarten: lång gräns per steg
  v.drift()                               # från och med nu gäller driftgränsen
  with v.jobb("ansikte"): ...             # ett jobb som ska bli klart; vila (inga jobb) larmar aldrig

Två vägar, eftersom den första kräver Pythons globala lås (GIL): en tråd tittar på jobben var 5:e sekund, och skjuter samtidigt
fram faulthandlers C-timer. Håller någon i GIL kommer tråden inte fram, och då skriver C-timern stackarna själv.
"""
import ctypes
import faulthandler
import itertools
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

DUMP = r"""
import ctypes, sys
from ctypes import wintypes as w
k = ctypes.WinDLL("kernel32", use_last_error=True); d = ctypes.WinDLL("dbghelp", use_last_error=True)
k.OpenProcess.restype = k.CreateFileW.restype = w.HANDLE
k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
k.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
d.MiniDumpWriteDump.argtypes = [w.HANDLE, w.DWORD, w.HANDLE, w.DWORD, w.LPVOID, w.LPVOID, w.LPVOID]
pid = int(sys.argv[1])
h = k.OpenProcess(0x0400 | 0x0010 | 0x0040, False, pid)
f = k.CreateFileW(sys.argv[2], 0x40000000, 0, None, 2, 0x80, None)
sys.exit(0 if d.MiniDumpWriteDump(h, pid, f, 0x1000, None, None, None) else 1)  # bara stackar och trådinfo
"""


def loggmapp() -> Path:
    return Path(os.environ.get("TWIN_LOGGAR") or Path(os.environ.get("LOCALAPPDATA", ".")) / "Tvillingen" / "loggar")


class Vakt:
    def __init__(self, mapp: Path | None = None, grans_s: float = 30, start_s: float = 300, takt_s: float = 5,
                 tyst_s: float = 600, dump: bool = True):
        self.mapp = Path(mapp or loggmapp())
        self.mapp.mkdir(parents=True, exist_ok=True)
        self.f = open(self.mapp / "vakt.log", "a", encoding="utf-8", buffering=1)
        self.drift_s, self.start_s, self.takt, self.tyst, self.dump = grans_s, start_s, takt_s, tyst_s, dump
        self.grans = start_s
        self.pagar: dict[int, list] = {}  # nummer -> [namn, start, gräns, tråd, larmat]
        self._nr = itertools.count(1)
        self._steg = None
        self._larm = -1e9
        self._cuda = None
        threading.Thread(target=self._vaka, daemon=True, name="vakt").start()

    # ---- det som bevakas ----
    def _in(self, namn):
        nr = next(self._nr)
        self.pagar[nr] = [namn, time.monotonic(), self.grans, threading.current_thread().name, False]
        return nr

    def _ut(self, nr):
        j = self.pagar.pop(nr, None)
        if j and j[4]:
            self.skriv(f"{j[0]}: blev klart ändå, efter {time.monotonic() - j[1]:.0f} s (alltså långsamt, inte låst)")

    @contextmanager
    def jobb(self, namn: str):
        nr = self._in(namn)
        try:
            yield
        finally:
            self._ut(nr)

    def steg(self, namn: str | None):
        """Uppstartens nuvarande steg; ersätter det förra."""
        if self._steg is not None:
            self._ut(self._steg)
        self._steg = self._in("start: " + namn) if namn else None

    def drift(self):
        self.steg(None)
        self.grans = self.drift_s

    def cuda(self, **strommar):
        """Strömmar vars läge ska med i larmet. Anropas från en tråd som redan använt kortet."""
        dll, ctx = ctypes.WinDLL("nvcuda.dll"), ctypes.c_void_p()
        if dll.cuCtxGetCurrent(ctypes.byref(ctx)) == 0 and ctx.value:
            self._cuda = dll, ctx, {n: ctypes.c_void_p(s.cuda_stream) for n, s in strommar.items()}

    # ---- vakten ----
    def skriv(self, s):
        self.f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{os.getpid()}] {s}\n")

    def _vaka(self):
        forra = time.monotonic()
        while True:
            # kommer tråden inte tillbaka hit i tid håller någon i GIL: C-timern skriver stackarna
            faulthandler.dump_traceback_later(self.takt + (self.grans if self._steg is None else self.start_s), file=self.f)
            time.sleep(self.takt)
            nu = time.monotonic()
            glapp = nu - forra - self.takt
            forra = nu
            if glapp > self.takt:  # datorn har sovit, eller någon höll i GIL: den tiden räknas inte mot jobben
                self.skriv(f"vakten själv stod still i {glapp:.0f} s (datorn i vila, eller Pythons globala lås upptaget)")
                for j in list(self.pagar.values()):
                    j[1] += glapp
                continue
            sena = [j for j in list(self.pagar.values()) if not j[4] and nu - j[1] > j[2]]
            if sena and nu - self._larm > self.tyst:
                self._larm = nu
                for j in sena:
                    j[4] = True
                try:
                    self._spara(sena, nu)
                except Exception as e:  # noqa: BLE001 - vakten får aldrig fälla processen
                    self.skriv(f"vakten kunde inte spara allt: {type(e).__name__} {e}")
                forra = time.monotonic()

    def _spara(self, sena, nu):
        namn = ", ".join(f"{j[0]} ({nu - j[1]:.0f} s)" for j in sena)
        self.skriv(f"LÅST: {namn}")
        print(f"LÅST: {namn}, läget sparas i {self.f.name}", file=sys.stderr, flush=True)
        for j in sorted(list(self.pagar.values()), key=lambda j: j[1]):
            self.skriv(f"  pågår: {j[0]} sedan {nu - j[1]:.1f} s, tråd {j[3]}")
        for t in threading.enumerate():
            self.skriv(f"  tråd {t.ident:#x} = {t.name}")
        faulthandler.dump_traceback(file=self.f, all_threads=True)
        c = time.process_time()
        time.sleep(1)
        self.skriv(f"processortid under 1 s: {time.process_time() - c:.2f} s")
        dolt = dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), stdin=subprocess.DEVNULL)
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free,pstate,clocks.sm,power.draw",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=10, **dolt)
            self.skriv("grafikkortet: " + (r.stdout or r.stderr).strip())
        except (OSError, subprocess.TimeoutExpired) as e:
            self.skriv(f"grafikkortet: nvidia-smi svarade inte ({type(e).__name__})")
        if self.dump and os.name == "nt":  # från en egen process: en process ska inte dumpa sig själv
            fil = self.mapp / f"låsning-{time.strftime('%Y%m%d-%H%M%S')}.dmp"
            try:
                r = subprocess.run([sys.executable, "-I", "-c", DUMP, str(os.getpid()), str(fil)], timeout=60, **dolt)
                self.skriv(f"C-stackar: {fil}" if r.returncode == 0 else "C-stackar: gick inte att spara")
            except (OSError, subprocess.TimeoutExpired) as e:
                self.skriv(f"C-stackar: {type(e).__name__}")
        if self._cuda:  # sist: frågan kan själv fastna i drivrutinen, och det är i så fall ett svar
            svar = {}

            def fraga():
                dll, ctx, st = self._cuda
                dll.cuCtxSetCurrent(ctx)
                for n, s in st.items():
                    svar[n] = None
                    svar[n] = dll.cuStreamQuery(s)
            t = threading.Thread(target=fraga, daemon=True, name="vakt-cuda")
            t.start()
            t.join(5)
            for n in self._cuda[2]:
                k = svar.get(n)
                self.skriv(f"ström {n}: " + ("drivrutinen svarar inte" if k is None else
                                             {0: "tom", 600: "arbete kvar på kortet"}.get(k, f"CUDA-fel {k}")))
        self.skriv("slut på larmet")
