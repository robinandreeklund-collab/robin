"""Belastningen på datorn under ett svar, för analys_lagg.py: grafikkortet (nvidia-smi var halv sekund), processorn
totalt (GetSystemTimes) och vilka processer som drog mest CPU-tid (Get-Process före och efter). Svarar på frågan
"körde något annat samtidigt?" (andra agenter, tester, byggen). Allt i bakgrundstrådar: svaret väntar aldrig."""
import ctypes
import json
import subprocess
import threading
import time

EGNA = {"python", "llama-server", "LM Studio", "lms"}  # tvillingens egna servrar och modellen
_NOWIN = 0x08000000  # CREATE_NO_WINDOW


def _systid():
    i, k, u = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    return i.value, k.value + u.value  # kernel-tiden innehåller idle


def _processer() -> dict:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-Process | ? CPU | select Id,ProcessName,CPU | ConvertTo-Json -Compress"],
                             capture_output=True, text=True, timeout=10, creationflags=_NOWIN).stdout
        return {p["Id"]: (p["ProcessName"], p["CPU"] or 0) for p in json.loads(out)}
    except Exception:  # noqa: BLE001
        return {}


class Last:
    def __init__(self):
        self.gpu, self.vram, self.klar = [], [], threading.Event()
        self.res = {}
        self.t0, self.sys0 = time.time(), _systid()
        self.p0 = {}
        threading.Thread(target=lambda: self.p0.update(_processer()), daemon=True).start()
        threading.Thread(target=self._gpu, daemon=True).start()

    def _gpu(self):
        while not self.klar.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=3, creationflags=_NOWIN).stdout.split(",")
                self.gpu.append(int(o[0])); self.vram.append(int(o[1]))
            except Exception:  # noqa: BLE001
                pass
            self.klar.wait(0.5)

    def stoppa(self, klar_cb):
        """Avslutar mätningen i bakgrunden och lämnar resultatet till klar_cb(dict)."""
        self.klar.set()

        def fardig():
            i1, t1 = _systid()
            di, dt = i1 - self.sys0[0], t1 - self.sys0[1]
            p1, dur = _processer(), time.time() - self.t0
            topp = sorted(((n, pid, round(c - self.p0[pid][1], 1)) for pid, (n, c) in p1.items() if pid in self.p0),
                          key=lambda x: -x[2])
            klar_cb({"sek": round(dur, 1), "gpu_snitt": round(sum(self.gpu) / max(1, len(self.gpu))),
                     "gpu_max": max(self.gpu, default=0), "vram_max_mb": max(self.vram, default=0),
                     "cpu_proc": round(100 * (1 - di / dt)) if dt else None,
                     "andra": [t for t in topp if t[0] not in EGNA and t[2] >= 1][:5],
                     "egna": [t for t in topp if t[0] in EGNA and t[2] >= 1][:5]})
        threading.Thread(target=fardig, daemon=True).start()
