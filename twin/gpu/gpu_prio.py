"""Grafikkortets schemaläggningsprioritet per process i Windows (D3DKMTSetProcessSchedulingPriorityClass).

Strömprioriteten i CUDA gäller bara inom en process; mellan processer turas Windows om. Den här prioriteten styr
Windows tidsdelning mellan processerna: röst och ansikte (realtid) före hjärnan, som skriver långt fortare än talet.

  python twin/gpu/gpu_prio.py <pid> <idle|below|normal|above|high|realtime>
  python twin/gpu/gpu_prio.py <pid>          visa
"""
import ctypes
import sys
from ctypes import wintypes

KLASSER = {"idle": 0, "below": 1, "normal": 2, "above": 3, "high": 4, "realtime": 5}
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_gdi = ctypes.WinDLL("gdi32")
_k32.OpenProcess.restype = wintypes.HANDLE


def _handtag(pid: int):
    h = _k32.OpenProcess(0x0200 | 0x0400, False, pid)  # PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION
    if not h:
        raise OSError(f"OpenProcess {pid}: {ctypes.get_last_error()}")
    return h


def satt(pid: int, klass: str) -> int:
    """NTSTATUS (0 = ok)."""
    h = _handtag(pid)
    try:
        return _gdi.D3DKMTSetProcessSchedulingPriorityClass(wintypes.HANDLE(h), ctypes.c_int(KLASSER[klass])) & 0xFFFFFFFF
    finally:
        _k32.CloseHandle(h)


def las(pid: int) -> int:
    h = _handtag(pid)
    try:
        v = ctypes.c_int(-1)
        _gdi.D3DKMTGetProcessSchedulingPriorityClass(wintypes.HANDLE(h), ctypes.byref(v))
        return v.value
    finally:
        _k32.CloseHandle(h)


if __name__ == "__main__":
    pid = int(sys.argv[1])
    if len(sys.argv) > 2:
        print(f"satt {sys.argv[2]}: status {satt(pid, sys.argv[2]):#x}")
    print(f"pid {pid}: klass {las(pid)} ({ {v: k for k, v in KLASSER.items()}.get(las(pid))})")
