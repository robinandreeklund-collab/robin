"""Prov utan telefon: OSC-kodningen byte för byte, Live Link-paketen och /Transport-mottagningen.

Kör:  python twin/llf/test_osc.py
"""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import livelink  # noqa: E402
import osc  # noqa: E402


def test_osc_kanda_bytes():
    # Exempel ur OSC 1.0-specifikationen (opensoundcontrol.org): "/foo" 1000 -1 "hello" 1.234 5.678
    want = bytes.fromhex(
        "2f666f6f000000002c69697366660000"  # "/foo" ",iisff"
        "000003e8ffffffff68656c6c6f000000"  # 1000 -1 "hello"
        "3f9df3b640b5b22d"                  # 1.234 5.678
    )
    got = osc.encode("/foo", 1000, -1, "hello", 1.234, 5.678)
    assert got == want, got.hex()
    assert osc.decode(got)[0] == "/foo"


def test_osc_utfyllnad():
    # Sträng som redan är 4 byte lång måste få 4 nollor (alltid minst en nolla).
    assert osc.encode("/abc") == b"/abc\0\0\0\0,\0\0\0"
    m = osc.encode("/RecordStart", "lyssna_nicka_1", 3)
    assert len(m) % 4 == 0
    assert osc.decode(m) == ("/RecordStart", ["lyssna_nicka_1", 3])
    assert m.endswith(struct.pack(">i", 3))


def test_osc_runda():
    m = osc.encode("/Transport", "192.168.50.170:8796", "/var/mobile/take/a.mov")
    assert osc.decode(m) == ("/Transport", ["192.168.50.170:8796", "/var/mobile/take/a.mov"])
    m = osc.encode("/x", "åäö", 0.5, b"\x01\x02\x03")
    assert osc.decode(m) == ("/x", ["åäö", 0.5, b"\x01\x02\x03"])


def test_livelink():
    v = [i / 100 for i in range(61)]
    p = livelink.build("iPhoneRobin", "dev1", 42, v)
    r = livelink.parse(p)
    assert r["subjekt"] == "iPhoneRobin" and r["bild"] == 42 and r["fps"] == 60
    assert all(abs(a - b) < 1e-6 for a, b in zip(r["varden"], v))
    assert livelink.parse(b"\x06garbage") is None
    assert livelink.parse(osc.encode("/foo")) is None


if __name__ == "__main__":
    fel = 0
    for namn, f in list(globals().items()):
        if namn.startswith("test_") and callable(f):
            try:
                f(); print("ok  ", namn)
            except Exception as e:  # noqa: BLE001
                fel += 1; print("FEL ", namn, repr(e))
    sys.exit(1 if fel else 0)
