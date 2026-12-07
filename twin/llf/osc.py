"""Minimal OSC 1.0 (Open Sound Control) – koda och avkoda meddelanden, utan beroenden.

Live Link Face använder bara typerna s (sträng), i (int32), f (float32) och ibland b (blob).
Allt är big-endian och varje del fylls ut med nollor till en multipel av 4 byte.
"""
import struct


def _pad(b: bytes) -> bytes:
    return b + b"\0" * (-len(b) % 4)


def _str(s: str) -> bytes:
    # OSC-strängen avslutas alltid med minst en nolla, sedan utfyllnad till 4 byte.
    return _pad(s.encode("utf-8") + b"\0")


def encode(address: str, *args) -> bytes:
    """Kodar ett OSC-meddelande. int -> i, float -> f, str -> s, bytes -> b."""
    tags = ","
    data = b""
    for a in args:
        if isinstance(a, bool):
            raise TypeError("bool stöds inte (LLF använder inte T/F)")
        if isinstance(a, int):
            tags += "i"
            data += struct.pack(">i", a)
        elif isinstance(a, float):
            tags += "f"
            data += struct.pack(">f", a)
        elif isinstance(a, str):
            tags += "s"
            data += _str(a)
        elif isinstance(a, (bytes, bytearray)):
            tags += "b"
            data += struct.pack(">i", len(a)) + _pad(bytes(a))
        else:
            raise TypeError(f"okänd OSC-typ: {type(a)}")
    return _str(address) + _str(tags) + data


def _read_str(buf: bytes, i: int):
    end = buf.index(b"\0", i)
    s = buf[i:end].decode("utf-8", "replace")
    i = end + 1
    i += -i % 4
    return s, i


def decode(buf: bytes):
    """Avkodar ett OSC-meddelande -> (adress, [argument]). Bundles packas upp till första meddelandet."""
    if buf.startswith(b"#bundle\0"):
        # #bundle, 8 byte tidstämpel, sedan (int32 storlek, element)*
        i = 16
        out = []
        while i + 4 <= len(buf):
            (n,) = struct.unpack(">i", buf[i:i + 4])
            out.append(decode(buf[i + 4:i + 4 + n]))
            i += 4 + n
        return ("#bundle", out)
    addr, i = _read_str(buf, 0)
    if i >= len(buf):
        return addr, []
    tags, i = _read_str(buf, i)
    args = []
    for t in tags[1:]:
        if t == "i":
            args.append(struct.unpack(">i", buf[i:i + 4])[0]); i += 4
        elif t == "f":
            args.append(struct.unpack(">f", buf[i:i + 4])[0]); i += 4
        elif t == "s":
            s, i = _read_str(buf, i); args.append(s)
        elif t == "b":
            (n,) = struct.unpack(">i", buf[i:i + 4]); i += 4
            args.append(buf[i:i + n]); i += n + (-n % 4)
        elif t == "h":
            args.append(struct.unpack(">q", buf[i:i + 8])[0]); i += 8
        elif t == "d":
            args.append(struct.unpack(">d", buf[i:i + 8])[0]); i += 8
        elif t == "T":
            args.append(True)
        elif t == "F":
            args.append(False)
        elif t == "N":
            args.append(None)
        else:
            raise ValueError(f"okänd OSC-typtagg {t!r}")
    return addr, args
