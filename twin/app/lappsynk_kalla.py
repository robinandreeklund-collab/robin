"""Läppsynken direkt ur källan: en video av exakt de ljud- och bildpaket som /api/rt skickar (ljudet och dess bilder
som servern parar ihop), utan webbläsare eller nät. Visar ansiktsmodellens egen förskjutning; mät sedan med
lappsynk.py. Svaren sparas inte (test=1).
  brain\\.venv\\Scripts\\python.exe twin\\app\\lappsynk_kalla.py <ut.mp4>"""
import base64
import json
import subprocess
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path

FRAGOR = ["Walk me through the architecture behind you, piece by piece.",
          "How do you keep your voice and your face in sync on a single GPU?",
          "Tell me about the nastiest bug you hit while building this, and how you fixed it.",
          "What's your best advice for someone who wants to build an AI version of themselves?"]


def main():
    ut = Path(sys.argv[1])
    td = Path(tempfile.mkdtemp(prefix="lappkalla_"))
    pcm, n = bytearray(), 0
    for q in FRAGOR:
        req = urllib.request.Request("http://127.0.0.1:8790/api/rt", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"text": q, "vem": "robin", "test": True, "sprak": "en"}).encode())
        with urllib.request.urlopen(req, timeout=300) as r:
            for rad in r:
                ev = json.loads(rad)
                if ev.get("type") != "av":
                    continue
                a = base64.b64decode(ev.get("audio") or "")
                fr = ev.get("frames") or []
                # paketets ljud fyller exakt dess bilder (960 prov per bild); saknas ljud fylls tystnad
                behov = len(fr) * 960 * 2
                pcm += a[:behov] + b"\0" * max(0, behov - len(a))
                for f in fr:
                    (td / f"{n:06d}.jpg").write_bytes(base64.b64decode(f))
                    n += 1
    with wave.open(str(td / "ljud.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(bytes(pcm))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "25", "-i", str(td / "%06d.jpg"), "-i", str(td / "ljud.wav"),
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(ut)], check=True)
    print(f"{n} bilder, {len(pcm) / 48000:.1f} s ljud -> {ut}")


if __name__ == "__main__":
    main()
