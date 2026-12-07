"""En låtsastelefon som beter sig som Live Link Face, för att prova stationen utan riktig telefon.

  python twin/llf/server.py --telefon 127.0.0.1 --osc-telefon 9000 --osc-lyssna 8001 --http-port 8799
  python twin/llf/falsk_telefon.py --port 9000

Svarar på /OSCSetSendTarget, /BatteryQuery, /RecordStart, /RecordStop och /Transport som appen gör enligt
Epics dokumentation, och skickar Live Link-paket till 11111 medan den "spelar in". Filerna den skickar är
påhittade (slumpbytes), ingen video.
"""
import argparse
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import livelink  # noqa: E402
import osc  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--livelink-port", type=int, default=11111)
    p.add_argument("--storlek", type=int, default=3_000_000, help="storlek på den påhittade videofilen")
    a = p.parse_args()

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", a.port))
    mal = None
    spelar = threading.Event()
    filer = {}

    def ll():
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        n = 0
        while True:
            if spelar.is_set():
                v = [((n + i) % 100) / 100 for i in range(61)]
                u.sendto(livelink.build("FalskTelefon", "falsk", n, v), ("127.0.0.1", a.livelink_port))
                n += 1
            time.sleep(1 / 60)

    threading.Thread(target=ll, daemon=True).start()
    print(f"låtsastelefonen lyssnar på OSC {a.port}/udp", flush=True)
    slate, take = "", 0
    while True:
        data, avs = s.recvfrom(65536)
        adr, args = osc.decode(data)
        print("<-", adr, args, flush=True)
        if adr == "/OSCSetSendTarget":
            mal = (args[0], args[1])
            s.sendto(osc.encode("/AppActivated"), mal)
        elif mal is None:
            continue
        elif adr == "/BatteryQuery":
            s.sendto(osc.encode("/Battery", 0.87), mal)
        elif adr == "/RecordStart":
            slate, take = args[0], args[1]
            spelar.set()
            s.sendto(osc.encode("/RecordStartConfirm", "10:44:47:07.940"), mal)
        elif adr == "/RecordStop":
            spelar.clear()
            mov = f"/var/mobile/Containers/Data/takes/{slate}_{take}/{slate}_{take}_iPhone.mov"
            csvf = f"/var/mobile/Containers/Data/takes/{slate}_{take}/{slate}_{take}_iPhone.csv"
            filer[mov] = os.urandom(a.storlek)
            filer[csvf] = b"Timecode,BlendShapeCount,EyeBlinkLeft\n10:44:47:07.940,61,0.1\n"
            s.sendto(osc.encode("/RecordStopConfirm", "10:45:10:00.000", csvf, mov), mal)
        elif adr == "/Transport":
            ip, port = args[0].rsplit(":", 1)
            data = filer.get(args[1], b"")
            c = socket.create_connection((ip, int(port)))
            c.sendall(struct.pack(">I", len(data)) + data)
            c.close()
            print(f"skickade {len(data)} byte av {args[1]}", flush=True)


if __name__ == "__main__":
    main()
