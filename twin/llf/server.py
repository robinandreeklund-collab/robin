"""Inspelningsstation för Live Link Face (LLF): datorn visar en instruktion i taget och styr telefonen via OSC.

  python twin/llf/server.py [--telefon 192.168.50.23] [--http-port 8795]

Öppna sedan http://127.0.0.1:8795 på datorn. Allt sparas lokalt i twin/private/livelinkface/<datum>/
(gitignorerat). Inget skickas någon annanstans än till telefonen på det lokala nätet.

Portar (alla ändringsbara med flaggor):
  HTTP  127.0.0.1:8795   sidan (bara den här datorn; --lan öppnar den för hemnätet)
  UDP   8000             OSC från telefonen (svar som /RecordStopConfirm, /Battery ...)
  UDP   -> telefon:8000  OSC till telefonen (/RecordStart, /RecordStop, /Transport ...)
  TCP   8796             filöverföringen: telefonen ansluter hit efter /Transport och skickar filen
  UDP   11111            Live Link (ARKit-blendshapes per bild), bara när LLF är i ARKit-läget

OSC-kommandona följer Epics dokumentation för Live Link Face, se PROTOKOLL i README.md.
"""
import argparse
import csv
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import livelink  # noqa: E402
import osc  # noqa: E402

HAR = Path(__file__).resolve().parent
TWIN = HAR.parent
# LLF_MAPP pekar om sparmappen, t.ex. till huvudrepot när servern körs från en arbetskopia.
PRIVATE = Path(os.environ.get("LLF_MAPP") or TWIN / "private" / "livelinkface")
INSTR = HAR / "instruktioner.json"


def nu_iso():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def lan_ip_mot(ip: str) -> str:
    """Den här datorns IP på det nät där telefonen finns (ingen trafik skickas, bara routing-uppslag)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((ip or "192.168.1.1", 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def aterbruk(sock):
    # På Windows låter SO_REUSEADDR två program dela samma port tyst; där vill vi hellre få ett fel.
    if os.name != "nt":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)


def sakert_namn(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)[:120] or "fil"


class Station:
    def __init__(self, a):
        self.a = a
        self.lock = threading.RLock()
        self.dag = datetime.now().strftime("%Y-%m-%d")
        self.mapp = PRIVATE / self.dag
        self.mapp.mkdir(parents=True, exist_ok=True)
        self.statusfil = self.mapp / "station_status.json"
        self.status = json.loads(self.statusfil.read_text("utf-8")) if self.statusfil.exists() else {}
        self.telefon_ip = a.telefon or self.status.get("_telefon_ip", "")
        self.telefon_senast = None
        self.batteri = None
        self.logg = []
        self.aktiv = None           # pågående tagning (dict) eller None
        self.senaste = None         # senaste tagningens resultat för sidan
        self.svar = {}              # OSC-adress -> (tid, args), för att vänta på bekräftelser
        self.svar_cv = threading.Condition(self.lock)
        self.ll_tider = []          # mottagningstider för fps
        self.ll_subjekt = ""
        self.ll_csv = None
        self.hamtar = 0             # tagningar vars filer hämtas just nu (ny inspelning spärras då)
        self.hamt_lock = threading.Lock()  # en överföring i taget
        self.osc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        aterbruk(self.osc_sock)
        self.osc_sock.bind(("0.0.0.0", a.osc_lyssna))

    # ---------- logg och status ----------
    def log(self, text):
        rad = f"{datetime.now():%H:%M:%S} {text}"
        print(rad, flush=True)
        with self.lock:
            self.logg.append(rad)
            del self.logg[:-200]

    def spara_status(self):
        with self.lock:
            self.status["_telefon_ip"] = self.telefon_ip
            self.statusfil.write_text(json.dumps(self.status, indent=2, ensure_ascii=False), "utf-8")

    def instruktioner(self):
        return json.loads(INSTR.read_text("utf-8"))

    # ---------- OSC ----------
    def skicka(self, adress, *args):
        if not self.telefon_ip:
            raise RuntimeError("Telefonens IP saknas. Skriv in den överst på sidan.")
        self.osc_sock.sendto(osc.encode(adress, *args), (self.telefon_ip, self.a.osc_telefon))
        self.log(f"-> {adress} {' '.join(map(str, args))}")

    def kontakta(self):
        """Säger åt telefonen vart den ska skicka sina OSC-svar och frågar efter batteriet."""
        mig = lan_ip_mot(self.telefon_ip)
        self.skicka("/OSCSetSendTarget", mig, self.a.osc_lyssna)
        if self.a.livelink_mal:
            # Lägger till datorn som Live Link-mål (tar inte bort andra mål, t.ex. Unreal).
            self.skicka("/AddLiveLinkAddress", mig, self.a.livelink_port)
        self.skicka("/BatteryQuery")

    def osc_loop(self):
        while True:
            try:
                data, (ip, port) = self.osc_sock.recvfrom(65536)
                if port == self.a.osc_lyssna and ip.startswith("127."):
                    continue  # vårt eget paket (telefonens IP satt till den här datorn)
                adr, args = osc.decode(data)
            except Exception as e:  # noqa: BLE001
                self.log(f"trasigt OSC-paket: {e}")
                continue
            with self.lock:
                self.telefon_senast = time.time()
                if not self.telefon_ip:
                    self.telefon_ip = ip
                if adr == "/Battery" and args:
                    self.batteri = float(args[0])
                self.svar[adr] = (time.time(), args)
                self.svar_cv.notify_all()
            if adr not in ("/Battery", "/Thermals"):
                visa = [a if not isinstance(a, bytes) else f"<{len(a)} byte>" for a in args]
                self.log(f"<- {adr} {visa}")

    def vanta_pa(self, adress, efter, timeout):
        slut = time.time() + timeout
        with self.lock:
            while True:
                s = self.svar.get(adress)
                if s and s[0] >= efter:
                    return s[1]
                kvar = slut - time.time()
                if kvar <= 0:
                    return None
                self.svar_cv.wait(kvar)

    def anvand_osc(self):
        """OSC används om telefonens IP finns. Med RTSP hoppar vi över OSC tills telefonen svarat en gång."""
        if self.a.manuell or not self.telefon_ip:
            return False
        return not self.a.rtsp or self.telefon_senast is not None

    def manuell(self):
        return not self.anvand_osc() and not self.a.rtsp

    # ---------- RTSP: datorn spelar själv in telefonens ström (video + ljud) ----------
    def rtsp_start(self, mapp):
        url = self.a.rtsp
        rå = mapp / "rtsp.mkv"  # mkv tål avbrott; görs om till mp4 efter stopp
        cmd = [self.a.ffmpeg, "-hide_banner", "-loglevel", "error", "-rtsp_transport", "tcp", "-timeout", "5000000",
               "-i", url, "-map", "0", "-c", "copy", "-y", str(rå)]
        logg = open(mapp / "rtsp_ffmpeg.log", "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=logg, stderr=subprocess.STDOUT)
        self.log(f"RTSP-inspelning startad från {url}")
        return {"proc": proc, "fil": rå, "logg": logg}

    def rtsp_stopp(self, r):
        proc = r["proc"]
        try:
            proc.stdin.write(b"q"); proc.stdin.flush()  # ffmpeg avslutar filen snyggt på 'q'
        except OSError:
            pass
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
        r["logg"].close()
        rå = r["fil"]
        if not rå.exists() or rå.stat().st_size == 0:
            return None, f"ingen RTSP-video (ffmpeg kod {proc.returncode}, se rtsp_ffmpeg.log)"
        mp4 = rå.with_name("video.mp4")
        ok = subprocess.run([self.a.ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(rå), "-map", "0",
                             "-c", "copy", "-movflags", "+faststart", "-y", str(mp4)]).returncode == 0
        if ok and mp4.exists() and mp4.stat().st_size > 0:
            rå.unlink()
            return mp4, None
        return rå, None

    # ---------- tagningar ----------
    def start(self, ins_id):
        ins = {x["id"]: x for x in self.instruktioner()["instruktioner"]}.get(ins_id)
        if not ins:
            raise RuntimeError(f"okänd instruktion {ins_id}")
        with self.lock:
            if self.aktiv:
                raise RuntimeError("en tagning pågår redan")
            if self.hamtar:
                raise RuntimeError("vänta: telefonen skickar fortfarande filerna från förra tagningen")
            st = self.status.setdefault(ins_id, {})
            take = st.get("tagningar", 0) + 1
            slate = sakert_namn(ins_id)
            mapp = self.mapp / f"{slate}_{take:02d}"
            mapp.mkdir(parents=True, exist_ok=True)
            self.aktiv = {"instruktion": ins, "slate": slate, "take": take, "mapp": mapp,
                          "start_skickad": nu_iso(), "t_start": time.time(), "markeringar": []}
            self.ll_csv_open(mapp)
            self.aktiv["manuell"] = self.manuell()
            self.aktiv["osc"] = self.anvand_osc()
            if self.a.rtsp:
                self.aktiv["rtsp"] = self.rtsp_start(mapp)
        if not self.aktiv["osc"]:
            if self.a.rtsp:
                return {"slate": slate, "take": take, "bekraftad": True, "rtsp": True}
            self.log(f"manuellt läge: {slate} #{take} – tryck inspelning i LLF-appen nu")
            return {"slate": slate, "take": take, "bekraftad": False, "manuell": True}
        self.skicka("/RecordStart", slate, take)
        bek = self.vanta_pa("/RecordStartConfirm", self.aktiv["t_start"], 3.0)
        with self.lock:
            self.aktiv["start_bekraftad"] = {"tid": nu_iso(), "args": bek} if bek is not None else None
        if bek is None:
            self.log("ingen /RecordStartConfirm inom 3 s (spelar telefonen in? är OSC-målet satt?)")
        return {"slate": slate, "take": take, "bekraftad": bek is not None}

    def markera(self, handelse):
        with self.lock:
            if self.aktiv:
                self.aktiv["markeringar"].append({"handelse": handelse, "tid": nu_iso(),
                                                  "sek_fran_start": round(time.time() - self.aktiv["t_start"], 3)})

    def stopp(self, avbruten=False):
        with self.lock:
            akt = self.aktiv
            if not akt:
                return {"ok": False}
        t = time.time()
        if not akt.get("osc"):
            bek = None
        else:
            self.skicka("/RecordStop")
            bek = self.vanta_pa("/RecordStopConfirm", t, 8.0)
        with self.lock:
            self.ll_csv_close()
            akt["stopp_skickad"] = nu_iso()
            akt["stopp_bekraftad"] = {"tid": nu_iso(), "args": bek} if bek is not None else None
            akt["avbruten"] = avbruten
            self.aktiv = None
        filer = [a for a in (bek or [])[1:] if isinstance(a, str) and a]
        rtsp_text = ""
        if akt.get("rtsp"):
            video, fel = self.rtsp_stopp(akt.pop("rtsp"))
            akt["rtsp_video"] = video.name if video else None
            if video:
                mb = video.stat().st_size / 1e6
                rtsp_text = f"{video.name} {mb:.0f} MB sparad"
                self.log(f"{akt['slate']} #{akt['take']}: {rtsp_text}")
            else:
                rtsp_text = fel
                self.log(f"{akt['slate']} #{akt['take']}: {fel}")
        self.skriv_info(akt, filer)
        if not akt.get("osc") and "rtsp_video" in akt:
            ok = akt["rtsp_video"] is not None
            self.senaste = {"text": f"{akt['slate']} #{akt['take']}: {rtsp_text} i {akt['mapp']}", "klar": ok, "fel": not ok}
        elif akt.get("manuell"):
            self.senaste = {"text": f"{akt['slate']} #{akt['take']}: tiderna sparade. Stoppa inspelningen i LLF-appen. "
                                    "Hämta filerna efteråt med importera.py.", "klar": True}
        elif bek is None:
            self.senaste = {"text": f"{akt['slate']} #{akt['take']}: telefonen bekräftade inte stoppet. "
                                    "Filen finns kvar i LLF-appen.", "fel": True}
        elif not filer:
            self.senaste = {"text": f"{akt['slate']} #{akt['take']}: stoppad, men telefonen gav inga filsökvägar.", "fel": True}
        else:
            self.senaste = {"text": f"{akt['slate']} #{akt['take']}: hämtar {len(filer)} fil(er) från telefonen …"}
            with self.lock:
                self.hamtar += 1
            threading.Thread(target=self.hamta_filer, args=(akt, filer), daemon=True).start()
        lyckad = bek is not None or bool(akt.get("rtsp_video"))
        with self.lock:
            if not avbruten and lyckad:
                st = self.status.setdefault(akt["instruktion"]["id"], {})
                st["tagningar"] = akt["take"]
                st["klar"] = True
                st.pop("hoppad", None)
            self.spara_status()
        return {"ok": True, "filer": filer}

    def hoppa(self, ins_id):
        with self.lock:
            self.status.setdefault(ins_id, {})["hoppad"] = True
            self.spara_status()

    def skriv_info(self, akt, filer, mottagna=None):
        info = {
            "instruktion": akt["instruktion"],
            "slate": akt["slate"], "take": akt["take"],
            "start_skickad": akt["start_skickad"], "start_bekraftad": akt.get("start_bekraftad"),
            "markeringar": akt["markeringar"],
            "stopp_skickad": akt.get("stopp_skickad"), "stopp_bekraftad": akt.get("stopp_bekraftad"),
            "avbruten": akt.get("avbruten", False),
            "filer_pa_telefonen": filer,
            "mottagna_filer": mottagna or [],
            "livelink_csv": "livelink.csv" if (akt["mapp"] / "livelink.csv").exists() else None,
            "telefon_ip": self.telefon_ip,
            "manuell": akt.get("manuell", False),
            "rtsp_url": self.a.rtsp or None,
            "rtsp_video": akt.get("rtsp_video"),
        }
        for x in akt["mapp"].glob("*.del"):  # rest av en avbruten överföring som nu hämtats om
            if (akt["mapp"] / x.stem).exists():
                x.unlink()
        (akt["mapp"] / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), "utf-8")

    # ---------- /Transport: telefonen skickar filen över TCP ----------
    def hamta_filer(self, akt, filer):
        try:
            with self.hamt_lock:
                self._hamta_filer(akt, filer)
        finally:
            with self.lock:
                self.hamtar = max(0, self.hamtar - 1)

    def hamta_saknade(self):
        """Ber telefonen skicka om filer som inte kom fram (t.ex. om överföringen bröts)."""
        jobb = []
        for info in sorted(self.mapp.glob("*/info.json")):
            d = json.loads(info.read_text("utf-8"))
            fatt = {m["fran"] for m in d.get("mottagna_filer", [])}
            saknas = [f for f in d.get("filer_pa_telefonen", []) if f not in fatt]
            if saknas:
                akt = {"instruktion": d["instruktion"], "slate": d["slate"], "take": d["take"], "mapp": info.parent,
                       "start_skickad": d["start_skickad"], "start_bekraftad": d.get("start_bekraftad"),
                       "markeringar": d.get("markeringar", []), "stopp_skickad": d.get("stopp_skickad"),
                       "stopp_bekraftad": d.get("stopp_bekraftad"), "avbruten": d.get("avbruten", False),
                       "manuell": d.get("manuell", False), "rtsp_video": d.get("rtsp_video"),
                       "tidigare_mottagna": d.get("mottagna_filer", [])}
                jobb.append((akt, saknas))
        for akt, saknas in jobb:
            with self.lock:
                self.hamtar += 1
            self.log(f"hämtar om {len(saknas)} fil(er) för {akt['mapp'].name}")
            threading.Thread(target=self.hamta_filer, args=(akt, saknas), daemon=True).start()
        return len(jobb)

    def _hamta_filer(self, akt, filer):
        mig = lan_ip_mot(self.telefon_ip)
        mottagna = []
        for sokvag in filer:
            namn = sakert_namn(Path(sokvag.replace("\\", "/")).name)
            mal = akt["mapp"] / namn
            klar = threading.Event()
            resultat = {}
            with self.lock:
                self.vantande = (mal, klar, resultat)
            self.skicka("/Transport", f"{mig}:{self.a.tcp_port}", sokvag)
            if not klar.wait(self.a.transport_timeout):
                self.log(f"ingen överföring av {namn} inom {self.a.transport_timeout} s")
                continue
            if resultat.get("fel"):
                self.log(f"överföringen av {namn} misslyckades: {resultat['fel']}")
                continue
            mottagna.append({"fil": mal.name, "bytes": resultat["bytes"], "fran": sokvag})
        with self.lock:
            self.vantande = None
        tidigare = akt.get("tidigare_mottagna", [])
        alla = json.loads((akt["mapp"] / "info.json").read_text("utf-8")).get("filer_pa_telefonen", filer) if tidigare else filer
        self.skriv_info(akt, alla, tidigare + mottagna)
        ok = len(mottagna) == len(filer)
        mb = sum(m["bytes"] for m in mottagna) / 1e6
        self.senaste = {"text": f"{akt['slate']} #{akt['take']}: {len(mottagna)}/{len(filer)} filer sparade "
                                f"({mb:.0f} MB) i {akt['mapp']}",
                        "klar": ok, "fel": not ok}
        self.log(self.senaste["text"])

    vantande = None

    def tcp_loop(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        aterbruk(srv)
        srv.bind(("0.0.0.0", self.a.tcp_port))
        srv.listen(4)
        while True:
            c, (ip, _) = srv.accept()
            threading.Thread(target=self.ta_emot, args=(c, ip), daemon=True).start()

    def ta_emot(self, c, ip):
        with self.lock:
            v = self.vantande
        if v is None:
            # Ingen väntar på en fil: spara ändå så att inget går förlorat.
            mal = self.mapp / f"okand_{int(time.time())}.bin"
            klar, resultat = threading.Event(), {}
        else:
            mal, klar, resultat = v
        self.log(f"tar emot {mal.name} från {ip} …")
        try:
            n = las_transport(c, mal)
            resultat["bytes"] = n
            self.log(f"{mal.name}: {n / 1e6:.1f} MB")
        except Exception as e:  # noqa: BLE001
            resultat["fel"] = str(e)
        finally:
            c.close()
            klar.set()

    # ---------- Live Link (UDP 11111) ----------
    def ll_csv_open(self, mapp):
        self.ll_fil = open(mapp / "livelink.csv", "w", newline="", encoding="utf-8")
        self.ll_csv = csv.writer(self.ll_fil)
        self.ll_csv.writerow(["mottagen_unix", "subjekt", "bild", "subbild", "fps"] + livelink.NAMN)
        self.ll_rader = 0

    def ll_csv_close(self):
        if self.ll_csv:
            self.ll_fil.close()
            self.ll_csv = None
            if self.ll_rader == 0:
                Path(self.ll_fil.name).unlink(missing_ok=True)

    def ll_loop(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        aterbruk(s)
        s.bind(("0.0.0.0", self.a.livelink_port))
        while True:
            data, _ = s.recvfrom(65536)
            p = livelink.parse(data)
            if not p:
                continue
            t = time.time()
            with self.lock:
                self.ll_tider.append(t)
                self.ll_tider = [x for x in self.ll_tider if x > t - 2]
                self.ll_subjekt = p["subjekt"]
                if self.ll_csv:
                    self.ll_csv.writerow([f"{t:.6f}", p["subjekt"], p["bild"], p["subbild"], p["fps"]]
                                         + [f"{v:.5f}" for v in p["varden"]])
                    self.ll_rader += 1

    # ---------- sidans tillstånd ----------
    def state(self):
        cfg = self.instruktioner()
        with self.lock:
            t = time.time()
            ll = [x for x in self.ll_tider if x > t - 2]
            return {
                "instruktioner": cfg["instruktioner"], "nedrakning": cfg.get("nedrakning", 3),
                "status": {k: v for k, v in self.status.items() if not k.startswith("_")},
                "telefon": {"ip": self.telefon_ip, "batteri": self.batteri,
                            "sekunder_sedan": None if self.telefon_senast is None else t - self.telefon_senast},
                "livelink": {"fps": len(ll) / 2, "subjekt": self.ll_subjekt},
                "mapp": str(self.mapp),
                "aktiv": None if not self.aktiv else {"slate": self.aktiv["slate"], "take": self.aktiv["take"]},
                "senaste": self.senaste, "logg": self.logg[-20:], "manuell": self.manuell(),
                "rtsp": self.a.rtsp or None, "hamtar": self.hamtar,
            }


def las_transport(c, mal: Path) -> int:
    """Läser en fil som LLF skickar efter /Transport.

    Enligt Epics dokumentation ("Recording Face Animation on iOS Device"): först en int32 med filens
    totala storlek i byte, big-endian, sedan filens innehåll. En fil per /Transport. Vi skriver till en .del-fil och byter namn när allt kommit fram.
    """
    def exakt(n):
        b = b""
        while len(b) < n:
            d = c.recv(n - len(b))
            if not d:
                raise ConnectionError(f"anslutningen bröts efter {len(b)} av {n} byte")
            b += d
        return b

    (storlek,) = struct.unpack(">i", exakt(4))
    if storlek < 0:
        raise ValueError(f"orimlig storlek {storlek}")
    tmp = mal.with_suffix(mal.suffix + ".del")
    kvar = storlek
    with open(tmp, "wb") as f:
        while kvar:
            d = c.recv(min(1 << 20, kvar))
            if not d:
                raise ConnectionError(f"anslutningen bröts, {kvar} byte saknas")
            f.write(d)
            kvar -= len(d)
    tmp.replace(mal)
    return storlek


def gor_handler(st: Station):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def svara(self, kod, obj=None, typ="application/json", data=None):
            data = data if data is not None else json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(kod)
            self.send_header("Content-Type", typ + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self.svara(200, typ="text/html", data=(HAR / "index.html").read_bytes())
            if self.path == "/api/state":
                return self.svara(200, st.state())
            self.svara(404, {"fel": "finns inte"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            try:
                if self.path == "/api/start":
                    return self.svara(200, st.start(body["id"]))
                if self.path == "/api/stopp":
                    return self.svara(200, st.stopp(bool(body.get("avbruten"))))
                if self.path == "/api/markera":
                    st.markera(body.get("handelse", ""))
                    return self.svara(200, {"ok": True})
                if self.path == "/api/hamta_saknade":
                    return self.svara(200, {"tagningar": st.hamta_saknade()})
                if self.path == "/api/hoppa":
                    st.hoppa(body["id"])
                    return self.svara(200, {"ok": True})
                if self.path == "/api/telefon":
                    ip = body.get("ip", "").strip()
                    socket.inet_aton(ip)
                    with st.lock:
                        st.telefon_ip = ip
                        st.spara_status()
                    if not st.a.manuell:
                        st.kontakta()
                    return self.svara(200, {"ok": True})
                self.svara(404, {"fel": "finns inte"})
            except Exception as e:  # noqa: BLE001
                st.log(f"fel: {e}")
                self.svara(400, {"fel": str(e)})
    return H


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--telefon", default="", help="telefonens IP på hemnätet (kan också skrivas in på sidan)")
    p.add_argument("--http-port", type=int, default=8795)
    p.add_argument("--lan", action="store_true", help="öppna sidan för hela hemnätet (annars bara 127.0.0.1)")
    p.add_argument("--osc-telefon", type=int, default=8000,
                   help="porten som står under OSC Listener i LLF-appens inställningar (Epic anger ingen standard)")
    p.add_argument("--osc-lyssna", type=int, default=8000, help="porten där datorn tar emot telefonens OSC-svar")
    p.add_argument("--tcp-port", type=int, default=8796, help="porten för filöverföringen (/Transport)")
    p.add_argument("--livelink-port", type=int, default=11111)
    p.add_argument("--transport-timeout", type=float, default=300.0)
    p.add_argument("--manuell", action="store_true",
                   help="styr inte telefonen (t.ex. Android-appen utan OSC): sidan sparar bara instruktioner och tider")
    p.add_argument("--rtsp", nargs="?", const="auto", default="",
                   help="spela in telefonens RTSP-ström på datorn (video + ljud). Utan värde: rtsp://<telefon>:8554/stream")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--inte-livelink-mal", dest="livelink_mal", action="store_false",
                   help="lägg inte till datorn som Live Link-mål i appen")
    a = p.parse_args()

    if a.rtsp == "auto":
        if not a.telefon:
            p.error("--rtsp utan adress kräver --telefon")
        a.rtsp = f"rtsp://{a.telefon}:8554/stream"
    st = Station(a)
    for f in (st.osc_loop, st.tcp_loop, st.ll_loop):
        threading.Thread(target=f, daemon=True).start()
    if st.telefon_ip and not a.manuell:
        try:
            st.kontakta()
        except OSError as e:
            st.log(f"kunde inte nå telefonen: {e}")
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"
    srv = ThreadingHTTPServer((host, a.http_port), gor_handler(st))
    print(f"Inspelningsstationen: http://127.0.0.1:{a.http_port}   (sparar i {st.mapp})", flush=True)
    print(f"Datorns IP mot telefonen: {lan_ip_mot(st.telefon_ip)}  OSC {a.osc_lyssna}/udp, filer {a.tcp_port}/tcp, "
          f"Live Link {a.livelink_port}/udp", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
