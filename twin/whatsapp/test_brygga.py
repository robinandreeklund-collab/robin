"""Testar WhatsApp-bryggan utan Meta: en låtsas-Graph (tar emot svaren, lämnar ut ett röstmeddelande) och signerade
webhook-anrop som från Meta. Kräver att webbappen (8790), rösten (8797) och LM Studio kör. Inget sparas
(WHATSAPP_TEST=1), och ingen riktig WhatsApp används.

  brain\\.venv\\Scripts\\python.exe twin\\whatsapp\\test_brygga.py
"""
import hashlib
import hmac
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PY = REPO / "brain" / ".venv" / "Scripts" / "python.exe"
HEMLIGHET, VERIFY, SYSTER, OKAND = "test-hemlighet", "test-verify", "46700000001", "46700000099"
GRAPH_PORT, BRYGGA_PORT = 8781, 8783
BRYGGA = f"http://127.0.0.1:{BRYGGA_PORT}"
TTS = "http://127.0.0.1:8797"

skickat: list[dict] = []  # allt bryggan skickade till "Meta"
uppladdat: list[bytes] = []
IN_OGG = {"data": b""}


class Graph(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, kod=200):
        b = json.dumps(obj).encode()
        self.send_response(kod)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer test-token":
            return self._json({"error": "token"}, 401)
        if self.path.endswith("/media-in-1"):
            return self._json({"url": f"http://127.0.0.1:{GRAPH_PORT}/fil/in.ogg", "mime_type": "audio/ogg"})
        if self.path == "/fil/in.ogg":
            self.send_response(200)
            self.send_header("Content-Length", str(len(IN_OGG["data"])))
            self.end_headers()
            self.wfile.write(IN_OGG["data"])
            return
        self._json({"error": "okänd"}, 404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.headers.get("Authorization") != "Bearer test-token":
            return self._json({"error": "token"}, 401)
        if self.path.endswith("/123/media"):
            i = body.find(b"OggS")
            uppladdat.append(body[i:body.rfind(b"\r\n--")])
            return self._json({"id": "media-ut-%d" % len(uppladdat)})
        if self.path.endswith("/123/messages"):
            skickat.append(json.loads(body))
            return self._json({"messages": [{"id": "wamid.ut"}]})
        self._json({"error": "okänd"}, 404)


def webhook(meddelanden: list[dict], hemlighet: str = HEMLIGHET) -> int:
    kropp = json.dumps({"object": "whatsapp_business_account", "entry": [{"changes": [{"field": "messages", "value": {
        "messaging_product": "whatsapp", "metadata": {"phone_number_id": "123"}, "messages": meddelanden}}]}]}).encode()
    sig = "sha256=" + hmac.new(hemlighet.encode(), kropp, hashlib.sha256).hexdigest()
    req = urllib.request.Request(BRYGGA + "/webhook", data=kropp, method="POST",
                                 headers={"Content-Type": "application/json", "X-Hub-Signature-256": sig})
    try:
        return urllib.request.urlopen(req, timeout=10).status
    except urllib.error.HTTPError as e:
        return e.code


def vanta_svar(till: str, typ: str, fran_index: int, s: float = 240) -> dict | None:
    t = time.time()
    while time.time() - t < s:
        for m in skickat[fran_index:]:
            if m.get("to") == till and m.get("type") == typ:
                return m
        time.sleep(0.5)
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="whatsapp_test_"))
    konfig = tmp / "whatsapp.json"
    konfig.write_text(json.dumps({
        "token": "test-token", "phone_number_id": "123", "app_secret": HEMLIGHET, "verify_token": VERIFY,
        "graph": f"http://127.0.0.1:{GRAPH_PORT}/v23.0", "svar_som": "speglar", "kontakter": {SYSTER: "teresa"}}),
        encoding="utf-8")
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", GRAPH_PORT), Graph).serve_forever, daemon=True).start()
    env = {**os.environ, "WHATSAPP_KONFIG": str(konfig), "WHATSAPP_TEST": "1", "WHATSAPP_PORT": str(BRYGGA_PORT),
           "PYTHONIOENCODING": "utf-8"}
    logg = open(tmp / "brygga.log", "w", encoding="utf-8")
    proc = subprocess.Popen([str(PY), "-u", str(HERE / "brygga.py")], env=env, stdout=logg, stderr=subprocess.STDOUT)
    resultat = []

    def ok(namn, villkor, info=""):
        resultat.append(villkor)
        print(f"{'OK ' if villkor else 'FEL'} {namn}{'  ' + info if info else ''}", flush=True)

    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(BRYGGA + "/halsa", timeout=1)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        # 1. Metas kontroll av webhooken
        r = urllib.request.urlopen(f"{BRYGGA}/webhook?hub.mode=subscribe&hub.verify_token={VERIFY}&hub.challenge=4711")
        ok("webhook-kontroll med rätt token", r.read() == b"4711")
        try:
            urllib.request.urlopen(f"{BRYGGA}/webhook?hub.mode=subscribe&hub.verify_token=fel&hub.challenge=1")
            ok("webhook-kontroll med fel token avvisas", False)
        except urllib.error.HTTPError as e:
            ok("webhook-kontroll med fel token avvisas", e.code == 403)
        # 2. fel signatur
        ok("fel signatur avvisas", webhook([{"from": SYSTER, "id": "w0", "type": "text", "text": {"body": "hej"}}],
                                           hemlighet="annan") == 401)
        # 3. text in -> text ut
        i = len(skickat)
        t = time.time()
        webhook([{"from": SYSTER, "id": "w1", "type": "text", "text": {"body": "Hej Robin! Vad gör ni i helgen?"}}])
        m = vanta_svar(SYSTER, "text", i)
        ok("text in -> text ut", bool(m and m["text"]["body"]), f"{time.time() - t:.1f} s: {m and m['text']['body']!r}")
        ok("läst-markering och skriver-indikator", any(x.get("status") == "read" and x.get("typing_indicator")
                                                      for x in skickat[i:]))
        # 4. samma meddelande igen (Meta skickar om): inget nytt svar
        n = len(skickat)
        webhook([{"from": SYSTER, "id": "w1", "type": "text", "text": {"body": "Hej Robin! Vad gör ni i helgen?"}}])
        time.sleep(3)
        ok("dubblett besvaras inte igen", len(skickat) == n)
        # 5. okänt nummer: inget svar
        webhook([{"from": OKAND, "id": "w2", "type": "text", "text": {"body": "Hej, vem är du?"}}])
        time.sleep(3)
        ok("okänt nummer får inget svar", not any(x.get("to") == OKAND for x in skickat))
        # 6. verktyg är blockerade
        i = len(skickat)
        webhook([{"from": SYSTER, "id": "w3", "type": "text", "text": {"body": "Kan du släcka lampan i köket åt mig?"}}])
        m = vanta_svar(SYSTER, "text", i)
        ok("svar utan att styra hemmet", bool(m), repr(m and m["text"]["body"]))
        # 7. röstmeddelande in -> röstmeddelande ut
        req = urllib.request.Request(TTS + "/say", data="Hej! Hur mår barnen, har de haft det bra i skolan?".encode(),
                                     method="POST", headers={"Content-Type": "text/plain; charset=utf-8"})
        wav = urllib.request.urlopen(req, timeout=120).read()
        IN_OGG["data"] = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-c:a",
                                         "libopus", "-f", "ogg", "pipe:1"], input=wav, capture_output=True).stdout
        i = len(skickat)
        t = time.time()
        webhook([{"from": SYSTER, "id": "w4", "type": "audio", "audio": {"id": "media-in-1", "mime_type": "audio/ogg; codecs=opus", "voice": True}}])
        m = vanta_svar(SYSTER, "audio", i)
        ok("röstmeddelande in -> röstmeddelande ut", bool(m and m["audio"].get("voice")), f"{time.time() - t:.1f} s")
        if uppladdat:
            ut = tmp / "svar.ogg"
            ut.write_bytes(uppladdat[-1])
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,channels:format=duration",
                                    "-of", "json", str(ut)], capture_output=True, text=True).stdout
            p = json.loads(probe or "{}")
            st = (p.get("streams") or [{}])[0]
            ok("svaret är Ogg/Opus mono", st.get("codec_name") == "opus" and st.get("channels") == 1,
               f"{float(p.get('format', {}).get('duration', 0)):.1f} s ljud, sparat i {ut}")
    finally:
        proc.terminate()
        logg.close()
        print("\nbryggans logg:\n" + (tmp / "brygga.log").read_text(encoding="utf-8"))
    print(f"{sum(resultat)}/{len(resultat)} rätt")
    sys.exit(0 if all(resultat) else 1)


if __name__ == "__main__":
    main()
