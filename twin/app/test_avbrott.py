"""Avbrott i webbappen: den riktiga servern mot låtsad hjärna, röst och ansikte, med en tom databas. Inget grafikkort.

  brain/.venv/Scripts/python.exe twin/app/test_avbrott.py           alla prov
  brain/.venv/Scripts/python.exe twin/app/test_avbrott.py --kor     låt servern stå (port 8890) för prov i webbläsaren
"""
import base64
import importlib
import io
import json
import os
import struct
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HAR = Path(__file__).resolve().parent
N = {"token": 0, "rost": 0, "ansikte": 0, "brutna": 0}  # vad de låtsade tjänsterna har räknat
TOKEN_S, NR = 0.05, [0]
KONS, VOK = "bdfgklmnprstv", "aeiouyåäö"


def orden():
    """40 nya ord per svar: upprepar sig hjärnan stryker tvillingens upprepningsfilter svaret."""
    NR[0] += 1
    r = __import__("random").Random(NR[0])
    return ["".join(r.choice(KONS) + r.choice(VOK) for _ in range(3)) + ("." if i % 8 == 7 else "") + " " for i in range(39)] + ["slutet. "]


P = {"hjarna": 8891, "rost": 8892, "ansikte": 8893, "app": 8890}


class Lats(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def svara(self, b, typ="application/json", extra=None):
        self.send_response(200)
        for k, v in {"Content-Type": typ, "Content-Length": str(len(b)), **(extra or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/idle.mp4"):
            return self.svara(TOMGANG, "video/mp4")
        self.svara(json.dumps({"data": [{"id": "robin-hjarna"}], "lyssnarstrom": False, "frames": 100, "lyssna": {}, "gester": []}).encode())

    def bit(self, b):
        self.wfile.write(b"%x\r\n" % len(b) + b + b"\r\n")
        self.wfile.flush()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if "/embeddings" in self.path:
            n = json.loads(body)["input"]
            v = base64.b64encode(struct.pack("<1024f", *([0.03] * 1024))).decode()
            fmt = json.loads(body).get("encoding_format")
            return self.svara(json.dumps({"object": "list", "model": "m", "usage": {"prompt_tokens": 1, "total_tokens": 1}, "data": [
                {"object": "embedding", "index": i, "embedding": v if fmt == "base64" else [0.03] * 1024}
                for i in range(len(n) if isinstance(n, list) else 1)]}).encode())
        if "/rerank" in self.path:
            return self.svara(json.dumps({"poang": [-i for i in range(len(json.loads(body)["texter"]))]}).encode())
        if "/chat/completions" in self.path:
            if not json.loads(body).get("stream"):
                return self.svara(json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}).encode())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for i, o in enumerate(orden() + [None]):
                    time.sleep(TOKEN_S)
                    d = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [
                        {"index": 0, "delta": {"content": o} if o else {}, "finish_reason": None if o else "stop"}]}
                    self.bit(b"data: " + json.dumps(d).encode() + b"\n\n")
                    N["token"] += 1
                self.bit(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                N["brutna"] += 1
            return
        if "/say_stream" in self.path:  # 0,35 s ljud per ord, fyra gånger fortare än realtid
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            ton = (b"\x00\x10" * 24 + b"\x00\xf0" * 24)
            try:
                for _ in range(max(2, 2 * len(body.split()))):
                    pcm = (ton * 90)[:8400]
                    time.sleep(0.04)
                    self.bit(struct.pack("<I", len(pcm)) + pcm)
                    N["rost"] += 1
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                N["brutna"] += 1
            return
        if "/stream" in self.path:
            N["ansikte"] += 1
            time.sleep(0.05)
            s = SESS.setdefault(self.path.split("sid=")[1].split("&")[0], [0, 0])
            s[0] += len(body)
            n = s[0] // 1920 - s[1]
            k, s[1] = s[1], s[1] + n
            return self.svara(struct.pack("<I", n) + (struct.pack("<I", len(JPG)) + JPG) * n, "application/octet-stream",
                              {"X-Resume": "0", "X-Frames": str(n), "X-K": str(k), "X-Lage": "tal"})
        self.svara(b"{}")


class LatsOra:
    """Låtsade öron (--kor): ordräknare på ljudnivån, klar efter 160 ms tystnad. Den riktiga taltolken delar grafikkort."""
    def __init__(self, sr):
        self.sr, self.ms, self.tyst, self.closed, self.speech, self.marks, self.items = sr, 0, 0, False, [], {}, {}

    def kandidat(self, part):
        return part

    def add(self, pcm, final):
        import numpy as np
        x = np.frombuffer(pcm, "<i2").astype(float)
        self.ms += len(x) / self.sr * 1000
        self.tyst = 0 if len(x) and abs(x).max() > 600 else self.tyst + len(x) / self.sr * 1000
        text = " ".join("What do you see in this picture when we keep talking about it".split()[:int(self.ms / 250)])
        if self.tyst >= 160 or final:
            return {"state": "done", "text": text + "?", "sprak": "en", "tystnad_ms": int(self.tyst), "asr_ms": 30, "speech_s": 1}
        return {"state": "listening", "partial": text + ("?" if text else ""), "tystnad_ms": int(self.tyst), "sprak": "en", "tackt": True}


class LatsOron:
    def __init__(self):
        self.items = {}

    def get(self, sid, sr):
        return self.items.setdefault(sid, LatsOra(sr))

    def drop(self, sid):
        self.items.pop(sid, None)


SESS: dict = {}
TOMGANG = b""


def starta():
    global JPG
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (320, 320), (40, 90, 160)).save(b, "JPEG")
    JPG = b.getvalue()
    for k in ("hjarna", "rost", "ansikte"):
        threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", P[k]), Lats).serve_forever, daemon=True).start()
    u = lambda k: f"http://127.0.0.1:{P[k]}"
    os.environ.update(ROBIN_DATA=tempfile.mkdtemp(prefix="avbrott_"), LMSTUDIO_URL=u("hjarna") + "/v1", ROBIN_EMBED_URL=u("hjarna") + "/v1",
                      ROBIN_RERANKER_URL="", TWIN_TTS_URL=u("rost"), TWIN_FACE_URL=u("ansikte"), TWIN_VOICE_URL=u("rost"),
                      TWIN_PORT=str(P["app"]), TWIN_FORE="1", TWIN_KVITTON="0", TWIN_HOST="127.0.0.1", ROBIN_HJARNAN_SER="0")
    if "--kor" in sys.argv:  # panelen: demominnet söks, med låtsad reranker
        os.environ.update(ROBIN_RERANKER_URL=u("hjarna"), ROBIN_HJARNAN_SER="1",
                          TWIN_DEMO_MINNE=str(HAR.parents[1] / "brain" / "data" / "demo_minne.db"))
    sys.path.insert(0, str(HAR))
    sv = importlib.import_module(os.environ.get("TEST_SERVER", "server"))
    sv.rt_logg = lambda *a, **k: None
    srv = ThreadingHTTPServer(("127.0.0.1", P["app"]), sv.Handler)
    srv.tls = None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return sv


def post(vag, d):
    r = urllib.request.Request(f"http://127.0.0.1:{P['app']}{vag}", json.dumps(d).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=60)


def fraga(text, svar, bryt_vid=None, sagt="", **extra):
    """Ställer en fråga och avbryter vid "start" eller första "av"-paketet. Ger tiden till första text och om den blev klar."""
    t0, forsta = time.perf_counter(), None
    r = post("/api/rt", {"text": text, "vem": "robin", "svar": svar, **extra})
    if bryt_vid == "start":
        post("/api/avbruten", {"svar": svar, "sagt": sagt}).read()
        r.close()
        return None, False
    for rad in r:
        ev = json.loads(rad)
        if ev["type"] == "error":
            raise RuntimeError(ev)
        if ev["type"] == "text":
            forsta = forsta or time.perf_counter() - t0
        if ev["type"] == bryt_vid:
            post("/api/avbruten", {"svar": svar, "sagt": sagt}).read()
            r.close()
            return forsta, False
    return forsta, True


def main():
    sv = starta()
    tw, las = sv.twin_for("robin")
    rader = lambda: [(r["roll"], r["text"]) for r in tw.con.execute("SELECT roll, text FROM samtal ORDER BY id")]
    fel = []

    def prov(namn, ok, info=""):
        print(("OK   " if ok else "FEL  ") + namn, info, flush=True)
        if not ok:
            fel.append(namn)

    def efter_avbrott():
        """Arbetet som görs från 0,5 s efter avbrottet och 2 s framåt."""
        time.sleep(0.5)
        a = dict(N)
        time.sleep(1)
        return {k: N[k] - a[k] for k in ("token", "rost", "ansikte")}

    _, hel = fraga("Vad tycker du om gamla båtar egentligen?", "a1")
    forsta_svar = rader()[-1][1]
    prov("ett helt svar sparas helt", hel and "slutet" in forsta_svar)

    fraga("Hur fungerar en gammal väderkvarn egentligen?", "a2", "av", "ord0 ord1")
    kvar = efter_avbrott()
    prov("avbrott mitt i svaret: servern slutar räkna", not any(kvar.values()), kvar)
    r = rader()
    prov("bara det som hördes sparas", r[-1] == ("assistant", "ord0 ord1 ... [blev avbruten här]"), str(r[-1])[:90])
    prov("förra svaret är orört", r[1][1] == forsta_svar)

    fraga("Vilken färg passar bäst på ett hus?", "a3", "start")
    time.sleep(1.5)
    r = rader()
    prov("avbrott innan första ordet: förra svaret är orört", r[3][1].startswith("ord0 ord1 ... "), str(r[3])[:90])
    prov("roller turas om", [x[0] for x in r] == ["user", "assistant"] * (len(r) // 2), [x[0][0] for x in r])

    # svar i förväg, taget av /api/rt och sedan avbrutet
    text = "Vad brukar man odla i ett växthus?"
    s = sv.Spek(text, "robin", None, "sv")
    sv.SPEK_SID["x"] = s
    time.sleep(0.6)
    fraga(text, "a4", "av", "ord0", sprak="sv")
    t = time.perf_counter()
    prov("svaret i förväg användes", s.tagen)
    with las:
        vanta = time.perf_counter() - t
    prov("svar i förväg: nästa fråga slipper vänta på hjärnan", vanta < 0.3, f"{vanta:.2f} s")
    kvar = efter_avbrott()
    prov("svar i förväg: servern slutar räkna", not any(kvar.values()), kvar)
    prov("svar i förväg: bara det som hördes sparas", rader()[-1] == ("assistant", "ord0 ... [blev avbruten här]"), str(rader()[-1])[:90])

    # uppspelningen pågår fast servern är klar
    fraga("Varför är havet salt men inte sjöar?", "a5")
    post("/api/avbruten", {"svar": "a5", "sagt": "ord0 ord1 ord2"}).read()
    time.sleep(0.3)
    prov("avbrott när servern är klar men ljudet spelas", rader()[-1][1] == "ord0 ord1 ord2 ... [blev avbruten här]", str(rader()[-1])[:90])
    fore = rader()
    post("/api/avbruten", {"svar": "finns-inte", "sagt": "x"}).read()
    time.sleep(0.2)
    prov("okänt svar: inget ändras", rader() == fore)

    # ett verktyg väntar på att svaret används, och personen avbryter
    s = sv.Spek.__new__(sv.Spek)
    s.cond, s.tagen, s.stopp, s.brutet = threading.Condition(), True, False, True
    try:
        s._vakta(tw)
        prov("avbrutet före verktyget: verktyget körs inte", False)
    except sv.SpekKastad:
        prov("avbrutet före verktyget: verktyget körs inte", True)
    if hasattr(sv, "klipp_svar"):
        n = tw.con.execute("SELECT MAX(id) FROM samtal").fetchone()[0]
        tw._log("user", "släck")
        tw._log("assistant", "Nu är det släckt i köket.", [{"role": "tool", "content": "ok"}, {"role": "assistant", "content": "Nu är det släckt i köket."}])
        sv.klipp_svar({"twin": tw, "rad_fore": n}, "Nu är")
        h = tw._history()[-2:]
        prov("verktygssvar: hjärnan läser det klippta, verktyget finns kvar", h[0]["role"] == "tool" and h[1]["content"] == "Nu är ... [blev avbruten här]", h)
    forsta, hel = fraga("Vad är skillnaden på en groda och padda?", "a6")
    prov("nästa fråga fungerar som vanligt", hel and "slutet" in rader()[-1][1], f"första ordet {forsta:.2f} s")
    print(f"\n{len(fel)} fel", flush=True)
    os._exit(1 if fel else 0)


if __name__ == "__main__":
    if "--kor" in sys.argv:
        import subprocess
        f = Path(tempfile.mkdtemp()) / "t.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=0x285aa0:s=320x320:r=25:d=4", "-pix_fmt", "yuv420p", str(f)], check=True)
        TOMGANG = f.read_bytes()
        sv = starta()
        sv.VARM["redo"] = True
        sv.LISTEN, sv.vem_klar, sv.vem_fore = LatsOron(), (lambda *a: {}), (lambda *a: None)
        tw = sv.twin_for("robin")[0]
        print(f"http://127.0.0.1:{P['app']}", flush=True)
        while True:
            time.sleep(3)
            print(N, [(r["roll"][0], r["text"][:400]) for r in tw.con.execute("SELECT roll, text FROM samtal ORDER BY id DESC LIMIT 4")], flush=True)
    main()
