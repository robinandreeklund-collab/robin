"""WhatsApp-bryggan: tvillingen svarar på WhatsApp via Metas officiella Cloud API (testnumret räcker för en demo).

  Meta -> (tunnel) -> POST /webhook här -> tvillingen svarar -> Graph API -> WhatsApp

- Bara nummer i kontakter får svar. Varje nummer har en lyssnare (t.ex. "teresa"): tvillingen pratar då som med den
  personen (vuxen, inget privat; brain/robin_brain/twin.py VUXNA).
- Text in -> text ut. Röstmeddelande in -> tolkas av webbappens Whisper (/api/stt?bara_text=1, sparas aldrig) och
  svaret går ut som röstmeddelande i Robins röst (VoxCPM -> Ogg/Opus). svar_som: "speglar" (standard), "text", "rost".
- Kanalen är begränsad: inga verktyg och inga genvägar (hemmet, listor, påminnelser, minnesändringar).
- Varje anrop från Meta kontrolleras med X-Hub-Signature-256 (appens hemlighet); fel signatur avvisas.

Inställningar i brain/data/whatsapp.json (gitignorerad, skapas med tomma fält första gången):
  token, phone_number_id, app_secret: från Meta-appen (WhatsApp -> API Setup, App settings -> Basic)
  verify_token: slumpas här; samma värde skrivs in i Metas webhook-inställning
  kontakter: {"46701234567": "teresa"}   (numret som Meta skickar det: landskod utan + och utan nollan)

  brain\\.venv\\Scripts\\python.exe twin\\whatsapp\\brygga.py        (port 8793, bara 127.0.0.1; tunneln: starta.ps1)
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "brain"))
KONFIG = Path(os.environ.get("WHATSAPP_KONFIG", REPO / "brain" / "data" / "whatsapp.json"))
PORT = int(os.environ.get("WHATSAPP_PORT", "8793"))
APP_URL = os.environ.get("TWIN_APP_URL", "http://127.0.0.1:8790")  # webbappen: Whisper (/api/stt)
TTS_URL = os.environ.get("TWIN_TTS_URL", "http://127.0.0.1:8797")  # VoxCPM: Robins röst
TEST = os.environ.get("WHATSAPP_TEST") == "1"  # simulatorn: inget sparas i samtalshistoriken

KANAL = ("Ni chattar på WhatsApp: hen skriver eller skickar röstmeddelanden, och du svarar likadant. Skriv som Robin "
         "skriver till hen i en chatt: kort och vardagligt. Du kan inte göra något åt hen (hemmet, listor, påminnelser).")
TAGG = re.compile(r"<[^>]{0,80}>")


def las_konfig() -> dict:
    if not KONFIG.exists():
        KONFIG.parent.mkdir(parents=True, exist_ok=True)
        KONFIG.write_text(json.dumps({
            "token": "", "phone_number_id": "", "app_secret": "", "verify_token": secrets.token_urlsafe(24),
            "graph": "https://graph.facebook.com/v23.0", "svar_som": "speglar", "kontakter": {},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Skapade {KONFIG}: fyll i token, phone_number_id, app_secret och kontakter.", flush=True)
    return json.loads(KONFIG.read_text(encoding="utf-8"))


K = las_konfig()


# ---------------- Graph API ----------------
def graph(method: str, path: str, body: bytes | None = None, ctype: str = "application/json", raw: bool = False):
    url = path if path.startswith("http") else f"{K['graph'].rstrip('/')}/{path.lstrip('/')}"
    req = urllib.request.Request(url, data=body, method=method,
                                 headers={"Authorization": f"Bearer {K['token']}",
                                          **({"Content-Type": ctype} if body is not None else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Graph {method} {path}: {e.code} {e.read()[:300]!r}") from None
    return data if raw else json.loads(data or b"{}")


def skicka(till: str, meddelande: dict) -> dict:
    return graph("POST", f"{K['phone_number_id']}/messages",
                 json.dumps({"messaging_product": "whatsapp", "to": till, **meddelande}, ensure_ascii=False).encode())


def last_och_skriver(meddelande_id: str):
    """Blå bockar och "skriver …" medan tvillingen tänker (försvinner när svaret kommer)."""
    try:
        graph("POST", f"{K['phone_number_id']}/messages",
              json.dumps({"messaging_product": "whatsapp", "status": "read", "message_id": meddelande_id,
                          "typing_indicator": {"type": "text"}}).encode())
    except Exception as e:  # noqa: BLE001  inte viktigt nog att stoppa svaret
        print("läst-markering:", e, flush=True)


def hamta_media(media_id: str) -> bytes:
    info = graph("GET", media_id)
    return graph("GET", info["url"], raw=True)


def ladda_upp_ogg(ogg: bytes) -> str:
    grans = uuid.uuid4().hex
    delar = [
        f'--{grans}\r\nContent-Disposition: form-data; name="messaging_product"\r\n\r\nwhatsapp\r\n'.encode(),
        f'--{grans}\r\nContent-Disposition: form-data; name="type"\r\n\r\naudio/ogg\r\n'.encode(),
        f'--{grans}\r\nContent-Disposition: form-data; name="file"; filename="svar.ogg"\r\nContent-Type: audio/ogg\r\n\r\n'.encode()
        + ogg + b"\r\n",
        f"--{grans}--\r\n".encode(),
    ]
    return graph("POST", f"{K['phone_number_id']}/media", b"".join(delar), f"multipart/form-data; boundary={grans}")["id"]


# ---------------- tal ----------------
def tal_till_text(ljud: bytes) -> tuple[str, str]:
    """(text, språk sv/en/de): taligenkänningen väljer språk per röstmeddelande."""
    req = urllib.request.Request(APP_URL + "/api/stt?bara_text=1", data=ljud, method="POST",
                                 headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
        return d.get("text", ""), d.get("sprak", "sv")


def text_till_ogg(text: str, humor: str = "neutral") -> bytes:
    """Robins röst (VoxCPM) -> Ogg/Opus mono, det format WhatsApp kräver för röstmeddelanden."""
    req = urllib.request.Request(f"{TTS_URL}/say?humor={urllib.parse.quote(humor)}", data=text.encode("utf-8"),
                                 method="POST", headers={"Content-Type": "text/plain; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=300) as r:
        wav = r.read()
    return subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "48000",
                           "-c:a", "libopus", "-b:a", "32k", "-application", "voip", "-f", "ogg", "pipe:1"],
                          input=wav, capture_output=True, check=True).stdout


# ---------------- tvillingen ----------------
TVILLINGAR: dict[str, tuple] = {}
TV_LAS = threading.Lock()


def tvilling(lyssnare: str):
    from robin_brain import Twin
    with TV_LAS:
        if lyssnare not in TVILLINGAR:
            t = Twin(lyssnare, interview=False, save=not TEST)
            t.kanal, t.verktyg = KANAL, set()
            TVILLINGAR[lyssnare] = (t, threading.Lock())
        return TVILLINGAR[lyssnare]


def svara(fran: str, lyssnare: str, m: dict):
    t0 = time.perf_counter()
    typ = m.get("type")
    last_och_skriver(m["id"])
    sprak = None  # text: tvillingen gissar språket ur texten
    if typ == "text":
        text, var_rost = m["text"]["body"], False
    elif typ == "audio":
        (text, sprak), var_rost = tal_till_text(hamta_media(m["audio"]["id"])), True
        if not text:
            skicka(fran, {"type": "text", "text": {"body": "Hörde inte riktigt, kan du säga det igen?"}})
            return
    else:
        skicka(fran, {"type": "text", "text": {"body": "Jag kan bara läsa text och lyssna på röstmeddelanden här."}})
        return
    twin, las = tvilling(lyssnare)
    verktyg = []
    with las:
        svar = "".join(twin.reply(text, sprak=sprak, on_tool=lambda n, a, r: verktyg.append(n)))
        humor = (twin.last_skill or {}).get("humor", "neutral")
    svar = re.sub(r"\s{2,}", " ", TAGG.sub("", svar)).strip() or "Hmm, jag vet inte riktigt vad jag ska säga."
    satt = K.get("svar_som", "speglar")
    rost = satt == "rost" or (satt == "speglar" and var_rost)
    if rost:
        try:
            skicka(fran, {"type": "audio", "audio": {"id": ladda_upp_ogg(text_till_ogg(svar, humor)), "voice": True}})
        except Exception as e:  # noqa: BLE001  rösten nere: svara med text i stället för inte alls
            print("röstmeddelande:", e, flush=True)
            rost = False
    if not rost:
        skicka(fran, {"type": "text", "text": {"body": svar}})
    print(f"whatsapp {lyssnare}: {typ} in -> {'röst' if rost else 'text'} ut på {time.perf_counter() - t0:.1f} s"
          + (f" (verktyg blockerade: {verktyg})" if verktyg else ""), flush=True)


# ---------------- webhook ----------------
SEDDA: deque = deque(maxlen=500)  # Meta skickar om samma meddelande om svaret dröjer: bara en gång


def signatur_ok(kropp: bytes, rubrik: str | None) -> bool:
    if not K.get("app_secret") or not rubrik or not rubrik.startswith("sha256="):
        return False
    vantad = hmac.new(K["app_secret"].encode(), kropp, hashlib.sha256).hexdigest()
    return hmac.compare_digest(vantad, rubrik[7:])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _svara(self, kod: int, kropp: bytes = b"", ctype: str = "text/plain"):
        self.send_response(kod)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(kropp)))
        self.end_headers()
        self.wfile.write(kropp)

    def do_GET(self):  # Metas kontroll när webhooken registreras
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path == "/webhook" and q.get("hub.mode") == ["subscribe"] and \
                hmac.compare_digest(q.get("hub.verify_token", [""])[0], K["verify_token"]):
            return self._svara(200, q.get("hub.challenge", [""])[0].encode())
        if u.path == "/halsa":
            return self._svara(200, b"ok")
        return self._svara(403)

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path != "/webhook":
            return self._svara(404)
        kropp = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if not signatur_ok(kropp, self.headers.get("X-Hub-Signature-256")):
            print("webhook: fel signatur, avvisad", flush=True)
            return self._svara(401)
        self._svara(200, b"ok")  # direkt: Meta väntar inte på tvillingen
        try:
            data = json.loads(kropp)
        except json.JSONDecodeError:
            return
        for entry in data.get("entry", []):
            for change in entry.get("changes", []):
                for m in change.get("value", {}).get("messages", []) or []:
                    if m.get("id") in SEDDA:
                        continue
                    SEDDA.append(m.get("id"))
                    fran = m.get("from", "")
                    lyssnare = (K.get("kontakter") or {}).get(fran)
                    if not lyssnare:
                        print(f"whatsapp: okänt nummer …{fran[-3:]}, inget svar", flush=True)
                        continue
                    threading.Thread(target=self._kor, args=(fran, lyssnare, m), daemon=True).start()

    @staticmethod
    def _kor(fran, lyssnare, m):
        try:
            svara(fran, lyssnare, m)
        except Exception as e:  # noqa: BLE001
            print(f"whatsapp {lyssnare}: {type(e).__name__}: {e}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    saknas = [k for k in ("token", "phone_number_id", "app_secret") if not K.get(k)]
    if saknas:
        print(f"Obs: {', '.join(saknas)} saknas i {KONFIG}. Webhooken svarar på Metas kontroll men inga meddelanden "
              "kan tas emot eller skickas förrän de är ifyllda.", flush=True)
    print(f"WhatsApp-bryggan: http://127.0.0.1:{PORT}/webhook  ({len(K.get('kontakter') or {})} kontakter, "
          f"svar som {K.get('svar_som', 'speglar')}{', TESTLÄGE' if TEST else ''})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
