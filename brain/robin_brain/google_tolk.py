"""Textkommandon till Google Assistant med Googles svar som text (körs i Home Assistants venv i WSL).

Home Assistants tjänst google_assistant_sdk.send_text_command ger bara ljud tillbaka. Googles "skärmsvar" (html) har
däremot texten ("Alright, turning the Kontor tv on.", "2 lights, offline."), så tvillingen kan säga vad som hände.
Nycklarna läses från Home Assistants egen lagring (inga hemligheter i repot) och skrivs aldrig ut.

Startas av hemmet.py som en långlivad process:  wsl -u root -- /srv/hass/venv/bin/python -I google_tolk.py
Protokoll: en JSON-rad in {"kommando": "...", "sprak": "en-US"}  ->  en JSON-rad ut {"text": "..."} eller {"fel": "..."}.
"""
import html as H
import json
import re
import sys
import warnings

warnings.filterwarnings("ignore")
import google.auth.transport.requests  # noqa: E402
import google.oauth2.credentials  # noqa: E402
from gassist_text import TextAssistant  # noqa: E402

LAGRING = "/srv/hass/config/.storage/"
_cred = None


def _nycklar():
    global _cred
    if _cred is None or not _cred.valid:
        e = [x for x in json.load(open(LAGRING + "core.config_entries"))["data"]["entries"]
             if x["domain"] == "google_assistant_sdk"][0]
        app = json.load(open(LAGRING + "application_credentials"))["data"]["items"][0]
        tok = e["data"]["token"]
        _cred = google.oauth2.credentials.Credentials(
            tok["access_token"], refresh_token=tok.get("refresh_token"), token_uri="https://oauth2.googleapis.com/token",
            client_id=app["client_id"], client_secret=app["client_secret"])
        _cred.refresh(google.auth.transport.requests.Request())
    return _cred


def _text(htm: bytes | None) -> str:
    t = re.sub(r"(?s)<style.*?</style>|<script.*?</script>", "", (htm or b"").decode("utf-8", "replace"))
    return re.sub(r"\s+", " ", H.unescape(re.sub(r"<[^>]+>", " ", t))).strip()


def fraga(kommando: str, sprak: str = "en-US") -> str:
    with TextAssistant(_nycklar(), sprak, audio_out=False, display=True) as a:
        text, htm, _ = a.assist(kommando)
    return (text or "").strip() or _text(htm)


def main():
    for rad in sys.stdin:
        try:
            q = json.loads(rad)
            ut = {"text": fraga(q["kommando"], q.get("sprak", "en-US"))}
        except Exception as ex:  # noqa: BLE001 - felet går tillbaka som svar, processen lever vidare
            ut = {"fel": f"{type(ex).__name__}: {ex}"[:300]}
        sys.stdout.write(json.dumps(ut, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    print(fraga(" ".join(sys.argv[1:]))) if sys.argv[1:] else main()
